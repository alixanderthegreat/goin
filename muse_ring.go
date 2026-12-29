package main

import (
	"slices"

	"github.com/alixanderthegreat/goin/cuda"
)

// muse_ring.go: what the layers with a window keep. Three of four layers of Muse Glimmer look back 2048 tokens and no further. So their
// keys and values aren't in the pool: a sequence has a ring for them on each card, in which a token takes the place of the one that was
// so many before it. The kernels find a token through a table of pages, and for these layers that table goes round.
//
// A sequence can go back as long as the ring still has the window before where it goes. A mark that is about to lose its window gets a
// copy of it, in the host's memory.

// museShort is how many tokens a ring has, if the window and a batch need no more. It is a variable for the tests.
var museShort = 8192

// museRing is the rings of one card: what is the same for every sequence.
type museRing struct {
	tokens int      // in a ring, in whole pages
	window int      // the longest of the layers here, or 0 if none has one
	table  cuda.Buf // the ring's page for each page of a sequence
	bytes  int      // of all that a sequence keeps here
}

// newRing settles how long the rings are for the layers from from to to, and makes their table.
func (g *museCard) newRing(from, to, rows int) {
	for _, y := range g.m.layers[from:to] {
		g.ring.window = max(g.ring.window, y.window)
	}
	if g.ring.window == 0 {
		return
	}
	pages := min(pagesOf(max(museShort, g.ring.window+rows)), pagesOf(g.size))
	g.ring.tokens = pages * pageTokens
	table := make([]int32, pagesOf(g.size))
	for i := range table {
		table[i] = int32(i % pages)
	}
	g.ring.table = g.alloc(len(table))
	if g.err == nil {
		g.err = cuda.Upload(g.ring.table, table)
	}
}

// tokenBytes is what the keys of a token take in a layer, and its values as much again.
func (g *museCard) tokenBytes() int {
	if g.exact {
		return 4 * g.m.c.KVHeads * g.m.c.HeadDim
	}
	return 2 * g.m.c.KVHeads * g.m.c.HeadDim
}

// keep gives a layer room for its keys and values: in the pool, or in what a sequence keeps for itself, counted from its start.
func (g *museCard) keep(window, pool int) (keys, values cuda.Buf) {
	if window == 0 {
		words := pool * g.tokenBytes() / 4
		return g.alloc(words), g.alloc(words)
	}
	size := g.ring.tokens * g.tokenBytes()
	keys = cuda.Buf(g.ring.bytes)
	g.ring.bytes += 2 * size
	return keys, keys + cuda.Buf(size)
}

// first is the first token that one at n looks at in these layers.
func (r *museRing) first(n int) int { return max(0, n-r.window+1) }

// runs calls f with the parts of a sequence's own memory that have the window before n: where each begins, and its bytes.
func (g *museCard) runs(n int, f func(at cuda.Buf, bytes int) error) error {
	pages, page := g.ring.tokens/pageTokens, pageTokens*g.tokenBytes()
	from, to := g.ring.first(n)/pageTokens, pagesOf(n)
	to = min(to, from+pages)
	for ring := 0; ring < g.ring.bytes; ring += pages * page {
		for at := from; at < to; {
			many := min(to-at, pages-at%pages)
			if err := f(cuda.Buf(ring+at%pages*page), many*page); err != nil {
				return err
			}
			at += many
		}
	}
	return nil
}

// back is whether the sequence can go back to its first n tokens without a mark.
func (q *museSeq) back(n int) bool {
	for i, g := range q.parts {
		if q.own[i].low > g.ring.first(n) {
			return false
		}
	}
	return true
}

// wrote says that a card's rings now have the tokens up to n, and so no longer those a ring before.
func (q *museSeq) wrote(i, n int) {
	if r := &q.parts[i].ring; r.window > 0 {
		q.own[i].low = max(q.own[i].low, n-r.tokens)
	}
}

// spare copies the windows of the marks that would lose them by n more tokens.
func (q *museSeq) spare(n int) error {
	for _, k := range q.marks {
		lost := func(g *museCard) bool { return g.ring.window > 0 && q.at[0]+n-g.ring.tokens > g.ring.first(k.pos) }
		if k.state != nil || !slices.ContainsFunc(q.parts, lost) {
			continue
		}
		state := make([][][]float32, len(q.parts))
		for i, g := range q.parts {
			err := g.d.Do(func() error {
				return g.runs(k.pos, func(at cuda.Buf, bytes int) error {
					x := make([]float32, bytes/4) // whatever they are, they are only kept
					state[i] = append(state[i], x)
					return cuda.Download(x, q.own[i].short+at)
				})
			})
			if err != nil {
				return err
			}
		}
		k.state = state
	}
	q.marks = slices.DeleteFunc(q.marks, func(k *mark) bool { return k.state != nil })
	return nil
}

// unspare puts a mark's windows back.
func (q *museSeq) unspare(k *mark) error {
	for i, g := range q.parts {
		if g.ring.window == 0 {
			continue
		}
		part := 0
		err := g.d.Do(func() error {
			return g.runs(k.pos, func(at cuda.Buf, _ int) error {
				part++
				return cuda.Upload(q.own[i].short+at, k.state[i][part-1])
			})
		})
		if err != nil {
			return err
		}
		q.own[i].low = g.ring.first(k.pos)
	}
	return nil
}
