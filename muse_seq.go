package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// museSeq is a sequence of Muse Glimmer on the cards. The model keeps nothing of a token but its keys and values: in pages of the pool
// that all sequences share, and in the sequence's own rings (muse_ring.go). So to go back is only to count fewer tokens, unless a ring
// has lost what is needed there. Its methods must be called one at a time.
type museSeq struct {
	*museCards
	at      []int // where each card is in it: they differ while batches are under way
	own     []museOwn
	host    []float32   // a batch's embeddings
	streams [][]float32 // and what the cards pass on: two buffers for every card but the last
	logits  []float32

	start     int      // where the last check began
	forks     []uint32 // the rows that each of a fork sees, itself the last, a bit for each; nil for one line
	rowsAfter cuda.Buf // the logits after its rows, on the last card
	rowsBest  cuda.Buf // and the highest of each, as dflash_best gives them
	ranked    []int32
	marks     []*mark  // those whose windows are still only in the rings
	learned   draftOwn // what the drafter knows of it
	guesses   []int32  // and what it said last
	gates     []float32
	seen      pictures // what the tokens to come may be of
	pageTable
	pace
}

// museOwn is what a card holds of a sequence outside the pool. A batch's x must outlive a layer, as another sequence may have the card
// between two.
type museOwn struct {
	x     cuda.Buf
	sums  cuda.Buf // for the drafter, of what the layers so far made
	short cuda.Buf // the rings
	low   int      // the first token that they still have
}

// open makes a sequence. It has no pages of the pool yet.
func (a *museCards) open() (*museSeq, error) {
	c, n := a.parts[0].m.c, len(a.parts)
	q := &museSeq{museCards: a, at: make([]int, n), own: make([]museOwn, n), pageTable: newPageTable(a.parts[0].size, n),
		host: make([]float32, a.rows*c.Hidden), logits: make([]float32, c.Vocab)}
	width := c.Hidden
	if a.draft != nil {
		width *= 2
		q.guesses, q.gates = make([]int32, a.checks*2*(1+draftRoom)), make([]float32, a.checks*a.draft.d.c.Draft.Rank)
		q.ranked = make([]int32, a.checks*2*(1+draftRoom))
	}
	for range 2 * (n - 1) {
		q.streams = append(q.streams, make([]float32, a.rows*width))
	}
	for i, g := range a.parts {
		err := g.d.Do(func() error {
			q.copies[i].at = g.alloc(len(q.table))
			q.own[i] = museOwn{x: g.alloc(a.rows * c.Hidden), short: g.alloc(g.ring.bytes / 4)}
			if a.draft != nil {
				q.own[i].sums = g.alloc(a.rows * c.Hidden)
			}
			if g.last && a.checks > 0 {
				q.rowsAfter, q.rowsBest = g.alloc(a.checks*c.Vocab), g.alloc(a.checks*2*(1+draftRoom))
			}
			if g.last && a.draft != nil {
				room := a.draft.ring * a.draft.d.c.KVHeads * a.draft.d.c.HeadDim / 2 // f16
				for range a.draft.layers {
					q.learned.keys, q.learned.values = append(q.learned.keys, g.alloc(room)), append(q.learned.values, g.alloc(room))
				}
			}
			return g.err
		})
		if err != nil {
			return nil, err
		}
	}
	a.paces = append(a.paces, &q.pace)
	return q, nil
}

// use puts the sequence in place on a card: what that runs next is its.
func (q *museSeq) use(i int) (err error) {
	g := q.parts[i]
	g.x, g.short = q.own[i].x, q.own[i].short
	g.table, err = q.upload(i)
	return err
}

// show gives the sequence the pictures that the tokens it is fed next may be of.
func (q *museSeq) show(p pictures) { q.seen = p }

// look has the tower see the pictures among ids, if it hasn't yet.
func (q *museSeq) look(ctx context.Context, ids []int) error {
	return q.seen.look(ctx, ids, func(p *picture) error {
		if q.tower == nil {
			return errors.New("nothing here can see a picture")
		}
		g := q.parts[0]
		return q.tower.see(p, func(f func() error) error {
			g.line.lock(len(ids))
			defer g.line.unlock()
			return g.d.Do(f)
		})
	})
}

func (q *museSeq) reset() error {
	for i := range q.own {
		q.own[i].low = 0
	}
	return q.restore(&mark{})
}

func (q *museSeq) save() (*mark, error) {
	k := &mark{pos: q.at[0]}
	q.marks = append(q.marks, k)
	return k, nil
}

func (q *museSeq) restore(k *mark) error {
	if !q.back(k.pos) {
		if k.state == nil {
			return fmt.Errorf("token %d is too far back", k.pos)
		}
		if err := q.unspare(k); err != nil {
			return err
		}
	}
	q.marks = slices.DeleteFunc(q.marks, func(x *mark) bool { return x.pos > k.pos })
	for i := range q.at {
		q.at[i] = k.pos
	}
	q.learned.to = min(q.learned.to, k.pos)
	return nil
}

// step feeds one token. It gives the next token's logits if asked to, in a slice the next step reuses.
func (q *museSeq) step(id int, want bool) ([]float32, error) {
	logits, _, err := q.feed(context.Background(), []int{id}, want)
	return logits, err
}

// feed takes many tokens, and gives the logits after the last if asked to. When ctx ends it stops at the next batch, with its
// error. n is how many tokens were taken; after any other error it isn't known what the cards hold.
func (q *museSeq) feed(ctx context.Context, ids []int, want bool) (logits []float32, n int, err error) {
	g, start := q.parts[0], q.at[0]
	if room := q.holds(); len(ids) > room-start {
		return nil, 0, fmt.Errorf("no room for more than %d tokens", room)
	}
	if len(ids) == 0 {
		return nil, 0, errors.New("no tokens")
	}
	for _, id := range ids {
		if p, at := q.seen.of(id); (id < 0 || id >= g.m.c.Vocab) && (p == nil || at >= p.rows*p.cols) {
			return nil, 0, fmt.Errorf("token %d is outside the vocabulary of %d", id, g.m.c.Vocab)
		}
	}
	if err := q.look(ctx, ids); err != nil {
		return nil, 0, err
	}
	if err := q.spare(len(ids)); err != nil {
		return nil, 0, err
	}
	alone := len(ids) == 1
	if alone {
		q.stepped.Store(time.Now().UnixMilli())
	} else {
		defer q.left.Store(0)
	}
	p := pipe{len(q.parts), q.streams, func(taken int) int {
		if alone {
			return 1
		}
		q.left.Store(int64(len(ids) - taken))
		return g.most(start+taken, q.paces.most(&q.pace, q.rows))
	}, q.run}
	if n, err = p.feed(ctx, ids, want); err != nil || !want {
		return nil, n, err
	}
	return q.logits, n, nil
}

// run takes a batch through one card's layers. A reply or a shorter prompt that waits for the card meanwhile has it between two
// layers; a longer prompt has to wait for the batch.
func (q *museSeq) run(i int, ids []int, want bool, in, out []float32) error {
	return q.pass(i, ids, btoi(want), 0, in, out)
}

// pass is run with the logits after the last rows tokens, which stay on the card in after. Without that the last ones go to q.logits.
func (q *museSeq) pass(i int, ids []int, rows int, after cuda.Buf, in, out []float32) error {
	g, n, left := q.parts[i], len(ids), int(q.left.Load())
	if i == 0 {
		in = q.host
		q.embed(ids, in)
	}
	g.line.lock(left)
	defer g.line.unlock()
	return g.d.Do(func() error {
		if err := q.use(i); err != nil {
			return err
		}
		var forks cuda.Buf
		if q.forks != nil {
			forks = g.forks
			if err := cuda.Upload(forks, q.forks); err != nil { // only checks read it, and each ends with a Sync
				return err
			}
		}
		q.wrote(i, q.at[i]+n)
		if err := q.layers(i, n, left, in, forks); err != nil {
			return err
		}
		if g.last && rows > 0 {
			g.answer(n-rows, rows, cmp.Or(after, g.logits))
			if after != 0 && q.draft != nil {
				vocab := g.m.c.Vocab
				g.s.Launch(g.k["dflash_best"], cuda.Grid{X: rows, Block: 256}, after, q.rowsBest, vocab, min(mostRanked, vocab), draftRoom)
			}
		}
		if g.last && g.draft != nil {
			g.draft.learn(g, &q.learned, q.own[i].sums, q.at[i], n, forks)
		}
		if err := g.s.Sync(); err != nil {
			return err
		}
		q.at[i] += n
		if g.last {
			return q.fetch(rows, after)
		}
		return q.passOn(i, n, out)
	})
}

// embed gives the first layer's input: a row for each token, or the vector of a part of a picture.
func (q *museSeq) embed(ids []int, in []float32) {
	m := q.parts[0].m
	c := m.c
	par(len(ids), func(j int) {
		row := in[j*c.Hidden:][:c.Hidden]
		if p, at := q.seen.of(ids[j]); p != nil {
			copy(row, p.vectors[at*c.Hidden:])
			return
		}
		m.embed.row(ids[j], row)
		rmsNorm(row, row, m.ones[:c.Hidden], c.Eps)
	})
}

// layers runs a card's layers on n tokens, and sums what they make for the drafter. Of a longer prompt, left
// tokens are still to come after it: others that wait have the card between two layers.
func (q *museSeq) layers(i, n, left int, in []float32, forks cuda.Buf) error {
	g, s, wide := q.parts[i], q.parts[i].s, n*q.parts[i].m.c.Hidden
	s.Upload(g.x, in[:wide])
	sums, some := q.own[i].sums, g.tapped
	if some {
		s.Upload(sums, in[wide:][:wide])
	}
	for j := range g.layers {
		if j > 0 && left > 0 && len(q.paces) > 1 {
			if err := s.Sync(); err != nil { // or all layers would be under way before anyone could ask
				return err
			}
			if g.line.yield(left) {
				if err := q.use(i); err != nil {
					return err
				}
			}
		}
		g.layer(&g.layers[j], q.at[i], n, forks)
		if g.layers[j].tap.rows > 0 {
			g.tap(&g.layers[j], sums, some, n)
			some = true
		}
	}
	return nil
}

// fetch gets what the last card made of its rows: the likeliest tokens of a check, or the logits after the last.
func (q *museSeq) fetch(rows int, after cuda.Buf) error {
	switch {
	case rows > 0 && after == 0:
		return cuda.Download(q.logits, q.parts[len(q.parts)-1].logits)
	case rows > 0 && q.draft != nil:
		return cuda.Download(q.ranked[:rows*2*(1+draftRoom)], q.rowsBest)
	}
	return nil
}

// passOn gets what the next card needs: the streams after n tokens, and the sums for the drafter.
func (q *museSeq) passOn(i, n int, out []float32) error {
	g, wide := q.parts[i], n*q.parts[i].m.c.Hidden
	if g.tapped || slices.ContainsFunc(g.layers, func(l museCardLayer) bool { return l.tap.rows > 0 }) {
		if err := cuda.Download(out[wide:][:wide], q.own[i].sums); err != nil {
			return err
		}
	}
	return cuda.Download(out[:wide], g.x)
}

// answer makes the logits after n of a batch's rows.
func (g *museCard) answer(row, n int, to cuda.Buf) {
	c := g.m.c
	g.normed(g.x+cuda.Buf(4*row*c.Hidden), g.norm, g.in.f, c.Eps, false, n)
	g.times(&g.head, g.in, to, n)
	g.s.Launch(g.k["muse_cap"], cuda.Over(n*c.Vocab, 256), to, n*c.Vocab, float32(c.OutScale), float32(c.SoftCap))
}
