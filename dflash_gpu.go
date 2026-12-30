package main

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// draftCards is a drafter beside Muse Glimmer. Every card makes its layers' part of the drafter's fc product and passes on the sum, and
// the last one has the rest, with the head that both use. It guesses, so it may round as it likes: no reply depends on it.
type draftCards struct {
	d     *drafter
	exact bool // products take the inputs as they are, and not in int8: slower
	ring  int  // the tokens whose keys and values a sequence has

	layers            []draftCardLayer
	state, norm, freq cuda.Buf
	gate              halfMat
	table             cuda.Buf // the page of the ring that each pageTokens tokens are in
	room              int      // the tokens that the ring's table is for

	x, own, mixed, out cuda.Buf // of the block's rows
	heads              cuda.Buf // or of a batch's, only keys and values
	pairs              cuda.Buf
	in, attn, inner    museVec
	parts, ends        cuda.Buf
	logits, gates      cuda.Buf
	best               cuda.Buf // for each place the tokens with the highest logits, as dflash_best gives them
}

const draftRoom = 255 // for so many of them

const mostForked = 32 // rows of a fork: a bit for each

type draftCardLayer struct {
	in, out, pair, down museMat // in makes queries, keys and values
	kv                  museMat // the part of in that makes keys and values
	normQ, normK        cuda.Buf
	attn, inner         cuda.Buf // norms
	attnMix, innerMix   draftCardMix
}

type draftCardMix struct {
	base cuda.Buf
	own  halfMat
}

// draftOwn is what the last card holds of a sequence for the drafter: keys and values of the tokens from from to to.
type draftOwn struct {
	keys, values []cuda.Buf // by layer
	from, to     int
}

// assist puts a drafter on the cards, before any sequence is opened.
func (a *museCards) assist(d *drafter, exact bool) error {
	c, last := d.c, a.parts[len(a.parts)-1]
	n, block, heads, shared := c.Hidden, c.Draft.Block, c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	if a.rows < block || last.exact || d.fc.f4 == nil || n%pageTokens != 0 || c.HeadDim > 128 || 256%c.HeadDim != 0 || c.HeadDim%32 != 0 || c.Heads/c.KVHeads > 16 || c.Draft.Top > draftRoom || c.Vocab < 256 && c.Vocab < c.Draft.Top {
		return errors.New("the cards can't take this drafter")
	}
	x := &draftCards{d: d, exact: exact, ring: (pagesOf(c.Window+block) + pagesOf(max(a.rows, c.Window))) * pageTokens, room: last.size + block}
	from, taps := 0, c.Draft.Taps
	for _, g := range a.parts {
		g.draft, g.tapped = x, len(taps) < len(c.Draft.Taps)
		err := g.d.Do(func() error {
			more, err := g.d.Draft()
			if err != nil {
				return err
			}
			for name, f := range more {
				g.k[name] = f
			}
			for ; len(taps) > 0 && taps[0] < from+len(g.layers); taps = taps[1:] {
				g.layers[taps[0]-from].tap = g.matrix(d.fc.columns((len(c.Draft.Taps)-len(taps))*n, n))
			}
			g.forks = g.alloc(mostForked)
			if g == last {
				x.upload(g, a.rows, block, heads, shared)
			}
			return g.err
		})
		if err != nil {
			return fmt.Errorf("the drafter: %w", err)
		}
		from += len(g.layers)
	}
	a.draft, a.checks = x, max(a.checks, block)
	return nil
}

// checked lets the sequences opened after it check up to rows tokens in one pass.
func (a *museCards) checked(rows int) { a.checks = min(rows, a.rows) }

func (x *draftCards) upload(g *museCard, rows, block, heads, shared int) {
	c, n := x.d.c, x.d.c.Hidden
	for i := range x.d.layers {
		y := &x.d.layers[i]
		l := draftCardLayer{
			in: g.matrix(y.q, y.k, y.v), out: g.matrix(y.o), pair: g.matrix(y.open, y.up), down: g.matrix(y.down),
			normQ: g.floats(y.normQ), normK: g.floats(y.normK), attn: g.floats(y.attn), inner: g.floats(y.inner),
			attnMix: draftCardMix{g.floats(y.attnMix.base), g.half(&y.attnMix.own)}, innerMix: draftCardMix{g.floats(y.innerMix.base), g.half(&y.innerMix.own)},
		}
		l.kv = museMat{rows: 2 * shared, cols: n, codes: l.in.codes + cuda.Buf(heads*n/2), scales: l.in.scales + cuda.Buf(4*heads*n/f4Group)}
		x.layers = append(x.layers, l)
	}
	x.state, x.norm, x.freq, x.gate = g.floats(x.d.state), g.floats(x.d.norm), g.floats(x.d.freq), g.half(&x.d.gate)
	table := make([]int32, pagesOf(x.room))
	for i := range table {
		table[i] = int32(i % (x.ring / pageTokens))
	}
	x.table = g.alloc(len(table))
	if g.err == nil {
		g.err = cuda.Upload(x.table, table)
	}
	x.x, x.mixed, x.out, x.own = g.alloc(block*n), g.alloc(block*n), g.alloc(block*n), g.alloc(block*4*n/c.Draft.Group)
	x.heads, x.pairs = g.alloc(max(rows*2*shared, block*(heads+2*shared))), g.alloc(block*2*c.Inner)
	x.in, x.attn, x.inner = g.vec(rows, n), g.vec(block, heads), g.vec(block, c.Inner)
	stretches := x.stretches()
	x.parts, x.ends = g.alloc(stretches*block*heads), g.alloc(2*stretches*block*c.Heads)
	x.logits, x.gates, x.best = g.alloc(block*c.Vocab), g.alloc(block*c.Draft.Rank), g.alloc(block*2*(1+draftRoom))
}

// stretches is the most that a block looks at: they begin at a multiple of museStretch pages.
func (x *draftCards) stretches() int {
	return stretchesOf(pagesOf(x.d.c.Window+x.d.c.Draft.Block) + museStretch)
}

// columns copies n columns of an f4 matrix from first on, both multiples of f4Group.
func (m *mat) columns(first, n int) mat {
	p := mat{rows: m.rows, cols: n, fine: m.fine}
	cut := func(from []byte, width, at, n int) (to []byte) {
		for i := range m.rows {
			to = append(to, from[i*width+at:][:n]...)
		}
		return to
	}
	groups := 2 * m.cols / f4Group
	p.f4 = cut(m.f4, m.cols/2, first/2, n/2)
	p.scales, p.offsets = cut(m.scales, groups, 2*first/f4Group, 2*n/f4Group), cut(m.offsets, groups, 2*first/f4Group, 2*n/f4Group)
	return p
}

// times is mul for the drafter, of n vectors that aren't quantized yet.
func (x *draftCards) times(g *museCard, w museMat, v museVec, y cuda.Buf, n int) {
	if x.exact {
		g.s.Launch(g.k["muse_mul_exact"], cuda.Grid{X: (w.rows + 7) / 8, Y: n, Block: 256}, w.codes, w.scales, v.f, y, w.rows, w.cols)
		return
	}
	g.quantize(v, n)
	g.mul(w, v, y, n)
}

// tap adds what fc makes of the rows of g.x, after the layer it is for, to the sequence's sums.
func (g *museCard) tap(l *museCardLayer, sums cuda.Buf, add bool, n int) {
	v := g.in
	v.f = g.x
	g.draft.times(g, l.tap, v, g.out, n)
	g.s.Launch(g.k["dflash_add"], cuda.Over(n*g.m.c.Hidden, 256), g.out, sums, n*g.m.c.Hidden, btoi(add))
}

// learn has the drafter take the n tokens from pos on, or those of a fork, by the sums of their taps.
func (x *draftCards) learn(g *museCard, o *draftOwn, sums cuda.Buf, pos, n int, forks cuda.Buf) {
	c := x.d.c
	if pos < o.from || pos > o.to { // it went back too far, or missed some
		o.from = pos
	}
	o.to = pos + n
	o.from = max(o.from, o.to+c.Draft.Block-x.ring)
	g.normed(sums, x.state, x.in.f, c.Eps, false, n)
	if !x.exact {
		g.quantize(x.in, n)
	}
	for i, l := range x.layers {
		if x.exact {
			x.times(g, l.kv, x.in, x.heads, n)
		} else {
			g.mul(l.kv, x.in, x.heads, n)
		}
		x.turn(g, &l, o, i, 0, pos, n, forks)
	}
}

// turn norms and turns the queries in heads, and keeps the keys and values.
func (x *draftCards) turn(g *museCard, l *draftCardLayer, o *draftOwn, i, heads, pos, n int, forks cuda.Buf) {
	c := x.d.c
	g.s.Launch(g.k["muse_heads"], cuda.Grid{X: heads + c.KVHeads, Y: n, Block: c.HeadDim}, x.heads, o.keys[i], o.values[i], x.table, x.freq,
		l.normQ, l.normK, heads, 0, c.KVHeads, c.HeadDim, pos, float32(c.Eps), float32(1), 1, 1, forks)
}

// mix convolves n rows of from by a mix's weights for the way in, or for the way out, by which it adds to what is there.
func (x *draftCards) mix(g *museCard, m *draftCardMix, from, to cuda.Buf, out, n int) {
	c := x.d.c
	groups := c.Hidden / c.Draft.Group
	g.s.Launch(g.k["dflash_mix"], cuda.Over(n*c.Hidden, 256), from, m.base+cuda.Buf(out*8*c.Hidden), x.own+cuda.Buf(out*8*groups), to,
		c.Hidden, c.Draft.Group, 4*groups, n, out)
}

// few is gemm, faster for the few rows of a block.
func (g *board) few(w *halfMat, x, y cuda.Buf, rows int) {
	if rows > 16 || w.in%64 != 0 || w.out%16 != 0 {
		g.gemm(w, x, y, rows, false)
		return
	}
	g.s.Launch(g.k["dflash_few"], cuda.Grid{X: w.out / 16, Block: 256}, w.w, x, y, w.in, w.out, rows)
}

// block runs the drafter on the n rows of x.x, the places from pos on, and leaves logits, the best of them, and gates of all but the first.
func (x *draftCards) block(g *museCard, o *draftOwn, pos, n int) {
	c, s := x.d.c, g.s
	heads, dim := c.Heads*c.HeadDim, c.HeadDim
	low := max(o.from, 0)
	first := max(low, pos-c.Window+1) / pageTokens / museStretch * museStretch
	stretches := stretchesOf((pos+n-1)/pageTokens + 1 - first)
	in := x.in
	in.f = x.mixed
	for i := range x.layers {
		l := &x.layers[i]
		g.normed(x.x, l.attn, x.in.f, c.Eps, false, n)
		g.few(&l.attnMix.own, x.in.f, x.own, n)
		x.mix(g, &l.attnMix, x.in.f, x.mixed, 0, n)
		x.times(g, l.in, in, x.heads, n)
		x.turn(g, l, o, i, c.Heads, pos, n, 0)
		s.Launch(g.k["muse_attend"], cuda.Grid{X: stretches, Y: (n + 3) / 4, Z: c.KVHeads, Block: 128}, x.heads, o.keys[i], o.values[i], x.table,
			x.parts, x.ends, c.Heads, c.KVHeads, dim, heads+2*c.KVHeads*dim, pos, n, first, c.Window, low, 1, float32(1/math.Sqrt(float64(dim))))
		s.Launch(g.k["muse_join"], cuda.Over(n*heads, 256), x.parts, x.ends, cuda.Buf(0), x.attn.f, stretches, c.Heads, dim, 0, n)
		x.times(g, l.out, x.attn, x.out, n)
		x.mix(g, &l.attnMix, x.out, x.x, 1, n)

		g.normed(x.x, l.inner, x.in.f, c.Eps, false, n)
		g.few(&l.innerMix.own, x.in.f, x.own, n)
		x.mix(g, &l.innerMix, x.in.f, x.mixed, 0, n)
		x.times(g, l.pair, in, x.pairs, n)
		s.Launch(g.k["muse_glu"], cuda.Over(n*c.Inner, 256), x.pairs, x.inner.f, c.Inner, n)
		x.times(g, l.down, x.inner, x.out, n)
		x.mix(g, &l.innerMix, x.out, x.x, 1, n)
	}
	g.normed(x.x+cuda.Buf(4*c.Hidden), x.norm, x.in.f, c.Eps, false, n-1)
	x.times(g, g.head, x.in, x.logits, n-1)
	s.Launch(g.k["dflash_best"], cuda.Grid{X: n - 1, Block: 256}, x.logits, x.best, c.Vocab, min(c.Draft.Top, c.Vocab), draftRoom)
	g.few(&x.gate, x.in.f, x.gates, n-1)
}

// guess gives up to most tokens that the drafter expects after id, which comes next.
func (q *museSeq) guess(id, most int) (fork, error) {
	x, at := q.draft, q.at[0]
	most = min(most, q.holds()-at)
	if x == nil || at == 0 || most <= 0 || id >= x.d.c.Vocab {
		return fork{}, nil
	}
	c, last := x.d.c, len(q.parts)-1
	g, n := q.parts[last], min(most+1, c.Draft.Block)
	next := id
	for i := range n {
		g.m.embed.row(next, q.host[i*c.Hidden:][:c.Hidden]) // without the norm that the big model gives it
		next = c.Draft.Mask
	}
	g.line.lock(0)
	defer g.line.unlock()
	err := g.d.Do(func() error {
		g.s.Upload(x.x, q.host[:n*c.Hidden])
		x.block(g, &q.learned, at, n)
		if err := g.s.Sync(); err != nil {
			return err
		}
		if err := cuda.Download(q.guesses[:(n-1)*2*(1+draftRoom)], x.best); err != nil {
			return err
		}
		return cuda.Download(q.gates[:(n-1)*c.Draft.Rank], x.gates)
	})
	if err != nil {
		return fork{}, err
	}
	best, gates := q.found(n - 1)
	return x.d.fork(id, best, gates, most), nil
}

// found gives the best tokens for each of n places, and the selector's view of it, as the last guess left them.
func (q *museSeq) found(n int) (best [][]scored, gates [][]float32) {
	c := q.draft.d.c
	for i := range n {
		all := rank(q.guesses[i*2*(1+draftRoom):])
		best, gates = append(best, all[:min(len(all), c.Draft.Top)]), append(gates, q.gates[i*c.Draft.Rank:][:c.Draft.Rank])
	}
	return best, gates
}

// check takes tokens with the logits after each, which are on the last card until the next check.
func (q *museSeq) check(f fork) (n int, err error) {
	ids, at, vocab := f.ids, q.at[0], q.parts[0].m.c.Vocab
	most := min(len(ids), q.checks, q.holds()-at)
	if f.on != nil {
		most = min(most, mostForked)
	}
	if most < 1 || ids[0] < 0 || ids[0] >= vocab {
		return 0, fmt.Errorf("no room for a token, or none that is in the vocabulary: %d", ids[0])
	}
	for n = 1; n < most && ids[n] < vocab; n++ {
	}
	if err := q.spare(n); err != nil {
		return 0, err
	}
	q.stepped.Store(time.Now().UnixMilli())
	q.start = at
	if f.on != nil {
		q.forks = []uint32{1}
		for i, on := range f.on[1:n] {
			q.forks = append(q.forks, q.forks[on]|2<<i)
		}
		defer func() { q.forks = nil }()
	}
	for i := range q.parts {
		var in, out []float32
		if i > 0 {
			in = q.streams[2*(i-1)]
		}
		if i+1 < len(q.parts) {
			out = q.streams[2*i]
		}
		if err := q.pass(i, ids[:n], n, q.rowsAfter, in, out); err != nil {
			return 0, err
		}
	}
	return n, nil
}

func (q *museSeq) best(i int) []scored {
	if q.draft == nil { // without its kernels
		return nil
	}
	found := q.ranked[i*2*(1+draftRoom):]
	if int(found[0]) > draftRoom { // some are missing
		return nil
	}
	return rank(found)
}

// rank gives what dflash_best found in a row, the likeliest first.
func rank(found []int32) (best []scored) {
	for j := range min(int(found[0]), draftRoom) {
		best = append(best, scored{int(found[2+2*j]), math.Float32frombits(uint32(found[3+2*j]))})
	}
	slices.SortFunc(best, func(a, b scored) int { return cmp.Or(cmp.Compare(b.logit, a.logit), a.id-b.id) })
	return best
}

func (q *museSeq) after(i int) ([]float32, error) {
	g := q.parts[len(q.parts)-1]
	return q.logits, g.d.Do(func() error { return cuda.Download(q.logits, q.rowsAfter+cuda.Buf(4*i*len(q.logits))) })
}

func (q *museSeq) keep(rows []int) error {
	n := len(rows)
	if rows[n-1] >= n { // some between them go
		kept := 0
		for _, row := range rows {
			kept |= 1 << row
		}
		for i, g := range q.parts {
			g.line.lock(0)
			err := g.d.Do(func() error {
				if err := q.use(i); err != nil {
					return err
				}
				words := g.tokenBytes() / 4
				keep := func(keys, values, table cuda.Buf, words int) {
					g.s.Launch(g.k["muse_keep"], cuda.Over(words, 256), keys, values, table, words, q.start, kept)
				}
				for j := range g.layers {
					keys, values, table := g.cache(&g.layers[j])
					keep(keys, values, table, words)
				}
				if g.last && g.draft != nil {
					for j := range g.draft.layers {
						keep(q.learned.keys[j], q.learned.values[j], g.draft.table, g.draft.d.c.KVHeads*g.draft.d.c.HeadDim/2)
					}
				}
				return g.s.Err()
			})
			g.line.unlock()
			if err != nil {
				return err
			}
		}
	}
	return q.restore(&mark{pos: q.start + n})
}
