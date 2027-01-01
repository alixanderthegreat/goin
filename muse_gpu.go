package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"github.com/alixanderthegreat/goin/cuda"
)

// museCards is Muse Glimmer on one or more cards, each with its own run of layers. muse_seq.go has its sequences.
type museCards struct {
	parts  []*museCard
	rows   int // the most tokens in a batch
	checks int // and in a check
	paces  paces
	draft  *draftCards // nil without a drafter
	tower  *museTower  // on the first card, or nil if it can't see
}

// museCard is one card's part. The kernels multiply Meta's int4 weights by inputs in int8, as the model was trained to have them.
// With exact set they take the inputs as they are, and the cache is f32: slower, and to compare with the CPU engine.
type museCard struct {
	board
	m     *muse
	exact bool
	size  int // the tokens a sequence may have
	line  line

	layers []museCardLayer
	norm   cuda.Buf
	head   museMat

	table, x cuda.Buf // of the sequence it is at, which museSeq.use sets
	short    cuda.Buf // and its keys and values in the layers with a window
	ring     museRing

	freq              cuda.Buf
	out, heads, pairs cuda.Buf
	in, attn, inner   museVec
	parts, ends       cuda.Buf // of what the tokens find, by stretches of the cache
	scores            cuda.Buf // only with exact set
	logits            cuda.Buf
	room              trellisRoom // only with trellis weights
	last              bool        // whether it has the head

	draft  *draftCards // nil without a drafter
	forks  cuda.Buf    // of the check under way
	tapped bool        // whether a card before has layers that the drafter reads

	watch func(l *museCardLayer, inputs string, x cuda.Buf, cols, n int) // gets what a layer's matrices get, if it is set
}

// museMat is a matrix on a card: Meta's codes as stored, and for each 256 a word with the scale and the offset.
type museMat struct {
	rows, cols    int
	codes, scales cuda.Buf
	trellises     []trellisMat // instead of codes and scales: its rows, in one or more matrices
}

// museVec is a product's input: as f32, and as int8 with its scale and the sum of each 256.
type museVec struct {
	n             int
	f, q, s, sums cuda.Buf
}

type museCardLayer struct {
	window                                int
	turns                                 bool
	in, out, pair, down                   museMat // in makes queries, gates, keys and values, and pair both sides of the SwiGLU
	before, after, beforeInner, afterDown cuda.Buf
	keys, values                          cuda.Buf // in the pool; with a window, places in a sequence's own memory
	tap                                   museMat  // the part of the drafter's fc for what this layer makes, if it reads that
}

const (
	museScores  = 1 << 26 // the most scores of a batch, with exact set
	museParts   = 1 << 14 // the most stretches, over all tokens of a batch
	museStretch = 16      // pages, as in muse.cu
	museRows    = 256     // the most tokens in a batch
	museFew     = 16      // the most tokens that muse_mul_few takes at once
)

// newMuseCards copies m to the cards, layers[i] of its layers to cards[i], for sequences of up to size
// tokens, which it reads up to rows at a time. All of them together can have pool tokens.
func newMuseCards(m *muse, cards, layers []int, size, pool, rows int, exact bool) (*museCards, error) {
	c, sum := m.c, 0
	for _, n := range layers {
		if n < 1 {
			return nil, errors.New("every card needs a layer")
		}
		sum += n
	}
	if len(cards) != len(layers) || sum != c.Layers {
		return nil, fmt.Errorf("%d layers on %d cards, the model has %d", sum, len(cards), c.Layers)
	}
	for _, rule := range []struct {
		ok   bool
		what string
	}{
		{m.head.f4 != nil, "weights that aren't Meta's int4"},
		{c.HeadDim <= 128 && 256%c.HeadDim == 0 && c.HeadDim%32 == 0, "head_dim"},
		{c.Heads/c.KVHeads <= 16, "more than 16 query heads to a head of keys"},
	} {
		if !rule.ok {
			return nil, errors.New("the cards can't take this model: " + rule.what)
		}
	}
	all, from := &museCards{rows: rows}, 0
	for i, card := range cards {
		g, err := newMuseCard(m, card, from, from+layers[i], pagesOf(size)*pageTokens, pagesOf(pool)*pageTokens, rows, exact)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("card %d: %w", card, err), all.close())
		}
		all.parts, from = append(all.parts, g), from+layers[i]
	}
	return all, nil
}

// see lets the sequences take pictures, of up to so many patches.
func (a *museCards) see(v *museVision, patches int) error {
	g := a.parts[0]
	return g.d.Do(func() (err error) {
		a.tower, err = newMuseTower(g.d, g.s, v, patches)
		return err
	})
}

func (a *museCards) close() (err error) {
	for _, g := range a.parts {
		err = errors.Join(err, g.d.Close())
	}
	return err
}

func newMuseCard(m *muse, index, from, to, size, pool, rows int, exact bool) (*museCard, error) {
	g := &museCard{m: m, exact: exact, size: size, last: to == m.c.Layers}
	kernels := (*cuda.Device).Muse
	if m.layers[from].q.t != nil {
		kernels = (*cuda.Device).MuseTrellis
	}
	if err := g.open(index, kernels, func() error { g.upload(from, to, pool, rows); return nil }); err != nil {
		return nil, err
	}
	return g, nil
}

func (g *museCard) upload(from, to, pool, rows int) {
	c := g.m.c
	heads, shared := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	g.newRing(from, to, rows)
	for i := from; i < to; i++ {
		y := &g.m.layers[i]
		keys, values := g.keep(y.window, pool)
		g.layers = append(g.layers, museCardLayer{
			window: y.window, turns: y.turns,
			in: g.matrix(y.q, y.gate, y.k, y.v), out: g.matrix(y.o), pair: g.matrix(y.open, y.up), down: g.matrix(y.down),
			before: g.floats(y.before), after: g.floats(y.after), beforeInner: g.floats(y.beforeInner), afterDown: g.floats(y.afterDown),
			keys: keys, values: values,
		})
	}
	if g.last {
		g.norm, g.head, g.logits = g.floats(g.m.norm), g.matrix(g.m.head), g.alloc(c.Vocab)
	}
	if g.layers[0].in.trellises != nil {
		g.room = g.trellisRoom(rows, max(c.Hidden, heads, c.Inner), max(c.Hidden, 2*(heads+shared), c.Inner))
	}
	g.freq = g.floats(g.m.freq)
	g.out, g.heads, g.pairs = g.alloc(rows*c.Hidden), g.alloc(rows*2*(heads+shared)), g.alloc(rows*2*c.Inner)
	g.in, g.attn, g.inner = g.vec(rows, c.Hidden), g.vec(rows, heads), g.vec(rows, c.Inner)
	if g.exact {
		g.scores = g.alloc(max(c.Heads*g.size, min(rows*c.Heads*g.size, museScores)))
		return
	}
	stretches := stretchesOf(g.size / pageTokens)
	parts := max(stretches, min(rows*stretches, museParts))
	g.parts, g.ends = g.alloc(parts*heads), g.alloc(2*parts*c.Heads)
}

func stretchesOf(pages int) int { return (pages + museStretch - 1) / museStretch }

// most is how many of n tokens a batch from pos on can have.
func (g *museCard) most(pos, n int) int {
	pages := pagesOf(pos + n)
	if g.exact {
		return max(1, min(n, museScores/(g.m.c.Heads*pages*pageTokens)))
	}
	return max(1, min(n, museParts/stretchesOf(pages)))
}

func (g *museCard) vec(rows, n int) museVec {
	return museVec{n: n, f: g.alloc(rows * n), q: g.alloc(rows * n / 4), s: g.alloc(rows), sums: g.alloc(rows * n / f4Group)}
}

// matrix uploads matrices of the same width, one after the other.
func (g *museCard) matrix(parts ...mat) museMat {
	w := museMat{cols: parts[0].cols}
	for _, p := range parts {
		w.rows += p.rows
	}
	if parts[0].t != nil {
		w.trellises = g.trellises(parts)
		return w
	}
	groups := w.cols / f4Group
	w.codes, w.scales = g.alloc(w.rows*w.cols/8), g.alloc(w.rows*groups)
	at := 0
	for _, p := range parts {
		scales := make([]uint32, p.rows*groups)
		for i := range scales {
			scales[i] = uint32(binary.LittleEndian.Uint16(p.scales[2*i:])) | uint32(binary.LittleEndian.Uint16(p.offsets[2*i:]))<<16
		}
		if g.err == nil {
			g.err = cuda.Upload(w.codes+cuda.Buf(at*w.cols/2), p.f4)
		}
		if g.err == nil {
			g.err = cuda.Upload(w.scales+cuda.Buf(4*at*groups), scales)
		}
		at += p.rows
	}
	return w
}

// quantize makes the int8 of n vectors, unless the products take them as they are.
func (g *museCard) quantize(v museVec, n int) {
	if !g.exact {
		g.s.Launch(g.k["muse_quant"], cuda.Grid{X: n, Block: 256}, v.f, v.n, v.q, v.s, v.sums)
	}
}

// mul sets y to w times each of n quantized vectors.
func (g *museCard) mul(w museMat, x museVec, y cuda.Buf, n int) {
	switch {
	case g.exact:
		g.s.Launch(g.k["muse_mul_exact"], cuda.Grid{X: (w.rows + 7) / 8, Y: n, Block: 256}, w.codes, w.scales, x.f, y, w.rows, w.cols)
	case n <= museFew:
		g.s.Launch(g.k["muse_mul_few"], cuda.Grid{X: (w.rows + 63) / 64, Y: 1, Block: 128},
			w.codes, w.scales, x.q, x.s, x.sums, y, w.rows, w.cols, n)
	default:
		g.s.Launch(g.k["muse_mul_rows"], cuda.Grid{X: (w.rows + 63) / 64, Y: (n + 63) / 64, Block: 128},
			w.codes, w.scales, x.q, x.s, x.sums, y, w.rows, w.cols, n)
	}
}

// times sets y to w times each of n vectors that aren't quantized yet.
func (g *museCard) times(w *museMat, x museVec, y cuda.Buf, n int) {
	if w.trellises == nil {
		g.quantize(x, n)
		g.mul(*w, x, y, n)
		return
	}
	first := 0
	for i := range w.trellises {
		t := &w.trellises[i]
		g.trellisMul(t, &g.room, x.f, y, w.rows, first, n)
		first += t.rows
	}
}

// normed sets each of n rows of y to that of x scaled to a root mean square of 1 and then by w, or adds that to it.
func (g *museCard) normed(x, w, y cuda.Buf, eps float64, add bool, n int) {
	g.s.Launch(g.k["muse_norm"], cuda.Grid{X: n, Block: 256}, x, w, y, g.m.c.Hidden, float32(eps), btoi(add))
}

// layer runs one layer for the n tokens from pos on, or those of a fork, if forks has the rows that each sees.
func (g *museCard) layer(l *museCardLayer, pos, n int, forks cuda.Buf) {
	c := g.m.c
	g.normed(g.x, l.before, g.in.f, c.Eps, false, n)
	g.seen(l, "in", g.in, n)
	g.times(&l.in, g.in, g.heads, n)
	g.attend(l, pos, n, forks)
	g.seen(l, "out", g.attn, n)
	g.times(&l.out, g.attn, g.out, n)
	g.normed(g.out, l.after, g.x, c.PostEps, true, n)

	g.normed(g.x, l.beforeInner, g.in.f, c.Eps, false, n)
	g.seen(l, "pair", g.in, n)
	if pair, down := l.pair.trellises, l.down.trellises; len(pair) == 2 && len(down) == 1 {
		g.trellisGLU(&pair[0], &pair[1], &down[0], &g.room, g.in.f, g.pairs, g.out, n)
	} else {
		g.times(&l.pair, g.in, g.pairs, n)
		g.s.Launch(g.k["muse_glu"], cuda.Over(n*c.Inner, 256), g.pairs, g.inner.f, c.Inner, n)
		g.seen(l, "down", g.inner, n)
		g.times(&l.down, g.inner, g.out, n)
	}
	g.normed(g.out, l.afterDown, g.x, c.PostEps, true, n)
}

// seen shows watch the input of some of a layer's matrices.
func (g *museCard) seen(l *museCardLayer, inputs string, x museVec, n int) {
	if g.watch != nil {
		g.watch(l, inputs, x.f, x.n, n)
	}
}

// cache gives where a layer keeps keys and values, for the sequence that the card is at.
func (g *museCard) cache(l *museCardLayer) (keys, values, table cuda.Buf) {
	if l.window > 0 {
		return g.short + l.keys, g.short + l.values, g.ring.table
	}
	return l.keys, l.values, g.table
}

// attend sets attn to what the tokens' queries find, times their gates.
func (g *museCard) attend(l *museCardLayer, pos, n int, forks cuda.Buf) {
	c, d, none := g.m.c, g.m.c.HeadDim, cuda.Buf(0)
	keys, values, table := g.cache(l)
	g.s.Launch(g.k["muse_heads"], cuda.Grid{X: c.Heads + c.KVHeads, Y: n, Block: d}, g.heads, keys, values, table, g.freq,
		none, none, c.Heads, c.Heads, c.KVHeads, d, pos, float32(c.Eps), float32(c.QueryScale), btoi(l.turns), btoi(!g.exact), forks)
	first := 0 // the page that the first of them starts to look at
	if l.window > 0 {
		first = max(0, pos-l.window+1) / pageTokens
	}
	if g.exact {
		g.findExact(l, pos, n, first)
	} else {
		g.find(l, pos, n, first, forks)
	}
}

// find is the rest of attend: each stretch of pages by itself, and then what all of them gave.
func (g *museCard) find(l *museCardLayer, pos, n, first int, forks cuda.Buf) {
	c, s, d := g.m.c, g.s, g.m.c.HeadDim
	keys, values, table := g.cache(l)
	first = first / museStretch * museStretch // the same stretches in any batch
	stretches, stride := stretchesOf((pos+n-1)/pageTokens+1-first), 2*(c.Heads+c.KVHeads)*d
	kernel, args := "muse_attend", []any{g.heads, keys, values, table, g.parts, g.ends, c.Heads, c.KVHeads, d, stride, pos, n, first, l.window, 0, 0, headScale(d)}
	if forks != 0 {
		kernel, args = "muse_attend_forks", append(args, forks)
	}
	s.Launch(g.k[kernel], cuda.Grid{X: stretches, Y: (n + 3) / 4, Z: c.KVHeads, Block: 128}, args...)
	s.Launch(g.k["muse_join"], cuda.Over(n*c.Heads*d, 256), g.parts, g.ends, g.heads, g.attn.f, stretches, c.Heads, d, stride, n)
}

// findExact is find with exact set: all the scores, as the CPU engine has them.
func (g *museCard) findExact(l *museCardLayer, pos, n, first int) {
	c, s, d := g.m.c, g.s, g.m.c.HeadDim
	keys, values, table := g.cache(l)
	first &^= 3 // as muse_softmax wants it
	pages := (pos+n-1)/pageTokens + 1 - first
	s.Launch(g.k["muse_scores"], cuda.Grid{X: pages, Y: n, Z: c.KVHeads, Block: 256}, g.heads, keys, table, g.scores,
		c.Heads, c.KVHeads, d, pos, first, l.window, headScale(d))
	s.Launch(g.k["muse_softmax"], cuda.Grid{X: n * c.Heads, Block: 256}, g.scores, pages*pageTokens)
	s.Launch(g.k["muse_gather"], cuda.Grid{X: c.Heads, Y: n, Block: d}, g.scores, values, table, g.heads, g.attn.f,
		c.Heads, c.KVHeads, d, pos, first, l.window, pages)
}

func headScale(d int) float32 { return float32(1 / math.Sqrt(float64(d))) }
