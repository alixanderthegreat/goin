package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"github.com/alixanderthegreat/goin/cuda"
)

// museCards is Muse Glimmer on one or more cards, each with its own run of layers, and one sequence.
type museCards struct {
	parts  []*museCard
	pos    int
	row    []float32
	logits []float32
}

// museCard is one card's part. The kernels multiply Meta's int4 weights by inputs in int8, as the model was trained to have them.
// With exact set they take the inputs as they are, and the cache is f32: slower, and to compare with the CPU engine.
type museCard struct {
	m     *muse
	d     *cuda.Device
	s     *cuda.Stream
	k     map[string]cuda.Func
	exact bool
	size  int   // the tokens it has room for
	err   error // the first failed allocation or upload

	layers []museCardLayer
	norm   cuda.Buf
	head   museMat

	table, freq          cuda.Buf
	x, out, heads, pairs cuda.Buf
	in, attn, inner      museVec
	scores, sums, logits cuda.Buf
	last                 bool // whether it has the head
}

// museMat is a matrix on a card: the codes as stored, and for each 256 a word with the scale and the offset.
type museMat struct {
	rows, cols    int
	codes, scales cuda.Buf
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
	keys, values                          cuda.Buf
}

const museSplits = 16 // the most pieces that a head's sum over the values is cut into

// newMuseCards copies m to the cards, layers[i] of its layers to cards[i], with room for size tokens.
func newMuseCards(m *muse, cards, layers []int, size int, exact bool) (*museCards, error) {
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
	all, from := &museCards{row: make([]float32, c.Hidden), logits: make([]float32, c.Vocab)}, 0
	for i, card := range cards {
		g, err := newMuseCard(m, card, from, from+layers[i], pagesOf(size)*pageTokens, exact)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("card %d: %w", card, err), all.close())
		}
		all.parts, from = append(all.parts, g), from+layers[i]
	}
	return all, nil
}

func (a *museCards) close() (err error) {
	for _, g := range a.parts {
		err = errors.Join(err, g.d.Close())
	}
	return err
}

func newMuseCard(m *muse, index, from, to, size int, exact bool) (*museCard, error) {
	d, err := cuda.Open(index)
	if err != nil {
		return nil, err
	}
	g := &museCard{m: m, d: d, exact: exact, size: size, last: to == m.c.Layers}
	err = d.Do(func() error {
		var err error
		if g.k, err = d.Muse(); err != nil {
			return err
		}
		if g.s, err = d.NewStream(); err != nil {
			return err
		}
		g.upload(from, to, size)
		return g.err
	})
	if err != nil {
		return nil, errors.Join(err, d.Close())
	}
	return g, nil
}

func (g *museCard) upload(from, to, size int) {
	c := g.m.c
	heads, shared := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	room := size * shared
	if !g.exact {
		room = (room + 1) / 2 // f16
	}
	for i := from; i < to; i++ {
		y := &g.m.layers[i]
		g.layers = append(g.layers, museCardLayer{
			window: y.window, turns: y.turns,
			in: g.matrix(y.q, y.gate, y.k, y.v), out: g.matrix(y.o), pair: g.matrix(y.open, y.up), down: g.matrix(y.down),
			before: g.floats(y.before), after: g.floats(y.after), beforeInner: g.floats(y.beforeInner), afterDown: g.floats(y.afterDown),
			keys: g.alloc(room), values: g.alloc(room),
		})
	}
	if g.last {
		g.norm, g.head, g.logits = g.floats(g.m.norm), g.matrix(g.m.head), g.alloc(c.Vocab)
	}
	table := make([]int32, size/pageTokens)
	for i := range table {
		table[i] = int32(i)
	}
	g.table, g.freq = g.alloc(len(table)), g.floats(g.m.freq)
	if g.err == nil {
		g.err = cuda.Upload(g.table, table)
	}
	g.x, g.out, g.heads, g.pairs = g.alloc(c.Hidden), g.alloc(c.Hidden), g.alloc(2*(heads+shared)), g.alloc(2*c.Inner)
	g.in, g.attn, g.inner = g.vec(c.Hidden), g.vec(heads), g.vec(c.Inner)
	g.scores, g.sums = g.alloc(c.Heads*size), g.alloc(museSplits*heads)
}

func (g *museCard) alloc(values int) cuda.Buf {
	if g.err != nil {
		return 0
	}
	b, err := g.d.Alloc(4 * values)
	g.err = err
	return b
}

func (g *museCard) floats(x []float32) cuda.Buf {
	b := g.alloc(len(x))
	if g.err == nil {
		g.err = cuda.Upload(b, x)
	}
	return b
}

func (g *museCard) vec(n int) museVec {
	return museVec{n: n, f: g.alloc(n), q: g.alloc(n / 4), s: g.alloc(1), sums: g.alloc(n / f4Group)}
}

// matrix uploads matrices of the same width, one after the other.
func (g *museCard) matrix(parts ...mat) museMat {
	w := museMat{cols: parts[0].cols}
	for _, p := range parts {
		w.rows += p.rows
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

// quantize makes the int8 of a vector, unless the products take it as it is.
func (g *museCard) quantize(v museVec) {
	if !g.exact {
		g.s.Launch(g.k["muse_quant"], cuda.Grid{X: 1, Block: 256}, v.f, v.n, v.q, v.s, v.sums)
	}
}

// mul sets y to w times a quantized x.
func (g *museCard) mul(w museMat, x museVec, y cuda.Buf) {
	grid := cuda.Grid{X: (w.rows + 7) / 8, Block: 256}
	if g.exact {
		g.s.Launch(g.k["muse_mul_exact"], grid, w.codes, w.scales, x.f, y, w.rows, w.cols)
		return
	}
	g.s.Launch(g.k["muse_mul"], grid, w.codes, w.scales, x.q, x.s, x.sums, y, w.rows, w.cols)
}

// normed sets y to x scaled to a root mean square of 1 and then by w, or adds that to it.
func (g *museCard) normed(x, w, y cuda.Buf, eps float64, add bool) {
	g.s.Launch(g.k["muse_norm"], cuda.Grid{X: 1, Block: 256}, x, w, y, g.m.c.Hidden, float32(eps), btoi(add))
}

// layer runs one layer for the token at pos.
func (g *museCard) layer(l *museCardLayer, pos int) {
	c := g.m.c
	g.normed(g.x, l.before, g.in.f, c.Eps, false)
	g.quantize(g.in)
	g.mul(l.in, g.in, g.heads)
	g.attend(l, pos)
	g.quantize(g.attn)
	g.mul(l.out, g.attn, g.out)
	g.normed(g.out, l.after, g.x, c.PostEps, true)

	g.normed(g.x, l.beforeInner, g.in.f, c.Eps, false)
	g.quantize(g.in)
	g.mul(l.pair, g.in, g.pairs)
	g.s.Launch(g.k["muse_glu"], cuda.Over(c.Inner, 256), g.pairs, g.inner.f, c.Inner, 1)
	g.quantize(g.inner)
	g.mul(l.down, g.inner, g.out)
	g.normed(g.out, l.afterDown, g.x, c.PostEps, true)
}

// attend sets attn to what the token's queries find, times their gates.
func (g *museCard) attend(l *museCardLayer, pos int) {
	c, s, d, half := g.m.c, g.s, g.m.c.HeadDim, btoi(!g.exact)
	s.Launch(g.k["muse_heads"], cuda.Grid{X: c.Heads + c.KVHeads, Block: d}, g.heads, l.keys, l.values, g.table, g.freq, c.Heads, c.KVHeads, d,
		pos, float32(c.Eps), float32(c.QueryScale), btoi(l.turns), half)
	first := 0
	if l.window > 0 {
		first = max(0, pos-l.window+1) / pageTokens
	}
	pages := pos/pageTokens + 1 - first
	each := (pages + museSplits - 1) / museSplits
	splits := (pages + each - 1) / each
	s.Launch(g.k["muse_scores"], cuda.Grid{X: pages, Y: 1, Z: c.KVHeads, Block: 256}, g.heads, l.keys, g.table, g.scores,
		c.Heads, c.KVHeads, d, pos, first, l.window, float32(1/math.Sqrt(float64(d))), half)
	s.Launch(g.k["muse_softmax"], cuda.Grid{X: c.Heads, Block: 256}, g.scores, pages*pageTokens)
	s.Launch(g.k["muse_gather"], cuda.Grid{X: splits, Y: 1, Z: c.KVHeads, Block: 256}, g.scores, l.values, g.table, g.sums,
		c.Heads, c.KVHeads, d, pos, first, l.window, each, pages, half)
	s.Launch(g.k["muse_gate"], cuda.Over(c.Heads*d, 256), g.sums, g.heads, g.attn.f, splits, c.Heads, c.KVHeads, d, 1)
}

// step feeds one token. It gives the next token's logits if asked to, in a slice the next step reuses.
func (a *museCards) step(id int, want bool) ([]float32, error) {
	m := a.parts[0].m
	c := m.c
	if id < 0 || id >= c.Vocab {
		return nil, fmt.Errorf("token %d is outside the vocabulary of %d", id, c.Vocab)
	}
	if room := a.parts[0].size; a.pos >= room {
		return nil, fmt.Errorf("no room for more than %d tokens", room)
	}
	m.embed.row(id, a.row)
	rmsNorm(a.row, a.row, m.ones[:c.Hidden], c.Eps)
	for _, g := range a.parts {
		err := g.d.Do(func() error {
			g.s.Upload(g.x, a.row)
			for i := range g.layers {
				g.layer(&g.layers[i], a.pos)
			}
			if g.last && want {
				g.normed(g.x, g.norm, g.in.f, c.Eps, false)
				g.quantize(g.in)
				g.mul(g.head, g.in, g.logits)
				g.s.Launch(g.k["muse_cap"], cuda.Over(c.Vocab, 256), g.logits, c.Vocab, float32(c.OutScale), float32(c.SoftCap))
			}
			if err := g.s.Sync(); err != nil {
				return err
			}
			switch {
			case !g.last:
				return cuda.Download(a.row, g.x)
			case want:
				return cuda.Download(a.logits, g.logits)
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	a.pos++
	if !want {
		return nil, nil
	}
	return a.logits, nil
}
