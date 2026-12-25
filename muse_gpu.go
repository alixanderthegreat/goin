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
	rows   int // the most tokens in a batch
	x      []float32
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
	parts, ends          cuda.Buf // of what the tokens find, by stretches of the cache
	scores               cuda.Buf // only with exact set
	logits               cuda.Buf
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

const (
	museScores  = 1 << 26 // the most scores of a batch, with exact set
	museParts   = 1 << 14 // the most stretches, over all tokens of a batch
	museStretch = 16      // pages, as in muse.cu
	museFew     = 8       // from so many tokens on, products go to the tensor cores
)

// newMuseCards copies m to the cards, layers[i] of its layers to cards[i], with room for size tokens, which it reads
// rows at a time.
func newMuseCards(m *muse, cards, layers []int, size, rows int, exact bool) (*museCards, error) {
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
	all, from := &museCards{rows: rows, x: make([]float32, rows*c.Hidden), logits: make([]float32, c.Vocab)}, 0
	for i, card := range cards {
		g, err := newMuseCard(m, card, from, from+layers[i], pagesOf(size)*pageTokens, rows, exact)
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

func newMuseCard(m *muse, index, from, to, size, rows int, exact bool) (*museCard, error) {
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
		g.upload(from, to, size, rows)
		return g.err
	})
	if err != nil {
		return nil, errors.Join(err, d.Close())
	}
	return g, nil
}

func (g *museCard) upload(from, to, size, rows int) {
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
	g.x, g.out, g.heads, g.pairs = g.alloc(rows*c.Hidden), g.alloc(rows*c.Hidden), g.alloc(rows*2*(heads+shared)), g.alloc(rows*2*c.Inner)
	g.in, g.attn, g.inner = g.vec(rows, c.Hidden), g.vec(rows, heads), g.vec(rows, c.Inner)
	if g.exact {
		g.scores = g.alloc(max(c.Heads*size, min(rows*c.Heads*size, museScores)))
		return
	}
	stretches := (size/pageTokens + museStretch - 1) / museStretch
	parts := max(stretches, min(rows*stretches, museParts))
	g.parts, g.ends = g.alloc(parts*heads), g.alloc(2*parts*c.Heads)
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

func (g *museCard) vec(rows, n int) museVec {
	return museVec{n: n, f: g.alloc(rows * n), q: g.alloc(rows * n / 4), s: g.alloc(rows), sums: g.alloc(rows * n / f4Group)}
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

// quantize makes the int8 of n vectors, unless the products take them as they are.
func (g *museCard) quantize(v museVec, n int) {
	if !g.exact {
		g.s.Launch(g.k["muse_quant"], cuda.Grid{X: n, Block: 256}, v.f, v.n, v.q, v.s, v.sums)
	}
}

// mul sets y to w times each of n quantized vectors.
func (g *museCard) mul(w museMat, x museVec, y cuda.Buf, n int) {
	grid := cuda.Grid{X: (w.rows + 7) / 8, Y: n, Block: 256}
	switch {
	case g.exact:
		g.s.Launch(g.k["muse_mul_exact"], grid, w.codes, w.scales, x.f, y, w.rows, w.cols)
	case n < museFew:
		g.s.Launch(g.k["muse_mul"], grid, w.codes, w.scales, x.q, x.s, x.sums, y, w.rows, w.cols)
	default:
		g.s.Launch(g.k["muse_mul_rows"], cuda.Grid{X: (w.rows + 63) / 64, Y: (n + 63) / 64, Block: 128},
			w.codes, w.scales, x.q, x.s, x.sums, y, w.rows, w.cols, n)
	}
}

// normed sets each of n rows of y to that of x scaled to a root mean square of 1 and then by w, or adds that to it.
func (g *museCard) normed(x, w, y cuda.Buf, eps float64, add bool, n int) {
	g.s.Launch(g.k["muse_norm"], cuda.Grid{X: n, Block: 256}, x, w, y, g.m.c.Hidden, float32(eps), btoi(add))
}

// layer runs one layer for the n tokens from pos on.
func (g *museCard) layer(l *museCardLayer, pos, n int) {
	c := g.m.c
	g.normed(g.x, l.before, g.in.f, c.Eps, false, n)
	g.quantize(g.in, n)
	g.mul(l.in, g.in, g.heads, n)
	g.attend(l, pos, n)
	g.quantize(g.attn, n)
	g.mul(l.out, g.attn, g.out, n)
	g.normed(g.out, l.after, g.x, c.PostEps, true, n)

	g.normed(g.x, l.beforeInner, g.in.f, c.Eps, false, n)
	g.quantize(g.in, n)
	g.mul(l.pair, g.in, g.pairs, n)
	g.s.Launch(g.k["muse_glu"], cuda.Over(n*c.Inner, 256), g.pairs, g.inner.f, c.Inner, n)
	g.quantize(g.inner, n)
	g.mul(l.down, g.inner, g.out, n)
	g.normed(g.out, l.afterDown, g.x, c.PostEps, true, n)
}

// attend sets attn to what the tokens' queries find, times their gates.
func (g *museCard) attend(l *museCardLayer, pos, n int) {
	c, s, d, half := g.m.c, g.s, g.m.c.HeadDim, btoi(!g.exact)
	s.Launch(g.k["muse_heads"], cuda.Grid{X: c.Heads + c.KVHeads, Y: n, Block: d}, g.heads, l.keys, l.values, g.table, g.freq,
		c.Heads, c.KVHeads, d, pos, float32(c.Eps), float32(c.QueryScale), btoi(l.turns), half)
	first, scale := 0, float32(1/math.Sqrt(float64(d)))
	if l.window > 0 {
		first = max(0, pos-l.window+1) / pageTokens
	}
	pages := (pos+n-1)/pageTokens + 1
	if !g.exact {
		first = first / museStretch * museStretch // the same stretches in any batch
		stretches := (pages - first + museStretch - 1) / museStretch
		s.Launch(g.k["muse_attend"], cuda.Grid{X: stretches, Y: (n + 3) / 4, Z: c.KVHeads, Block: 128}, g.heads, l.keys, l.values, g.table,
			g.parts, g.ends, c.Heads, c.KVHeads, d, pos, n, first, l.window, scale)
		s.Launch(g.k["muse_join"], cuda.Over(n*c.Heads*d, 256), g.parts, g.ends, g.heads, g.attn.f, stretches, c.Heads, c.KVHeads, d, n)
		return
	}
	first &^= 3 // as muse_softmax wants it
	pages -= first
	s.Launch(g.k["muse_scores"], cuda.Grid{X: pages, Y: n, Z: c.KVHeads, Block: 256}, g.heads, l.keys, g.table, g.scores,
		c.Heads, c.KVHeads, d, pos, first, l.window, scale)
	s.Launch(g.k["muse_softmax"], cuda.Grid{X: n * c.Heads, Block: 256}, g.scores, pages*pageTokens)
	s.Launch(g.k["muse_gather"], cuda.Grid{X: c.Heads, Y: n, Block: d}, g.scores, l.values, g.table, g.heads, g.attn.f,
		c.Heads, c.KVHeads, d, pos, first, l.window, pages)
}

// step feeds one token. It gives the next token's logits if asked to, in a slice the next step reuses.
func (a *museCards) step(id int, want bool) ([]float32, error) { return a.feed([]int{id}, want) }

// feed is step for many tokens. The logits are those after the last.
func (a *museCards) feed(ids []int, want bool) ([]float32, error) {
	if len(ids) == 0 {
		return nil, errors.New("no tokens")
	}
	c := a.parts[0].m.c
	if room := a.parts[0].size; len(ids) > room-a.pos {
		return nil, fmt.Errorf("no room for more than %d tokens", room)
	}
	for _, id := range ids {
		if id < 0 || id >= c.Vocab {
			return nil, fmt.Errorf("token %d is outside the vocabulary of %d", id, c.Vocab)
		}
	}
	for len(ids) > 0 {
		n := min(a.rows, len(ids))
		pages := pagesOf(a.pos + n)
		if a.parts[0].exact {
			n = max(1, min(n, museScores/(c.Heads*pages*pageTokens)))
		} else {
			n = max(1, min(n, museParts/((pages+museStretch-1)/museStretch)))
		}
		if err := a.run(ids[:n], want && n == len(ids)); err != nil {
			return nil, err
		}
		ids = ids[n:]
	}
	if !want {
		return nil, nil
	}
	return a.logits, nil
}

// run takes one batch through all layers.
func (a *museCards) run(ids []int, want bool) error {
	m, n := a.parts[0].m, len(ids)
	c := m.c
	x := a.x[:n*c.Hidden]
	par(n, func(i int) {
		row := x[i*c.Hidden:][:c.Hidden]
		m.embed.row(ids[i], row)
		rmsNorm(row, row, m.ones[:c.Hidden], c.Eps)
	})
	for _, g := range a.parts {
		err := g.d.Do(func() error {
			g.s.Upload(g.x, x)
			for i := range g.layers {
				g.layer(&g.layers[i], a.pos, n)
			}
			if g.last && want {
				g.normed(g.x+cuda.Buf(4*(n-1)*c.Hidden), g.norm, g.in.f, c.Eps, false, 1)
				g.quantize(g.in, 1)
				g.mul(g.head, g.in, g.logits, 1)
				g.s.Launch(g.k["muse_cap"], cuda.Over(c.Vocab, 256), g.logits, c.Vocab, float32(c.OutScale), float32(c.SoftCap))
			}
			if err := g.s.Sync(); err != nil {
				return err
			}
			switch {
			case !g.last:
				return cuda.Download(x, g.x)
			case want:
				return cuda.Download(a.logits, g.logits)
			}
			return nil
		})
		if err != nil {
			return err
		}
	}
	a.pos += n
	return nil
}
