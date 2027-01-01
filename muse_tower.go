package main

import (
	"fmt"
	"math"
	"sync"

	"github.com/alixanderthegreat/goin/cuda"
)

// muse_tower.go: the tower on a card.

// museTower is the tower on a card. The weights stay as they are stored there, and a product has its own unpacked to f16 just before.
type museTower struct {
	g    *board
	v    *museVision
	most int // patches in a picture

	mu                         sync.Mutex // for one picture at a time
	frames                     [2]halfMat
	pre, post                  layerNorm
	blocks                     []museTowerBlock
	first, second, last        halfMat
	pixels, cos, sin, folds    cuda.Buf
	x, normed, seen, q, k, val cuda.Buf // val follows k, and k q, all f16
	wide, open                 cuda.Buf // wide is in q's place, and open is for the weights of one product
}

type museTowerBlock struct {
	window                 bool
	norm1, norm2           layerNorm
	q, k, val, o, up, down packedMat
}

// packedMat is a matrix as stored, or without codes one in f16.
type packedMat struct {
	halfMat
	codes, scales, low cuda.Buf
}

// newMuseTower puts v on the card, with room for pictures of so many patches.
func newMuseTower(d *cuda.Device, s *cuda.Stream, v *museVision, most int) (*museTower, error) {
	k, err := d.MuseVision()
	if err != nil {
		return nil, fmt.Errorf("pictures: %w", err)
	}
	g, c := &board{d: d, s: s, k: k}, v.c.Tower
	t := &museTower{g: g, v: v, most: most}
	largest := 0
	fine := func(m *fineMat, bias *mat) packedMat {
		p := packedMat{halfMat: halfMat{out: m.rows, in: m.cols, b: g.plain(bias)}}
		if m.codes == nil {
			p.w = g.halves(floatsOf(m.rows, m.cols, m.row))
			return p
		}
		p.codes, p.scales = g.bytes(m.codes), g.bytes(m.scales)
		if m.low != nil {
			p.low = g.bytes(m.low)
		}
		largest = max(largest, m.rows*m.cols)
		return p
	}
	each := museLens.values()
	for i := range t.frames {
		t.frames[i] = halfMat{out: c.Hidden, in: each, w: g.halves(floatsOf(c.Hidden, each, func(j int, x []float32) {
			row := make([]float32, 2*each)
			v.patch.row(j, row)
			copy(x, row[i*each:])
		}))}
	}
	t.pre, t.post, t.first, t.second, t.last = g.layerNorm(&v.pre), g.layerNorm(&v.post), g.half(&v.first), g.half(&v.second), g.half(&v.last)
	for i := range v.blocks {
		b := &v.blocks[i]
		t.blocks = append(t.blocks, museTowerBlock{window: b.window, norm1: g.layerNorm(&b.norm1), norm2: g.layerNorm(&b.norm2),
			q: fine(&b.q, &b.bq), k: fine(&b.k, &b.bk), val: fine(&b.v, &b.bv), o: fine(&b.o, &b.bo), up: fine(&b.up, &b.bu), down: fine(&b.down, &b.bd)})
	}
	t.open = g.alloc((largest + 1) / 2)
	t.pixels, t.cos, t.sin = g.alloc(most*each), g.alloc(most*museHeadDim/2), g.alloc(most*museHeadDim/2)
	t.folds = g.alloc(most)
	t.x, t.normed, t.seen = g.alloc(most*c.Hidden), g.alloc(most*c.Hidden), g.alloc(most*c.Hidden)
	half := cuda.Buf(2 * most * c.Hidden)
	t.q = g.alloc(most * max(3*c.Hidden/2, (c.Inner+1)/2, (v.text.Hidden+3)/4))
	t.k, t.val, t.wide = t.q+half, t.q+2*half, t.q
	return t, g.err
}

// museLook is what the tower is told of a picture: its patches, window after window.
type museLook struct {
	n                int // patches
	frames           [2][]float32
	places, cos, sin []float32
	ends             []int   // of the windows
	folds            []int32 // the patches of each token
}

func (v *museVision) look(p *picture) *museLook {
	rows, cols := p.rows*p.lens.token, p.cols*p.lens.token
	order, ends := windows(rows, cols, v.c.Tower.Rows)
	l := &museLook{n: len(order), ends: ends, folds: p.fold(order)}
	l.places, l.cos, l.sin = v.place(order, rows, cols)
	frame := func(rgb []uint8) []float32 {
		x, each := p.values(rgb), p.lens.values()
		y := make([]float32, len(x))
		par(l.n, func(i int) { copy(y[i*each:][:each], x[order[i]*each:]) })
		return y
	}
	l.frames[0] = frame(p.rgb)
	if l.frames[1] = l.frames[0]; p.second != nil {
		l.frames[1] = frame(p.second)
	}
	return l
}

// see sets a picture's vectors, as tower.see does.
func (t *museTower) see(p *picture, on func(func() error) error) error {
	n, tokens := p.patches(), p.rows*p.cols
	if n > t.most {
		return fmt.Errorf("a picture of %d patches, with room for %d", n, t.most)
	}
	l := t.v.look(p)
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := on(func() error { t.take(l); return t.g.s.Sync() }); err != nil {
		return err
	}
	for i := range t.blocks {
		b, ends := &t.blocks[i], l.ends
		if !b.window {
			ends = []int{n}
		}
		if err := on(func() error { t.block(b, n, ends); return t.g.s.Sync() }); err != nil {
			return err
		}
	}
	vectors := make([]float32, tokens*t.last.out)
	if err := on(func() error { return t.tell(l, tokens, vectors) }); err != nil {
		return err
	}
	ones := make([]float32, t.last.out)
	for i := range ones {
		ones[i] = 1
	}
	par(tokens, func(i int) {
		row := vectors[i*len(ones):][:len(ones)]
		rmsNorm(row, row, ones, t.v.text.Eps)
	})
	p.vectors = vectors
	return nil
}

// take makes the first layer's input.
func (t *museTower) take(l *museLook) {
	g, s, c := t.g, t.g.s, t.v.c.Tower
	s.Upload(t.x, l.places)
	s.Upload(t.cos, l.cos)
	s.Upload(t.sin, l.sin)
	for i := range l.frames {
		s.Upload(t.pixels, l.frames[i])
		g.gemm(&t.frames[i], t.pixels, t.x, l.n, true)
	}
	g.normalize(&t.pre, t.x, t.x, l.n, c.Hidden, c.Eps)
}

// tell makes the tokens' vectors of what the last layer left.
func (t *museTower) tell(l *museLook, tokens int, vectors []float32) error {
	g, s, c := t.g, t.g.s, t.v.c.Tower
	g.normalize(&t.post, t.x, t.normed, l.n, c.Hidden, c.Eps)
	if err := cuda.Upload(t.folds, l.folds); err != nil {
		return err
	}
	values := tokens * t.first.in
	s.Launch(g.k["vision_fold"], cuda.Over(values, 256), t.normed, t.folds, t.x, c.Hidden, len(l.folds)/(4*tokens), values)
	g.gemm(&t.first, t.x, t.normed, tokens, false)
	g.gelu(t.normed, tokens*t.first.out, 1)
	g.gemm(&t.second, t.normed, t.seen, tokens, false)
	g.gelu(t.seen, tokens*t.second.out, 1)
	g.gemm(&t.last, t.seen, t.wide, tokens, false)
	if err := s.Sync(); err != nil {
		return err
	}
	return cuda.Download(vectors, t.wide)
}

// block runs one layer on n patches. They look at each other in runs, which end at ends. What goes into a product is f16.
func (t *museTower) block(b *museTowerBlock, n int, ends []int) {
	g, c := t.g, t.v.c.Tower
	norm := func(w *layerNorm) {
		g.s.Launch(g.k["tower_norm"], cuda.Grid{X: n, Block: 256}, t.x, w.w, w.b, t.normed, c.Hidden, c.Eps)
	}
	norm(&b.norm1)
	pairs := n * c.Hidden / 2
	for i, w := range []*packedMat{&b.q, &b.k, &b.val} {
		cos, sin := t.cos, t.sin
		if i == 2 { // values don't turn
			cos, sin = 0, 0
		}
		t.mul(w, t.normed, t.seen, n, mulSets)
		g.s.Launch(g.k["tower_heads"], cuda.Over(pairs, 256), t.seen, cos, sin, []cuda.Buf{t.q, t.k, t.val}[i], c.Heads, museHeadDim/2, n)
	}
	const tile = 128 // queries of a block
	from := 0
	for _, end := range ends {
		at := cuda.Buf(2 * from * museHeadDim)
		g.s.Launch(g.k["tower_attend"], cuda.Grid{X: (end - from + tile - 1) / tile, Y: c.Heads, Block: 256},
			t.q+at, t.k+at, t.val+at, t.seen+cuda.Buf(2*from*c.Hidden), c.Heads, n, end-from, float32(1/math.Sqrt(museHeadDim)))
		from = end
	}
	t.mul(&b.o, t.seen, t.x, n, mulAdds)
	norm(&b.norm2)
	t.mul(&b.up, t.normed, t.wide, n, mulGELU)
	t.mul(&b.down, t.wide, t.x, n, mulAdds)
}

// What tower_mul does with a product.
const (
	mulSets = iota
	mulAdds
	mulGELU // and it is f16
)

func (t *museTower) mul(w *packedMat, x, y cuda.Buf, rows, how int) {
	from := w.w
	if w.codes != 0 {
		t.unpack(w)
		from = t.open
	}
	const side = 128
	t.g.s.Launch(t.g.k["tower_mul"], cuda.Grid{X: (w.out + side - 1) / side, Y: (rows + side - 1) / side, Block: 256},
		from, x, w.b, y, w.out, w.in, rows, how)
}

func (t *museTower) unpack(w *packedMat) {
	pairs := w.out * w.in / 2
	t.g.s.Launch(t.g.k["vision_unpack"], cuda.Over(pairs, 256), w.codes, w.scales, w.low, t.open, pairs)
}
