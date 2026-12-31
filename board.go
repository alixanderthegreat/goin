package main

import (
	"errors"

	"github.com/alixanderthegreat/goin/cuda"
)

// board is a card with its kernels, and the memory and products that every engine on one needs.
type board struct {
	d   *cuda.Device
	s   *cuda.Stream
	k   map[string]cuda.Func
	err error // the first failed allocation or upload
}

// open starts a card with its kernels, and has upload fill it. If that fails, the card is closed again.
func (g *board) open(card int, kernels func(*cuda.Device) (map[string]cuda.Func, error), upload func() error) (err error) {
	if g.d, err = cuda.Open(card); err != nil {
		return err
	}
	err = g.d.Do(func() (err error) {
		if g.k, err = kernels(g.d); err != nil {
			return err
		}
		if g.s, err = g.d.NewStream(); err != nil {
			return err
		}
		return errors.Join(upload(), g.err)
	})
	if err != nil {
		err = errors.Join(err, g.d.Close())
	}
	return err
}

// alloc gives room for so many values of 4 bytes.
func (g *board) alloc(values int) cuda.Buf {
	if g.err != nil || values == 0 {
		return 0
	}
	b, err := g.d.Alloc(4 * values)
	g.err = err
	return b
}

func (g *board) floats(x []float32) cuda.Buf {
	b := g.alloc(len(x))
	if g.err == nil && len(x) > 0 {
		g.err = cuda.Upload(b, x)
	}
	return b
}

func (g *board) plain(m *mat) cuda.Buf { return g.floats(m.floats()) }

func (g *board) bytes(x []byte) cuda.Buf {
	b := g.alloc((len(x) + 3) / 4)
	if g.err == nil {
		g.err = cuda.Upload(b, x)
	}
	return b
}

// halves uploads x as f16.
func (g *board) halves(x []float32) cuda.Buf {
	b := g.alloc((len(x) + 1) / 2)
	if g.err == nil {
		y := make([]uint16, len(x))
		const some = 1 << 14
		par((len(x)+some-1)/some, func(i int) {
			for j := i * some; j < min((i+1)*some, len(x)); j++ {
				y[j] = toF16(x[j])
			}
		})
		g.err = cuda.Upload(b, y)
	}
	return b
}

// halfMat is a matrix on a card as f16, and what to add to its products, if anything, as f32.
type halfMat struct {
	out, in int
	w, b    cuda.Buf
}

func (g *board) half(m *mat) halfMat {
	return halfMat{out: m.rows, in: m.cols, w: g.halves(m.floats())}
}

// gemm sets y to w times every row of x, or adds that to y. It runs on the tensor cores, which round x to f16.
func (g *board) gemm(w *halfMat, x, y cuda.Buf, rows int, add bool) {
	g.s.Launch(g.k["gemm_f16f32_tc80"], cuda.Grid{X: (w.out + 127) / 128, Y: (rows + 127) / 128, Block: 256},
		w.w, x, w.b, w.out, w.in, rows, y, btoi(add))
}

// layerNorm is a layer norm's scales and what it adds.
type layerNorm struct{ w, b cuda.Buf }

func (g *board) layerNorm(p *affine) layerNorm { return layerNorm{g.plain(&p.w), g.plain(&p.b)} }

// normalize sets y to the layer norm of every row of x.
func (g *board) normalize(n *layerNorm, x, y cuda.Buf, rows, cols int, eps float32) {
	g.s.Launch(g.k["vision_norm"], cuda.Grid{X: rows, Block: 256}, x, n.w, n.b, y, cols, eps)
}

// gelu is the exact one if exact is 1, or its tanh approximation.
func (g *board) gelu(x cuda.Buf, n, exact int) {
	g.s.Launch(g.k["vision_gelu"], cuda.Over(n, 256), x, n, exact)
}

// floatsOf gathers a matrix from its rows.
func floatsOf(rows, cols int, row func(i int, x []float32)) []float32 {
	x := make([]float32, rows*cols)
	par(rows, func(i int) { row(i, x[i*cols:][:cols]) })
	return x
}

func (m *mat) floats() []float32 { return floatsOf(m.rows, m.cols, m.row) }
