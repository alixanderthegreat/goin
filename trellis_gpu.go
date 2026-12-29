package main

import (
	"fmt"
	"math/bits"

	"github.com/alixanderthegreat/goin/cuda"
)

// trellisMat is a trellis on a card.
type trellisMat struct {
	rows, cols, rate int
	codes, in, out   cuda.Buf
	mul              [len(trellisMuls)]cuda.Func
}

// trellisMuls are the kernels that multiply by t: a block of one takes up to so many rows, and makes outs outputs of each. A batch goes
// to the first that has room for it in one block, or to the last.
var trellisMuls = [...]struct{ rows, outs int }{{8, 32}, {16, 32}, {128, 128}}

// trellisRoom is what a product keeps between its four kernels: the inputs transformed, in f16 and then in int8, and the outputs before
// they are transformed back.
type trellisRoom struct {
	x, inv, bytes, scale, y cuda.Buf
}

// trellises uploads matrices of the same width. Those that are cut from one matrix, one after the other, become one again.
func (g *board) trellises(parts []mat) (all []trellisMat) {
	for i := 0; i < len(parts); {
		p := parts[i]
		rows, codes, out := p.rows, p.t.codes, p.t.out
		for i++; i < len(parts) && &parts[i].t.in[0] == &p.t.in[0]; i++ {
			rows += parts[i].rows
			codes, out = append(codes[:len(codes):len(codes)], parts[i].t.codes...), append(out[:len(out):len(out)], parts[i].t.out...)
		}
		w := trellisMat{rows: rows, cols: p.cols, rate: p.t.rate, codes: g.bytes(codes), in: g.bytes(p.t.in), out: g.bytes(out)}
		rate := fmt.Sprint(w.rate)
		if w.rate < 44 {
			rate = "low"
		}
		for i, k := range trellisMuls {
			w.mul[i] = g.k[fmt.Sprintf("trellis_mul%d_%s", k.rows, rate)]
		}
		all = append(all, w)
	}
	return all
}

// trellisRoom gives room for products of up to so many rows, inputs and outputs.
func (g *board) trellisRoom(rows, in, out int) trellisRoom {
	return trellisRoom{x: g.alloc(rows * in / 2), inv: g.alloc(rows * in / trellisBlock), y: g.alloc(rows * out),
		bytes: g.alloc(rows * in / 4), scale: g.alloc(rows)}
}

// trellisMul sets the outputs from first on, in rows of stride, to w times each of n rows of x.
func (g *board) trellisMul(w *trellisMat, room *trellisRoom, x, y cuda.Buf, stride, first, n int) {
	g.s.Launch(g.k["trellis_in"], cuda.Grid{X: w.cols / trellisBlock, Y: n, Block: trellisBlock}, x, w.in, room.x, room.inv, w.cols, n)
	g.s.Launch(g.k["trellis_bytes"], cuda.Grid{X: n, Block: 256}, room.x, room.inv, room.bytes, room.scale, w.cols, n)
	i := 0
	for i < len(trellisMuls)-1 && n > trellisMuls[i].rows {
		i++
	}
	k, c := trellisMuls[i], codeOf(w.rate)
	second := bits.RotateLeft32(c.second, 3-c.turn) // the kernels turn by 3; the two halves that add up may change places
	g.s.Launch(w.mul[i], cuda.Grid{X: w.rows / k.outs, Y: (n + k.rows - 1) / k.rows, Block: 128},
		w.codes, room.bytes, room.scale, room.y, w.rows, w.cols, n, w.rate, int(c.mult), int(c.first), int(second), c.most)
	g.s.Launch(g.k["trellis_out"], cuda.Grid{X: w.rows / trellisBlock, Y: n, Block: trellisBlock}, room.y, w.out, y, w.rows, stride, first)
}
