package main

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"sync"
)

// trellis is a matrix in Basalt's STQ-Trellis form, PAIR1 with a window of 16 bits, of rate/16 bits a weight. It holds not the
// weights w but t, with w = diag(out) * H * t * H * diag(in), where H is the Hadamard transform of every 128 values.
//
// t is in tiles of 16 inputs by 16 outputs, 2*rate bytes each: for every 32 outputs, for every 16 inputs, the tile of the first 16
// outputs and that of the others. A tile is a ring of 128 windows, a step of rate/8 bits apart, and a window stands for two weights
// that lie beside each other in the inputs.
type trellis struct {
	rate    int
	codes   []byte
	in, out []byte // f16, one for each column and each row
	rounds  bool   // whether products round t and what it takes to int8, as on the cards
}

const (
	trellisBlock = 128 // the values that a Hadamard transform mixes
	trellisTile  = 16
	trellisLeast = 24 // the rates, which are even
	trellisMost  = 64
)

// trellisCode turns a window into two weights: each is the sum of two f16, which are bits of the window's product with mult.
type trellisCode struct {
	mult   uint32
	turn   int
	first  uint32
	second uint32
	most   float32 // the largest weight

	once  sync.Once
	pairs *[1 << 16][2]float32 // what every window stands for, once windows made it
	flat  *[2][1 << 16]float32 // the same, first all first weights and then all second ones
}

// trellisCodes has a code for each rate, which codeOf finds, and is pair1-w16-v1 of Basalt's stq_pair_cpu.cpp.
var trellisCodes = [...]trellisCode{
	{mult: 0x58F41BF3, turn: 3, first: 0x8ED78C13, second: 0x8EEE8C03, most: 2.734375}, // 24
	{mult: 0x58F41BF3, turn: 3, first: 0x8ED78C13, second: 0x8EEE8C03, most: 2.734375},
	{mult: 0x7AA2BE15, turn: 3, first: 0x8ED78C13, second: 0x8ECE8C03, most: 2.728515625},
	{mult: 0x7B229E11, turn: 3, first: 0x8ED78C13, second: 0x8ECE8C03, most: 2.728515625},
	{mult: 0x3B22BE15, turn: 3, first: 0x8ED78C13, second: 0x8ECE8C03, most: 2.728515625}, // 32
	{mult: 0x46C63E17, turn: 19, first: 0x8F9A8E6E, second: 0x8E258FFE, most: 3.533203125},
	{mult: 0x46C63E17, turn: 19, first: 0x8F9A8E6E, second: 0x8E258FFE, most: 3.533203125},
	{mult: 0x46C63E17, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FFE, most: 3.533203125},
	{mult: 0x46C63E17, turn: 19, first: 0x8F9A8E6E, second: 0x8E258FFE, most: 3.533203125}, // 40
	{mult: 0xF75D60FF, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FFE, most: 3.53515625},
	{mult: 0xF75D60FF, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FFE, most: 3.53515625},
	{mult: 0xF75D60FF, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FFE, most: 3.53515625},
	{mult: 0xF75D60FF, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FFE, most: 3.53515625}, // 48
	{mult: 0xF75D60FF, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FFE, most: 3.53515625},
	{mult: 0xF75D60FF, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FFE, most: 3.53515625},
	{mult: 0xF75D60FF, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FFE, most: 3.53515625},
	{mult: 0x82439F67, turn: 19, first: 0x8E6E8F9A, second: 0x8E258FAE, most: 3.5078125}, // 56
	{mult: 0xE2C7FC0D, turn: 19, first: 0x8F408FB0, second: 0x8F918F89, most: 3.775390625},
	{mult: 0xE2C7FC0D, turn: 19, first: 0x8F408FA0, second: 0x8F118FC9, most: 3.71875},
	{mult: 0xE2C7FC0D, turn: 19, first: 0x8F408FA0, second: 0x8F118FC9, most: 3.71875},
	{mult: 0xE2C7FC0D, turn: 19, first: 0x8F408FA0, second: 0x8F118FC9, most: 3.71875}, // 64
}

func codeOf(rate int) *trellisCode { return &trellisCodes[(rate-trellisLeast)/2] }

func (c *trellisCode) pair(window uint32) [2]float32 {
	sum := func(h uint32) float32 {
		s := fromF16(toF16(fromF16(uint16(h)) + fromF16(uint16(h>>16))))
		return fromF16(toF16(s * 4096))
	}
	h := window * c.mult
	return [2]float32{sum(h & c.first), sum(bits.RotateLeft32(h, c.turn) & c.second)}
}

// windows gives what every window stands for.
func (c *trellisCode) windows() *[1 << 16][2]float32 {
	c.once.Do(func() {
		c.pairs, c.flat = new([1 << 16][2]float32), new([2][1 << 16]float32)
		for w := range c.pairs {
			c.pairs[w] = c.pair(uint32(w))
			c.flat[0][w], c.flat[1][w] = c.pairs[w][0], c.pairs[w][1]
		}
	})
	return c.pairs
}

// many is how many of the cards' steps there are to 1 in t. The largest weight has 127 of them, or nearly: 4096*many is an f16 there.
func (c *trellisCode) many() float32 { return fromF16(toF16(4096*31.7/c.most)) / 1024 }

// newTrellis takes a matrix apart as a pack stores it.
func newTrellis(rows, cols, rate int, data []byte) (mat, error) {
	switch {
	case rate < trellisLeast || rate > trellisMost || rate%2 != 0:
		return mat{}, fmt.Errorf("a trellis of rate %d", rate)
	case rows <= 0 || cols <= 0 || rows%trellisBlock != 0 || cols%trellisBlock != 0:
		return mat{}, fmt.Errorf("a trellis of %dx%d, not in blocks of %d", rows, cols, trellisBlock)
	}
	size := rows * cols / 128 * rate
	if len(data) != size+2*(rows+cols) {
		return mat{}, fmt.Errorf("%d bytes for a trellis of %dx%d at rate %d", len(data), rows, cols, rate)
	}
	return mat{rows: rows, cols: cols, t: &trellis{
		rate: rate, codes: data[:size], in: data[size:][:2*cols], out: data[size+2*cols:],
	}}, nil
}

// part is the rows from first on, in whole blocks.
func (t *trellis) part(first, n, cols int) *trellis {
	if first%trellisBlock != 0 || n%trellisBlock != 0 {
		panic("a trellis can only be cut between its blocks")
	}
	row := cols / 128 * t.rate
	p := *t
	p.codes, p.out = t.codes[first*row:][:n*row], t.out[2*first:][:2*n]
	return &p
}

// trellisWeights are those of a tile, by input and then output.
type trellisWeights [trellisTile][trellisTile]float32

// tile sets w to the tile for the 16 inputs from 16*col on and the 16 outputs from 16*band on.
func (t *trellis) tile(band, col, cols int, w *trellisWeights) {
	size := 2 * t.rate
	data := t.codes[(band/2*(cols/trellisTile)+col)*2*size+band%2*size:][:size]
	words, pairs := t.rate/2, codeOf(t.rate).windows()
	for j := range 128 {
		end := (j + 1) * t.rate / 8 // the bit after the window, counted from the first word's highest
		at := (end - 1) / 32
		word := uint64(binary.LittleEndian.Uint32(data[4*((at+words-1)%words):]))<<32 | uint64(binary.LittleEndian.Uint32(data[4*at:]))
		p := &pairs[uint16(word>>((at+1)*32-end))]
		i, o := j/4%4*2+j%2*8, j/16+j%4/2*8
		w[i][o], w[i+1][o] = p[0], p[1]
	}
}

// tiles calls f with every tile of a block, and with its first input and its first output in the block.
func (t *trellis) tiles(block, cols int, f func(in, out int, w *trellisWeights)) {
	var w trellisWeights
	for out := 0; out < trellisBlock; out += trellisTile {
		for in := 0; in < cols; in += trellisTile {
			t.tile((block*trellisBlock+out)/trellisTile, in/trellisTile, cols, &w)
			f(in, out, &w)
		}
	}
}

// hadamard transforms every 128 values of x.
func hadamard(x []float32) {
	for ; len(x) > 0; x = x[trellisBlock:] {
		for n := 1; n < trellisBlock; n *= 2 {
			for i := 0; i < trellisBlock; i += 2 * n {
				a, b := x[i:][:n], x[i+n:][:n]
				for j, v := range a {
					a[j], b[j] = v+b[j], v-b[j]
				}
			}
		}
		for i := range x[:trellisBlock] {
			x[i] *= 1 / (8 * math.Sqrt2)
		}
	}
}

// turned is what the tiles take of an input: H * diag(in) * x.
func (t *trellis) turned(x []float32) []float32 {
	z := make([]float32, len(x))
	for i, v := range x {
		z[i] = v * scaleAt(t.in, i)
	}
	hadamard(z)
	if t.rounds {
		roundTurned(z)
	}
	return z
}

// scaleAt is value i of a trellis's in or out.
func scaleAt(scales []byte, i int) float32 {
	return fromF16(binary.LittleEndian.Uint16(scales[2*i:]))
}

// roundTurned rounds as the cards do: to f16, and then to int8 with one scale.
func roundTurned(z []float32) {
	var most float32
	for i, v := range z {
		z[i] = fromF16(toF16(v))
		most = max(most, z[i], -z[i])
	}
	if most > 0 {
		roundSteps(z, 127/most)
	}
}

// roundSteps rounds x to whole steps, of which there are so many to 1.
func roundSteps(x []float32, many float32) {
	for i, v := range x {
		x[i] = float32(math.RoundToEven(float64(v*many))) / many
	}
}

// mulBlock sets y to the block's 128 rows of the matrix times the x that z was turned from.
func (t *trellis) mulBlock(block int, z, y []float32) {
	clear(y)
	many := codeOf(t.rate).many()
	t.tiles(block, len(z), func(in, out int, w *trellisWeights) {
		to := (*[trellisTile]float32)(y[out:])
		for i := range w {
			if t.rounds {
				roundSteps(w[i][:], many)
			}
			v := z[in+i]
			for o := range to {
				to[o] += w[i][o] * v
			}
		}
	})
	hadamard(y)
	for i := range y {
		y[i] *= scaleAt(t.out, block*trellisBlock+i)
	}
}

// row writes the weights of row i to dst. It has to make 128 rows for that, so it is slow.
func (t *trellis) row(i int, dst []float32) {
	at := i % trellisBlock
	clear(dst)
	t.tiles(i/trellisBlock, len(dst), func(in, out int, w *trellisWeights) {
		for k := range w {
			for o, v := range w[k] {
				if bits.OnesCount(uint(at&(out+o)))%2 == 1 {
					v = -v
				}
				dst[in+k] += v
			}
		}
	})
	hadamard(dst)
	k := scaleAt(t.out, i) * float32(1/(8*math.Sqrt2))
	for j := range dst {
		dst[j] *= k * scaleAt(t.in, j)
	}
}
