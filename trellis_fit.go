package main

import (
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
)

// trellis_fit.go: a matrix of weights made into a trellis. What counts is not how far its weights are off, but what that does to its products
// with the inputs that it gets. So it takes the inputs' gram matrix, and as GPTQ and QTIP do, the tiles of each output are written one after
// another, and each makes up for the errors of those before it.

// gram is the sum of x times x for the vectors x that a matrix gets, and how many went in.
type gram struct {
	n     int
	sum   []float32 // n rows of n
	count int
}

// trellisFit has all that the tiles of a matrix need.
type trellisFit struct {
	rows, cols, rate int
	weights          []float32 // the matrix, by rows
	in, out          []float32 // its scales, with signs
	pull             []float32 // in column j, what an error at each later input adds to what input j should be
	scale            float32   // of the tiles' weights, which in is divided by
}

const (
	fitDamp  = 0.025 // of the gram's mean diagonal, added to all of it
	fitWidth = 1.244 // the spread of weights that the codes are made for, about
)

// newTrellisFit finds the scales of a matrix, which it doesn't change.
func newTrellisFit(weights []float32, rows, cols, rate int, seed uint64) (*trellisFit, error) {
	if rows%trellisBlock != 0 || cols%trellisBlock != 0 || len(weights) != rows*cols {
		return nil, errors.New("a matrix that a trellis can't hold")
	}
	f := &trellisFit{rows: rows, cols: cols, rate: rate, weights: weights, in: make([]float32, cols), out: make([]float32, rows), scale: 1}
	signs := rand.New(rand.NewPCG(seed, uint64(rows)<<32|uint64(cols)))
	sign := func(x float32) float32 {
		if signs.Uint32()&1 == 1 {
			return -x
		}
		return x
	}
	mean := 0.0
	par(rows, func(i int) {
		row := weights[i*cols:][:cols]
		f.out[i] = float32(math.Sqrt(float64(dot(row, row)) / float64(cols)))
	})
	for _, v := range f.out {
		mean += float64(v) / float64(rows)
	}
	if mean == 0 {
		return nil, errors.New("a matrix of zeros")
	}
	for i, v := range f.out {
		f.out[i] = sign(max(v/float32(mean), 1e-3))
	}
	squares := make([][]float32, rows/trellisBlock)
	par(len(squares), func(b int) {
		x := f.mixed(b)
		sum := make([]float32, cols)
		for i := range trellisBlock {
			muladd(sum, x[i*cols:][:cols], x[i*cols:][:cols], 1)
		}
		squares[b] = sum
	})
	for j := range f.in {
		var sum float64
		for _, s := range squares {
			sum += float64(s[j])
		}
		f.in[j] = sign(max(float32(math.Sqrt(sum/float64(rows))), float32(mean)*1e-3) / fitWidth)
	}
	return f, nil
}

// mixed gives a block's 128 rows after their scales and the transform over the outputs, which leaves those of the inputs.
func (f *trellisFit) mixed(block int) []float32 {
	x := make([]float32, trellisBlock*f.cols)
	for i := range trellisBlock {
		at := block*trellisBlock + i
		axpy(x[i*f.cols:][:f.cols], f.weights[at*f.cols:][:f.cols], 1/f.out[at])
	}
	hadamardRows(x, f.cols)
	return x
}

// hadamardRows transforms the 128 rows of x, which mixes them.
func hadamardRows(x []float32, cols int) {
	for n := 1; n < trellisBlock; n *= 2 {
		for i := range trellisBlock {
			if i&n != 0 {
				continue
			}
			a, b := x[i*cols:][:cols], x[(i+n)*cols:][:cols]
			for j, v := range a {
				a[j], b[j] = v+b[j], v-b[j]
			}
		}
	}
	for i := range x {
		x[i] *= 1 / (8 * math.Sqrt2)
	}
}

// inner gives the block's tiles as they should be: 128 rows, over the inputs.
func (f *trellisFit) inner(block int) []float32 {
	x := f.mixed(block)
	for i := range trellisBlock {
		row := x[i*f.cols:][:f.cols]
		for j := range row {
			row[j] /= f.in[j]
		}
		hadamard(row)
	}
	return x
}

// turned gives the gram of the inputs as the tiles see them, with fitDamp added.
func (f *trellisFit) turned(g *gram) []float32 {
	n := f.cols
	a := make([]float32, n*n)
	par(n, func(i int) {
		row := a[i*n:][:n]
		mul(row, g.sum[i*n:][:n], f.in, f.in[i]/float32(max(g.count, 1)))
		hadamard(row)
	})
	par(n/trellisBlock, func(b int) { hadamardRows(a[b*trellisBlock*n:][:trellisBlock*n], n) })
	mean := 0.0
	for i := range n {
		mean += float64(a[i*n+i]) / float64(n)
	}
	for i := range n {
		a[i*n+i] += float32(fitDamp * mean)
	}
	return a
}

// factor makes pull from that gram, which is L times its transpose: an error e costs the squares of e*L. It uses a up.
func (f *trellisFit) factor(a []float32) error {
	n := f.cols
	if err := cholesky(a, n); err != nil {
		return err
	}
	// Each tile's part of L goes in front, so that what is left to do for a tile is its own error alone.
	const tile = trellisTile
	f.pull = make([]float32, n*n) // by input, and then by the later one that has the error
	par(n/tile, func(b int) {
		first := b * tile
		for i := first + tile; i < n; i++ {
			var y [tile]float32
			row := a[i*n+first:][:tile]
			for j := tile - 1; j >= 0; j-- { // y * L's part = row
				v := row[j]
				for k := j + 1; k < tile; k++ {
					v -= y[k] * a[(first+k)*n+first+j]
				}
				y[j] = v / a[(first+j)*n+first+j]
			}
			for j, v := range y {
				f.pull[(first+j)*n+i] = v
			}
		}
	})
	return nil
}

// cholesky makes the lower half of a into L, where a is L times its transpose.
func cholesky(a []float32, n int) error {
	const wide = 64
	for first := 0; first < n; first += wide {
		end := min(first+wide, n)
		for i := first; i < end; i++ {
			row := a[i*n:]
			for j := first; j <= i; j++ {
				v := row[j] - dot(row[:j], a[j*n:][:j])
				if j < i {
					row[j] = v / a[j*n+j]
				} else if v > 0 {
					row[i] = float32(math.Sqrt(float64(v)))
				} else {
					return errors.New("a gram matrix that isn't positive")
				}
			}
		}
		par((n-end+wide-1)/wide, func(b int) {
			for j := first; j < end; j++ { // by columns, so that the rows above stay near
				above := a[j*n:][:j]
				for i := end + b*wide; i < min(end+(b+1)*wide, n); i++ {
					row := a[i*n:]
					row[j] = (row[j] - dot(row[:j], above)) / a[j*n+j]
				}
			}
		})
	}
	return nil
}

// fitScale finds how large the tiles' weights should be, on some of them.
func (f *trellisFit) fitScale() {
	const some = 48
	var tiles [some]trellisWeights
	random := rand.New(rand.NewPCG(1, 1))
	block := f.inner(random.IntN(f.rows / trellisBlock))
	for k := range tiles {
		out, in := random.IntN(trellisBlock/trellisTile)*trellisTile, random.IntN(f.cols/trellisTile)*trellisTile
		for i := range trellisTile {
			for o := range trellisTile {
				tiles[k][i][o] = block[(out+o)*f.cols+in+i]
			}
		}
	}
	best := math.Inf(1)
	for _, scale := range []float32{0.7, 0.76, 0.82, 0.88, 0.94, 1} {
		var off [some]float64
		par(some, func(k int) {
			x := tiles[k]
			for i := range x {
				for o := range x[i] {
					x[i][o] *= scale
				}
			}
			var got trellisWeights
			newTrellisWriter(f.rate).write(&x, make([]byte, 2*f.rate), &got)
			for i := range x {
				for o, v := range x[i] {
					off[k] += float64((got[i][o] - v) / scale * (got[i][o] - v) / scale)
				}
			}
		})
		sum := 0.0
		for _, v := range off {
			sum += v
		}
		if sum < best {
			best, f.scale = sum, scale
		}
	}
}

// writeBlock writes a block's codes, and gives its tiles' weights: 128 rows, over the inputs.
func (f *trellisFit) writeBlock(block int, codes []byte) []float32 {
	n, want := f.cols, f.inner(block)
	got := make([]float32, len(want))
	par(trellisBlock/trellisTile, func(band int) {
		w, off := newTrellisWriter(f.rate), make([]float32, trellisTile*n) // by output, and then input
		var x, y trellisWeights
		for first := n - trellisTile; first >= 0; first -= trellisTile {
			for o := range trellisTile {
				row, later := want[(band*trellisTile+o)*n:][:n], first+trellisTile
				for i := range trellisTile {
					x[i][o] = f.scale*row[first+i] + dot(off[o*n+later:][:n-later], f.pull[(first+i)*n+later:][:n-later])
				}
			}
			size := 2 * f.rate
			w.write(&x, codes[(band/2*(n/trellisTile)+first/trellisTile)*2*size+band%2*size:][:size], &y)
			for o := range trellisTile {
				at := (band*trellisTile + o) * n
				for i := range trellisTile {
					got[at+first+i] = y[i][o]
					off[o*n+first+i] = f.scale*want[at+first+i] - y[i][o]
				}
			}
		}
	})
	return got
}

// scales gives the input's scales as the trellis keeps them.
func (f *trellisFit) scales() []byte {
	var b []byte
	for _, v := range f.in {
		b = binary.LittleEndian.AppendUint16(b, toF16(v/f.scale))
	}
	return b
}

// rowScales gives the scales of a block's rows, each the best for the weights that were written: tiles is what writeBlock gave, and is used up.
// It also gives the squares of what the products with the inputs are off by then, and those of the products.
func (f *trellisFit) rowScales(block int, tiles []float32, g *gram) (b []byte, lost, all float64) {
	n := f.cols
	hadamardRows(tiles, n)
	in, want := f.scales(), f.weights[block*trellisBlock*n:][:trellisBlock*n]
	par(trellisBlock, func(i int) {
		row := tiles[i*n:][:n]
		hadamard(row)
		for j := range row {
			row[j] *= scaleAt(in, j)
		}
	})
	both := make([]float32, 2*trellisBlock*n) // times the gram: the rows, and what they should be
	par((n+tileRows-1)/tileRows, func(k int) {
		first := k * tileRows
		rows := min(tileRows, n-first)
		for i, x := range [][]float32{tiles, want} {
			addProducts(both[i*trellisBlock*n+first:], 1, n, g.sum[first*n:], n, rows, x, n, trellisBlock, n)
		}
	})
	damp := f.damp(g)
	got, losts, alls := make([]uint16, trellisBlock), make([]float64, trellisBlock), make([]float64, trellisBlock)
	par(trellisBlock, func(i int) {
		q, d, w, own := tiles[i*n:][:n], both[i*n:][:n], want[i*n:][:n], both[(trellisBlock+i)*n:][:n]
		dw, dq := float64(dot(d, w)), float64(dot(d, q))
		had := float64(f.out[block*trellisBlock+i])
		got[i] = toF16(float32(nearestScale(dw+damp*float64(dot(q, w)), dq+damp*float64(dot(q, q)), had)))
		s := float64(fromF16(got[i]))
		alls[i] = float64(dot(own, w))
		losts[i] = alls[i] - 2*s*dw + s*s*dq
	})
	for i, v := range got {
		b, lost, all = binary.LittleEndian.AppendUint16(b, v), lost+losts[i], all+alls[i]
	}
	return b, lost, all
}

// damp is what turned adds, as the gram has it before it is turned.
func (f *trellisFit) damp(g *gram) float64 {
	sum := 0.0
	for i := range f.cols {
		sum += float64(g.sum[i*f.cols+i]) * fitDamp / float64(f.cols)
	}
	return sum
}

// nearestScale is the best for a row, if its products with itself and with what it should be say so, and isn't far from the one it had.
func nearestScale(with, own, had float64) float64 {
	if best := with / own; own > 0 && best/had > 0.25 && best/had < 4 {
		return best
	}
	return had
}

// write makes the blocks from first on, count of them, as newTrellis takes a matrix of that many rows. It also gives the error of the products
// with the inputs of the gram, as a part of their own squares.
func (f *trellisFit) write(first, count int, g *gram) (data []byte, off float64) {
	size := trellisBlock * f.cols / 128 * f.rate
	codes, out := make([]byte, size*count), []byte{}
	var lost, all float64
	for b := range count {
		scales, l, a := f.rowScales(first+b, f.writeBlock(first+b, codes[b*size:][:size]), g)
		out, lost, all = append(out, scales...), lost+l, all+a
	}
	return append(append(codes, f.scales()...), out...), lost / all
}
