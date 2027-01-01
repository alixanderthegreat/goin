package main

import (
	"encoding/binary"
	"errors"
	"math"

	"github.com/alixanderthegreat/goin/cuda"
)

// trellis_card.go: trellis_fit.go's work on a card, for matrices of a real size.

// fitCard is a card with room for matrices of up to so many weights, rows and inputs.
type fitCard struct {
	*board
	most, rows, cols      int
	square, side          cuda.Buf // the turned gram, which becomes pull, and a panel of it on its side
	plain, want, got, off cuda.Buf // by rows: the tiles as they should be, with what earlier errors add, as written, and the difference
	codes, back           cuda.Buf
	panel                 []float32
	upright               []float32
}

const fitBatch = 1024 // inputs that a gram gets at once

func newFitCard(index, most, rows, cols int) (*fitCard, error) {
	c := &fitCard{board: &board{}, most: most, rows: rows, cols: cols,
		panel: make([]float32, trellisBlock*cols), upright: make([]float32, trellisBlock*cols)}
	err := c.open(index, (*cuda.Device).Seek, func() error {
		c.square, c.side = c.alloc(cols*cols), c.alloc(trellisBlock*cols)
		c.plain, c.want, c.got, c.off = c.alloc(most), c.alloc(most), c.alloc(most), c.alloc(most)
		c.codes, c.back = c.alloc(most/256*trellisMost/2), c.alloc(rows/trellisTile*trellisPairs*seekStates/2)
		return c.err
	})
	return c, err
}

// seekStates is how many states seek.cu has room for, which is enough from seekLeast on.
const (
	seekStates = 2048
	seekLeast  = 40
)

// addTo adds the gram matrix of a batch to sum. The batch is there twice, in f16 and in f32, with a row for each of n inputs.
func (c *fitCard) addTo(s *cuda.Stream, sum, halves, whole cuda.Buf, n int) {
	s.Launch(c.k["gemm_f16f32_tc80"], cuda.Grid{X: (n + 127) / 128, Y: (n + 127) / 128, Block: 256},
		halves, whole, cuda.Buf(0), n, fitBatch, n, sum, 1)
}

// sums adds by times a * the transpose of w to y.
func (c *fitCard) sums(a cuda.Buf, aStride int, w cuda.Buf, wStride int, y cuda.Buf, yStride, rows, outs, cols int, by float32) {
	c.s.Launch(c.k["trellis_sums"], cuda.Grid{X: (outs + 31) / 32, Y: (rows + 31) / 32, Block: 256},
		a, aStride, w, wStride, y, yStride, rows, outs, cols, by)
}

func at(b cuda.Buf, values int) cuda.Buf { return b + cuda.Buf(4*values) }

// factor leaves in square what trellisFit.factor calls pull, of the turned gram a. It goes by panels of 128 rows: the processor solves one, and
// the card takes what it explains from all that follow.
func (c *fitCard) factor(a []float32, n int) error {
	if err := cuda.Upload(c.square, a); err != nil {
		return err
	}
	const wide = trellisBlock
	for first := 0; first < n; first += wide {
		p, end := c.panel[:wide*n], first+wide
		if err := c.s.Sync(); err != nil {
			return err
		}
		if err := cuda.Download(p, at(c.square, first*n)); err != nil {
			return err
		}
		if err := solvePanel(p, n, first); err != nil {
			return err
		}
		if left := n - end; left > 0 {
			up := c.upright[:left*wide]
			par((left+255)/256, func(b int) {
				for i := b * 256; i < min((b+1)*256, left); i++ {
					for k := range wide {
						up[i*wide+k] = p[k*n+end+i]
					}
				}
			})
			if err := cuda.Upload(c.side, up); err != nil {
				return err
			}
			c.sums(c.side, wide, c.side, wide, at(c.square, end*n+end), n, left, left, wide, -1)
		}
		pullPanel(p, n, first)
		if err := c.s.Sync(); err != nil {
			return err
		}
		if err := cuda.Upload(at(c.square, first*n), p); err != nil {
			return err
		}
	}
	return nil
}

// solvePanel makes 128 rows of a gram, from column first on, into those of the transpose of L.
func solvePanel(p []float32, n, first int) error {
	row := func(j int) []float32 { return p[j*n+first:][:n-first] }
	solve := func(j, from, to int) {
		for k := range j {
			axpy(row(j)[from:to], row(k)[from:to], -row(k)[j])
		}
	}
	for j := range trellisBlock {
		solve(j, j, trellisBlock)
		if d := row(j)[j]; !(d > 0) {
			return errors.New("a gram matrix that isn't positive")
		}
		by := float32(1 / math.Sqrt(float64(row(j)[j])))
		for i := j; i < trellisBlock; i++ {
			row(j)[i] *= by
		}
	}
	const piece = 512
	left := n - first - trellisBlock
	par((left+piece-1)/piece, func(b int) {
		from := trellisBlock + b*piece
		to := min(from+piece, n-first)
		for j := range trellisBlock {
			solve(j, from, to)
			by := 1 / row(j)[j]
			for i, v := range row(j)[from:to] {
				row(j)[from+i] = v * by
			}
		}
	})
	return nil
}

// pullPanel takes each tile's own part of L out of the rows that solvePanel made.
func pullPanel(p []float32, n, first int) {
	const piece, tile = 512, trellisTile
	par((n-first+piece-1)/piece, func(b int) {
		for t := 0; t < trellisBlock; t += tile {
			from, to := max(first+b*piece, first+t+tile), min(first+(b+1)*piece, n)
			if from >= to {
				continue
			}
			for j := tile - 1; j >= 0; j-- {
				mine := p[(t+j)*n:][:n]
				for k := j + 1; k < tile; k++ {
					axpy(mine[from:to], p[(t+k)*n:][from:to], -mine[first+t+k])
				}
				by := 1 / mine[first+t+j]
				for i, v := range mine[from:to] {
					mine[from+i] = v * by
				}
			}
		}
	})
}

// write makes the whole matrix of f. inner has its tiles as they should be and a its turned gram, both of which it uses up, and sum is the
// gram on the card. It also gives the error of the products with the inputs of the gram, over some of the rows, as a part of their own squares.
func (c *fitCard) write(f *trellisFit, inner, a []float32, sum cuda.Buf, g *gram) (data []byte, off float64, err error) {
	n, rows, code := f.cols, f.rows, codeOf(f.rate)
	if rows*n > c.most || rows > c.rows || n > c.cols || f.rate < seekLeast {
		return nil, 0, errors.New("a matrix that there is no room for")
	}
	if err := c.factor(a, n); err != nil {
		return nil, 0, err
	}
	if err := cuda.Upload(c.plain, inner); err != nil {
		return nil, 0, err
	}
	c.s.Copy(c.want, c.plain, rows*n)
	for first := n - trellisBlock; first >= 0; first -= trellisBlock {
		later := first + trellisBlock
		if later < n {
			c.sums(at(c.off, later), n, at(c.square, first*n+later), n, at(c.want, first), n, rows, trellisBlock, n-later, 1)
		}
		for i := later - trellisTile; i >= first; i -= trellisTile {
			if next := i + trellisTile; next < later {
				c.sums(at(c.off, next), n, at(c.square, i*n+next), n, at(c.want, i), n, rows, trellisTile, later-next, 1)
			}
			c.s.Launch(c.k["trellis_seek"], cuda.Grid{X: rows / trellisTile, Block: 256}, at(c.want, i), at(c.plain, i), at(c.got, i), at(c.off, i),
				at(c.codes, i/trellisTile*f.rate), c.back, n, n/trellisTile*f.rate, f.rate, int(code.mult), code.turn, int(code.first), int(code.second))
		}
		if err := c.s.Sync(); err != nil { // or the driver's queue would hold thousands
			return nil, 0, err
		}
	}
	data = make([]byte, rows*n/128*f.rate)
	if err := errors.Join(cuda.Download(data, c.codes), cuda.Download(inner, c.got)); err != nil {
		return nil, 0, err
	}
	in := f.scales()
	data = append(data, in...)
	par(rows/trellisBlock, func(b int) {
		block := inner[b*trellisBlock*n:][:trellisBlock*n]
		hadamardRows(block, n)
		for i := range trellisBlock {
			row := block[i*n:][:n]
			hadamard(row)
			for j := range row {
				row[j] *= scaleAt(in, j)
			}
		}
	})
	// The best scale of a row takes its products with the gram, and so does the error.
	some := min(rows, 512)
	c.s.Clear(c.want, rows*n)
	c.s.Clear(c.plain, some*n)
	if err := errors.Join(c.s.Sync(), cuda.Upload(c.off, inner), cuda.Upload(c.got, f.weights[:some*n])); err != nil {
		return nil, 0, err
	}
	c.sums(c.off, n, sum, n, c.want, n, rows, n, n, 1)
	c.sums(c.got, n, sum, n, c.plain, n, some, n, n, 1)
	drawn, own := make([]float32, rows*n), make([]float32, some*n)
	if err := errors.Join(c.s.Sync(), cuda.Download(drawn, c.want), cuda.Download(own, c.plain)); err != nil {
		return nil, 0, err
	}
	damp, out, lost, all := f.damp(g), make([]byte, 2*rows), make([]float64, rows), make([]float64, rows)
	par(rows, func(i int) {
		q, d, w := inner[i*n:][:n], drawn[i*n:][:n], f.weights[i*n:][:n]
		dw, dq := float64(dot(d, w)), float64(dot(d, q))
		v := toF16(float32(nearestScale(dw+damp*float64(dot(q, w)), dq+damp*float64(dot(q, q)), float64(f.out[i]))))
		binary.LittleEndian.PutUint16(out[2*i:], v)
		if i < some {
			s := float64(fromF16(v))
			all[i] = float64(dot(own[i*n:][:n], w))
			lost[i] = all[i] - 2*s*dw + s*s*dq
		}
	})
	var a1, l1 float64
	for i := range some {
		a1, l1 = a1+all[i], l1+lost[i]
	}
	return append(data, out...), l1 / a1, nil
}

// inners gives all blocks' tiles as they should be.
func (f *trellisFit) inners() []float32 {
	size := trellisBlock * f.cols
	x := make([]float32, f.rows*f.cols)
	par(f.rows/trellisBlock, func(b int) {
		mul(x[b*size:][:size], f.inner(b), filled(size, 1), f.scale)
	})
	return x
}

func filled(n int, v float32) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = v
	}
	return x
}
