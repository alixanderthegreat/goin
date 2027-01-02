package main

import "sync"

// products.go: products of whole matrices on the processor, for making weights. They go by tiles that stay in its caches.

const (
	tileRows = 128 // of weights, which are a multiple of 4
	tileCols = 256
)

var productRoom = sync.Pool{New: func() any { return new([tileRows * tileCols]float32) }}

// addProducts adds row i of a times row j of b to y[i*down+j*along]. The rows have n values, a multiple of 8, and a has a multiple of 4 of them.
func addProducts(y []float32, down, along int, a []float32, aWide, aRows int, b []float32, bWide, bRows, n int) {
	tile := productRoom.Get().(*[tileRows * tileCols]float32)
	defer productRoom.Put(tile)
	for top := 0; top < aRows; top += tileRows {
		rows := min(tileRows, aRows-top)
		for left := 0; left < n; left += tileCols {
			cols := min(tileCols, n-left)
			for i := range rows { // together, or the rows would push each other out of the cache
				copy(tile[i*cols:][:cols], a[(top+i)*aWide+left:])
			}
			j := 0
			for ; wide512 && j+6 <= bRows; j += 6 {
				x := b[j*bWide+left:]
				x = x[:5*bWide+cols]
				for i := 0; i < rows; i += 4 {
					var sums [24]float32
					dot4x6wide(&tile[i*cols], cols, &x[0], bWide, cols, &sums)
					for r := range 4 {
						at := (top+i+r)*down + j*along
						for k, v := range sums[6*r:][:6] {
							y[at+k*along] += v
						}
					}
				}
			}
			for ; j+3 <= bRows; j += 3 {
				x := b[j*bWide+left:]
				x = x[:2*bWide+cols]
				for i := 0; i < rows; i += 4 {
					var sums [12]float32
					dot4x3(&tile[i*cols], cols, &x[0], bWide, cols, &sums)
					for r := range 4 {
						at := (top+i+r)*down + j*along
						y[at] += sums[3*r]
						y[at+along] += sums[3*r+1]
						y[at+2*along] += sums[3*r+2]
					}
				}
			}
			for ; j < bRows; j++ {
				for i := range rows {
					y[(top+i)*down+j*along] += dot(tile[i*cols:][:cols], b[j*bWide+left:][:cols])
				}
			}
		}
	}
}

// times gives the products of m with every row of x, by the rows of x.
func (m *mat) times(x []float32) []float32 {
	n := len(x) / m.cols
	y := make([]float32, n*m.rows)
	par((m.rows+tileRows-1)/tileRows, func(k int) {
		p := m.part(k*tileRows, min(tileRows, m.rows-k*tileRows))
		addProducts(y[k*tileRows:], 1, m.rows, p.floatsAlone(), m.cols, p.rows, x, m.cols, n, m.cols)
	})
	return y
}

// floatsAlone is floats for a caller that is in par already.
func (m *mat) floatsAlone() []float32 {
	x := make([]float32, m.rows*m.cols)
	for i := range m.rows {
		m.row(i, x[i*m.cols:][:m.cols])
	}
	return x
}

// add takes the rows of x into the lower half of the gram.
func (g *gram) add(x []float32) {
	n, count := g.n, len(x)/g.n
	wide := (count + 7) / 8 * 8
	side := make([]float32, n*wide)
	par((n+tileRows-1)/tileRows, func(k int) {
		for i := k * tileRows; i < min((k+1)*tileRows, n); i++ {
			for j := range count {
				side[i*wide+j] = x[j*n+i]
			}
		}
	})
	last := (n+tileRows-1)/tileRows - 1
	par(last+1, func(k int) { // the widest first, so that the workers end together
		first := (last - k) * tileRows
		rows := min(tileRows, n-first)
		addProducts(g.sum[first*n:], n, 1, side[first*wide:], wide, rows, side, wide, first+rows, wide)
	})
	g.count += count
}

// whole copies the lower half of the gram to the upper one.
func (g *gram) whole() {
	n := g.n
	const some = 64
	par((n+some-1)/some, func(b int) {
		first := b * some
		for from := 0; from < first+some; from += some {
			for i := first; i < min(first+some, n); i++ {
				for j := from; j < min(from+some, i); j++ {
					g.sum[j*n+i] = g.sum[i*n+j]
				}
			}
		}
	})
}
