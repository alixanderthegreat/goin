package main

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestProducts(t *testing.T) {
	const rows, cols = 256, 640
	r := rand.New(rand.NewPCG(1, 1))
	m := f4Matrix(rows, 768)
	for _, n := range []int{1, 2, 3, 32, 301} {
		x := make([]float32, n*768)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		got, w := m.times(x), m.floats()
		for i := range n {
			for j := range rows {
				want := dot(w[j*768:][:768], x[i*768:][:768])
				if math.Abs(float64(got[i*rows+j]-want)) > 1e-4*(1+math.Abs(float64(want))) {
					t.Fatalf("%d rows: %v at %d, %d, want %v", n, got[i*rows+j], i, j, want)
				}
			}
		}
	}
	g, want := &gram{n: cols, sum: make([]float32, cols*cols)}, make([]float32, cols*cols)
	for _, n := range []int{32, 45} {
		x := make([]float32, n*cols)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		g.add(x)
		for k := range n {
			for i := range cols {
				axpy(want[i*cols:][:cols], x[k*cols:][:cols], x[k*cols+i])
			}
		}
	}
	g.whole()
	for i, v := range want {
		if g.count != 77 || math.Abs(float64(g.sum[i]-v)) > 1e-3 {
			t.Fatalf("the gram has %v at %d, want %v", g.sum[i], i, v)
		}
	}
}

func BenchmarkTrellisWriter(b *testing.B) {
	w := newTrellisWriter(56)
	var x, y trellisWeights
	r := rand.New(rand.NewPCG(1, 1))
	for i := range x {
		for j := range x[i] {
			x[i][j] = float32(r.NormFloat64())
		}
	}
	data := make([]byte, 112)
	for b.Loop() {
		w.write(&x, data, &y)
	}
}

// BenchmarkProducts is of a part of a gram of 2048 inputs; it says how many billion products a second.
func BenchmarkProducts(b *testing.B) {
	const wide, rows = 2048, 1024
	x, y := filled(wide*rows, 0.5), make([]float32, tileRows*rows)
	for b.Loop() {
		addProducts(y, rows, 1, x, wide, tileRows, x, wide, rows, wide)
	}
	b.ReportMetric(float64(tileRows*rows*wide)*float64(b.N)/b.Elapsed().Seconds()/1e9, "G/s")
}
