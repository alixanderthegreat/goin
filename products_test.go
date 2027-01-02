package main

import (
	"math"
	"math/rand/v2"
	"slices"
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

// TestWide512 holds what AVX-512 does to what AVX2 does, and the search to plain Go's: the same bits.
func TestWide512(t *testing.T) {
	if was := wide512; was {
		defer func() { wide512 = was }()
	} else {
		t.Log("no AVX-512 here: only AVX2 and plain Go are compared")
	}
	r := rand.New(rand.NewPCG(1, 4))
	ways := []bool{false}
	if wide512 {
		ways = append(ways, true)
	}
	const rows, cols, n = 132, 264, 20
	a, x := make([]float32, rows*cols), make([]float32, n*cols)
	for _, v := range [][]float32{a, x} {
		for i := range v {
			v[i] = float32(r.NormFloat64())
		}
	}
	var products [][]float32
	for _, wide512 = range ways {
		y := make([]float32, rows*n)
		addProducts(y, n, 1, a, cols, rows, x, cols, n, cols)
		products = append(products, y)
	}
	if !slices.Equal(products[0], products[len(products)-1]) {
		t.Error("other products with AVX-512")
	}
	for rate := seekLeast; rate <= trellisMost; rate += 2 {
		w := newTrellisWriter(rate)
		before, now, want := make([]float32, len(w.before)), make([]float32, len(w.now)), make([]float32, len(w.now))
		for i := range before {
			before[i] = float32(r.IntN(3)) // so that there are equals
		}
		for j := range 9 {
			keeps, k := 16-w.fresh(j+1), w.fresh(j)
			drops := make([]uint16, 1<<keeps)
			x, y := float32(r.NormFloat64()), float32(r.NormFloat64())
			w.stepSlow(keeps, k, x, y, before, want[:1<<keeps], drops)
			for _, wide512 = range ways {
				w.step(j, x, y, before, now)
				for i, v := range now[:1<<keeps] {
					if d := v - want[i]; d > 1e-5 || d < -1e-5 { // plain Go rounds more often
						t.Fatalf("rate %d, pair %d, state %d, AVX-512 %v: %v, want %v", rate, j, i, wide512, v, want[i])
					}
				}
				if wide512 && !slices.Equal(w.back[j][:1<<keeps], drops) {
					t.Fatalf("rate %d, pair %d: other bits with AVX-512", rate, j)
				}
				copy(drops, w.back[j]) // from plain Go's to AVX2's, which AVX-512 is held to
			}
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
