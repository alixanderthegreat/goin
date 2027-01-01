package main

import (
	"math"
	"math/rand/v2"
	"testing"
)

// costOf is how far the products of a matrix's rows are off for the inputs of a gram, as a part of the products' own squares.
func costOf(want, got []float32, g *gram) float64 {
	var off, all float64
	d := make([]float32, g.n)
	for at := 0; at < len(want); at += g.n {
		a, b := want[at:][:g.n], got[at:][:g.n]
		for i := range d {
			d[i] = a[i] - b[i]
		}
		for i := range d {
			row := g.sum[i*g.n:][:g.n]
			off += float64(d[i]) * float64(dot(row, d))
			all += float64(a[i]) * float64(dot(row, a))
		}
	}
	return off / all
}

// madeGram gives the gram of inputs that depend on each other, as a model's do.
func madeGram(n, count int, random *rand.Rand) *gram {
	g := &gram{n: n, sum: make([]float32, n*n), count: count}
	x, hidden := make([]float32, n), make([]float32, n/8)
	ways := make([]float32, n*len(hidden))
	for i := range ways {
		ways[i] = float32(random.NormFloat64())
	}
	for range count {
		for i := range hidden {
			hidden[i] = float32(random.NormFloat64()) / float32(1+i/8)
		}
		for i := range x {
			x[i] = dot(ways[i*len(hidden):][:len(hidden)], hidden) + 0.3*float32(random.NormFloat64())
		}
		for i, v := range x {
			axpy(g.sum[i*n:][:n], x, v)
		}
	}
	return g
}

func TestTrellisFit(t *testing.T) {
	const rows, cols, rate = 128, 256, 48
	random := rand.New(rand.NewPCG(1, 2))
	w := make([]float32, rows*cols)
	for i := range w {
		w[i] = 0.02 * float32(random.NormFloat64()*math.Exp(0.5*math.Sin(float64(i%cols))))
	}
	plain := &gram{n: cols, sum: make([]float32, cols*cols), count: 1}
	for i := range cols {
		plain.sum[i*cols+i] = 1
	}
	g := madeGram(cols, 2000, random)
	fit := func(by *gram) []float32 {
		f, err := newTrellisFit(w, rows, cols, rate, 1)
		if err != nil {
			t.Fatal(err)
		}
		if err := f.factor(f.turned(by)); err != nil {
			t.Fatal(err)
		}
		f.fitScale()
		data, _ := f.write(0, 1, by)
		m := must(newTrellis(rows, cols, rate, data))(t)
		got := make([]float32, len(w))
		par(rows, func(i int) { m.row(i, got[i*cols:][:cols]) })
		return got
	}
	blind, sighted := fit(plain), fit(g)
	without, with := costOf(w, blind, g), costOf(w, sighted, g)
	if t.Logf("the products are off by %.5f, and by %.5f without the gram", with, without); with > without/4 {
		t.Error("the gram helps too little")
	}
	if got := costOf(w, blind, plain); got > 0.018 {
		t.Errorf("the weights are off by %.5f", got)
	}
}
