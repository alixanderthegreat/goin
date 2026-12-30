package main

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/alixanderthegreat/goin/cuda"
)

// TestTrellisMul holds the kernels to the CPU's product, rounded as they do, at every rate and for batches of every kind, and expects a
// row to come out the same to the bit in all of them.
func TestTrellisMul(t *testing.T) {
	index := card(t)
	const rows, cols, most = 384, 1152, 130
	g := &board{}
	if err := g.open(index, (*cuda.Device).Trellis, func() error { return nil }); err != nil {
		t.Fatal(err)
	}
	defer g.d.Close()
	var room trellisRoom
	var in, out cuda.Buf
	if err := g.d.Do(func() error {
		room, in, out = g.trellisRoom(most, cols, rows), g.alloc(most*cols), g.alloc(most*(rows+128))
		return g.err
	}); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(3, 4))
	x := make([]float32, most*cols)
	for i := range x {
		x[i] = float32(r.NormFloat64()) * float32(1+i/cols)
	}
	for rate := trellisLeast; rate <= trellisMost; rate += 2 {
		m, _ := madeTrellis(t, rows, cols, rate)
		var w []trellisMat
		if err := g.d.Do(func() error { w = g.trellises([]mat{m.part(0, 128), m.part(128, 256)}); return g.err }); err != nil {
			t.Fatal(err)
		}
		if len(w) != 1 || w[0].rows != rows {
			t.Fatalf("two parts of a matrix became %d", len(w))
		}
		m.t.rounds = true
		want, v := make([]float32, most*rows), newVec(cols)
		for i := range most {
			copy(v.f, x[i*cols:])
			m.mul(v, want[i*rows:][:rows])
		}
		first := make([]float32, rows) // of the last row, which every batch ends with
		worst := 0.0
		for _, n := range []int{1, 2, 7, 8, 9, 16, 17, 32, 33, 64, 65, 130} {
			got := make([]float32, n*(rows+128))
			if err := g.d.Do(func() error {
				g.s.Upload(in, x[(most-n)*cols:])
				g.trellisMul(&w[0], &room, in, out, rows+128, 128, n)
				if err := g.s.Sync(); err != nil {
					return err
				}
				return cuda.Download(got, out)
			}); err != nil {
				t.Fatal(err)
			}
			for i := range n {
				worst = max(worst, apart(got[i*(rows+128)+128:][:rows], want[(most-n+i)*rows:]))
			}
			last := got[(n-1)*(rows+128)+128:][:rows]
			if n == 1 {
				copy(first, last)
			} else if fmt.Sprint(first) != fmt.Sprint(last) {
				t.Errorf("rate %d: a row in a batch of %d comes out another", rate, n)
			}
		}
		if !(worst < 1e-5) {
			t.Errorf("rate %d: a row is %.3g of its size away", rate, worst)
		}
	}
}

// TestTrellisGLU expects trellisGLU to give the bits of the three products and the SwiGLU one after the other.
func TestTrellisGLU(t *testing.T) {
	index := card(t)
	const hidden, inner, most = 256, 640, 130
	g := &board{}
	if err := g.open(index, (*cuda.Device).MuseTrellis, func() error { return nil }); err != nil {
		t.Fatal(err)
	}
	defer g.d.Close()
	open, _ := madeTrellis(t, inner, hidden, 54)
	up, _ := madeTrellis(t, inner, hidden, 40)
	down, _ := madeTrellis(t, hidden, inner, 60)
	r := rand.New(rand.NewPCG(7, 8))
	x := make([]float32, most*hidden)
	for i := range x {
		x[i] = float32(r.NormFloat64()) * float32(1+i/hidden%5)
	}
	if err := g.d.Do(func() error {
		var w []trellisMat
		for _, m := range []mat{open, up, down} {
			w = append(w, g.trellises([]mat{m})...)
		}
		room := g.trellisRoom(most, inner, inner)
		in, pairs, gated, out := g.alloc(most*hidden), g.alloc(2*most*inner), g.alloc(most*inner), g.alloc(most*hidden)
		if g.err != nil {
			return g.err
		}
		g.s.Upload(in, x)
		for _, n := range []int{1, 7, 16, 17, 128, most} {
			want, got := make([]float32, n*hidden), make([]float32, n*hidden)
			g.trellisMul(&w[0], &room, in, pairs, 2*inner, 0, n)
			g.trellisMul(&w[1], &room, in, pairs, 2*inner, inner, n)
			g.s.Launch(g.k["muse_glu"], cuda.Over(n*inner, 256), pairs, gated, inner, n)
			g.trellisMul(&w[2], &room, gated, out, hidden, 0, n)
			if err := errors.Join(g.s.Sync(), cuda.Download(want, out)); err != nil {
				return err
			}
			g.s.Clear(out, n*hidden)
			g.trellisGLU(&w[0], &w[1], &w[2], &room, in, pairs, out, n)
			if err := errors.Join(g.s.Sync(), cuda.Download(got, out)); err != nil {
				return err
			}
			if !slices.Equal(got, want) || want[0] == 0 {
				t.Errorf("%d rows come out another", n)
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

// apart is how far x is from want, as a part of want's size.
func apart(x, want []float32) float64 {
	var d, size float64
	for i, v := range x {
		w := float64(want[i])
		d, size = d+(float64(v)-w)*(float64(v)-w), size+w*w
	}
	return math.Sqrt(d / size)
}

// trellised gives the small Muse, with heads wide enough to be cut from a trellis, and random trellis weights.
func trellised(t *testing.T) *muse {
	t.Helper()
	m := mustLoadMuse(t, filepath.Join("testdata", "muse-int4"))
	c := m.c
	c.KVHeads = 4
	heads, shared := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	for i := range m.layers {
		y := &m.layers[i]
		y.keys, y.values = rows{width: shared}, rows{width: shared}
		in, _ := madeTrellis(t, 2*(heads+shared), c.Hidden, 64)
		y.q, y.gate, y.k, y.v = in.part(0, heads), in.part(heads, heads), in.part(2*heads, shared), in.part(2*heads+shared, shared)
		y.o, _ = madeTrellis(t, c.Hidden, heads, 40+4*i)
		y.open, _ = madeTrellis(t, c.Inner, c.Hidden, 48+4*i)
		y.up, _ = madeTrellis(t, c.Inner, c.Hidden, 50+4*i)
		y.down, _ = madeTrellis(t, c.Hidden, c.Inner, 60)
	}
	return m
}

// TestMuseTrellis compares Muse with trellis weights on the cards with the CPU engine, which rounds as they do, one token at a time and
// in batches, which have to give the same to the bit.
func TestMuseTrellis(t *testing.T) {
	index := card(t)
	right, m := trellised(t), trellised(t)
	right.head.fine = true
	for i := range right.layers {
		y := &right.layers[i]
		for _, w := range []*mat{&y.q, &y.gate, &y.k, &y.v, &y.o, &y.open, &y.up, &y.down} {
			w.t.rounds = true
		}
	}
	one := mustMuseSeq(t, m, []int{index}, []int{2}, 300, 1, true)
	single := mustMuseSeq(t, m, []int{index}, []int{2}, 300, 1, false)
	many := mustMuseSeq(t, m, []int{index, index}, []int{1, 1}, 300, 130, false)
	r := rand.New(rand.NewPCG(5, 6))
	var worst, between float64
	for i, at := 0, 0; at < 300; i++ {
		ids := make([]int, min([]int{1, 2, 7, 8, 17, 63, 130}[i%7], 300-at))
		var want, got, alone []float32
		for j := range ids {
			ids[j] = r.IntN(m.c.Vocab)
			want, got = must(right.step(ids[j], true))(t), must(one.step(ids[j], true))(t)
			worst = max(worst, apart(got, want))
			alone = must(single.step(ids[j], true))(t)
		}
		for k, v := range must(fed(many.feed(t.Context(), ids, true)))(t) {
			between = max(between, math.Abs(float64(v-alone[k])))
		}
		at += len(ids)
	}
	t.Logf("at most %.3g of the logits' size from the CPU, and %.3g between batches", worst, between)
	if !(worst < 0.05) || between != 0 {
		t.Error("too far")
	}
}

// BenchmarkTrellis times products as Muse Glimmer has them.
func BenchmarkTrellis(b *testing.B) {
	index := card(b)
	for _, size := range [][3]int{{8704, 6656, 64}, {19968, 6656, 54}, {6656, 19968, 60}} {
		m, x := madeTrellis(b, size[0], size[1], size[2])
		for _, n := range []int{1, 8, 16, 256} {
			b.Run(fmt.Sprintf("%dx%d/rate%d/rows%d", size[0], size[1], size[2], n), func(b *testing.B) {
				g := &board{}
				if err := g.open(index, (*cuda.Device).Trellis, func() error { return nil }); err != nil {
					b.Fatal(err)
				}
				defer g.d.Close()
				if err := g.d.Do(func() error {
					w, room, in, out := g.trellises([]mat{m}), g.trellisRoom(n, m.cols, m.rows), g.alloc(n*m.cols), g.alloc(n*m.rows)
					if g.err != nil {
						return g.err
					}
					for i := range n {
						g.s.Upload(in+cuda.Buf(4*i*m.cols), x)
					}
					if err := g.s.Sync(); err != nil {
						return err
					}
					b.ResetTimer()
					for range b.N {
						g.trellisMul(&w[0], &room, in, out, m.rows, 0, n)
					}
					return g.s.Sync()
				}); err != nil {
					b.Fatal(err)
				}
			})
		}
	}
}
