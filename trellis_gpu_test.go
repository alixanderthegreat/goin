package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/alixanderthegreat/goin/cuda"
)

// TestTrellisMul holds the kernels to the CPU's product, at every rate and for batches of every kind, and expects a row to come out
// the same to the bit in all of them.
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
		want, v, size := make([]float32, most*rows), newVec(cols), 0.0
		for i := range most {
			copy(v.f, x[i*cols:])
			m.mul(v, want[i*rows:][:rows])
		}
		for _, v := range want {
			size += float64(v) * float64(v) / float64(len(want))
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
				for j, v := range got[i*(rows+128)+128:][:rows] {
					worst = max(worst, math.Abs(float64(v-want[(most-n+i)*rows+j])))
				}
			}
			last := got[(n-1)*(rows+128)+128:][:rows]
			if n == 1 {
				copy(first, last)
			} else if fmt.Sprint(first) != fmt.Sprint(last) {
				t.Errorf("rate %d: a row in a batch of %d comes out another", rate, n)
			}
		}
		if size = math.Sqrt(size); !(worst < 0.01*size) {
			t.Errorf("rate %d: %.3g away, of values of about %.3g", rate, worst, size)
		}
	}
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

// TestMuseTrellis compares Muse with trellis weights on the cards with the CPU engine, one token at a time and in batches, which have
// to give the same to the bit.
func TestMuseTrellis(t *testing.T) {
	index := card(t)
	right, m := trellised(t), trellised(t)
	right.head.fine = true
	one := mustMuseSeq(t, m, []int{index}, []int{2}, 300, 1, true)
	single := mustMuseSeq(t, m, []int{index}, []int{2}, 300, 1, false)
	many := mustMuseSeq(t, m, []int{index, index}, []int{1, 1}, 300, 130, false)
	r := rand.New(rand.NewPCG(5, 6))
	var worst, apart float64
	for i, at := 0, 0; at < 300; i++ {
		ids := make([]int, min([]int{1, 2, 7, 8, 17, 63, 130}[i%7], 300-at))
		var want, got, alone []float32
		for j := range ids {
			ids[j] = r.IntN(m.c.Vocab)
			want, got = must(right.step(ids[j], true))(t), must(one.step(ids[j], true))(t)
			for k, v := range got {
				worst = max(worst, math.Abs(float64(v-want[k])))
			}
			alone = must(single.step(ids[j], true))(t)
		}
		for k, v := range must(fed(many.feed(t.Context(), ids, true)))(t) {
			apart = max(apart, math.Abs(float64(v-alone[k])))
		}
		at += len(ids)
	}
	t.Logf("largest difference from the CPU %.3g, and between batches %.3g", worst, apart)
	if !(worst < 0.05) || apart != 0 {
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
