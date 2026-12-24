package main

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/alixanderthegreat/goin/cuda"
)

func mustMuseCards(t *testing.T, m *muse, cards, layers []int, size int, exact bool) *museCards {
	t.Helper()
	a, err := newMuseCards(m, cards, layers, size, exact)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := a.close(); err != nil {
			t.Error(err)
		}
	})
	return a
}

// TestMuseCardGolden holds the exact kernels to the reference's own logits.
func TestMuseCardGolden(t *testing.T) {
	index := card(t)
	g := readGolden(t, "muse-int4")
	a := mustMuseCards(t, mustLoadMuse(t, filepath.Join("testdata", "muse-int4")), []int{index}, []int{2}, len(g.IDs), true)
	var worst float64
	for i, id := range g.IDs {
		for j, v := range must(a.step(id, true))(t) {
			worst = max(worst, math.Abs(float64(v)-float64(g.Logits[i][j])))
		}
	}
	t.Logf("largest logit difference %.3g", worst)
	if !(worst <= 1e-4) {
		t.Errorf("largest difference %v", worst)
	}
}

// roundAsCards has the CPU engine round what the cards do: inputs to int8 and the cache to f16, but not the weights to bf16. That
// last matters more than it seems: an input that hardly moves can still move to the next int8.
func roundAsCards(m *muse) {
	m.rounds, m.head.fine = true, true
	for i := range m.layers {
		y := &m.layers[i]
		for _, w := range []*mat{&y.q, &y.k, &y.v, &y.o, &y.gate, &y.open, &y.up, &y.down} {
			w.fine = true
		}
	}
}

// TestMuseCard compares with the CPU engine over several pages of the cache, with windows that end inside a page and at its edge.
func TestMuseCard(t *testing.T) {
	index := card(t)
	dir := filepath.Join("testdata", "muse-int4")
	for _, window := range []int{5, 64, 70, 200} {
		for _, exact := range []bool{true, false} {
			for _, layers := range [][]int{{2}, {1, 1}} {
				right, m := mustLoadMuse(t, dir), mustLoadMuse(t, dir)
				if !exact {
					roundAsCards(right)
				}
				for _, x := range []*muse{right, m} {
					x.layers[0].window = window
				}
				cards := slices.Repeat([]int{index}, len(layers))
				a := mustMuseCards(t, m, cards, layers, 330, exact)
				r := rand.New(rand.NewPCG(uint64(window), 1))
				var worst, dot, x2, y2 float64
				same := 0
				for range 330 {
					id := r.IntN(m.c.Vocab)
					want, got := must(right.step(id, true))(t), must(a.step(id, true))(t)
					for j, v := range got {
						x, y := float64(want[j]), float64(v)
						worst, dot, x2, y2 = max(worst, math.Abs(x-y)), dot+x*y, x2+x*x, y2+y*y
					}
					same += btoi(argmax(got) == argmax(want))
				}
				likeness := dot / math.Sqrt(x2*y2)
				t.Logf("window %d, exact %v, layers %v: largest difference %.3g, likeness %.6f, same choice %d of 330", window, exact, layers, worst, likeness, same)
				if exact && !(worst <= 1e-4) || !(likeness > 0.9999) {
					t.Errorf("window %d, exact %v, layers %v: too far", window, exact, layers)
				}
				if _, err := a.step(1, false); exact && a.pos >= a.parts[0].size && err == nil {
					t.Error("took more tokens than it has room for")
				}
			}
		}
	}
}

// TestMuseMul checks the product with int8 inputs against the same sums in plain Go.
func TestMuseMul(t *testing.T) {
	index := card(t)
	a := mustMuseCards(t, mustLoadMuse(t, filepath.Join("testdata", "muse-int4")), []int{index}, []int{2}, 1, false)
	g := a.parts[0]
	w := f4Matrix(37, 9*f4Group)
	r := rand.New(rand.NewPCG(7, 8))
	x := make([]float32, w.cols)
	var most float32
	for i := range x {
		x[i] = float32(r.NormFloat64())
		most = max(most, x[i], -x[i])
	}
	got := make([]float32, w.rows)
	err := g.d.Do(func() error {
		on, v, y := g.matrix(w), g.vec(w.cols), g.alloc(w.rows)
		g.s.Upload(v.f, x)
		g.quantize(v)
		g.mul(on, v, y)
		if g.err != nil {
			return g.err
		}
		if err := g.s.Sync(); err != nil {
			return err
		}
		return cuda.Download(got, y)
	})
	if err != nil {
		t.Fatal(err)
	}
	scale := float64(fromF16(toF16(most / 127)))
	for i := range got {
		var want, size float64
		for j, v := range x {
			at := i*w.cols/f4Group + j/f4Group
			code := float64(w.f4[(i*w.cols+j)/2] >> (j % 2 * 4) & 15)
			q := math.Max(-127, math.Min(127, math.RoundToEven(float64(v)/scale)))
			part := (code + float64(f16At(w.offsets, at))) * float64(f16At(w.scales, at)) * q * scale
			want, size = want+part, size+math.Abs(part)
		}
		if d := math.Abs(float64(got[i]) - want); !(d <= 1e-6*size) {
			t.Errorf("row %d: %v, want %v", i, got[i], want)
		}
	}
}

func f16At(b []byte, i int) float32 { return fromF16(uint16(b[2*i]) | uint16(b[2*i+1])<<8) }
