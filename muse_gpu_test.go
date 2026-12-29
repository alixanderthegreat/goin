package main

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/alixanderthegreat/goin/cuda"
)

// mustMuseCards gives cards whose rings are as short as they can be.
func mustMuseCards(t *testing.T, m *muse, cards, layers []int, size, pool, rows int, exact bool) *museCards {
	t.Helper()
	defer func(was int) { museShort = was }(museShort)
	museShort = 1
	a, err := newMuseCards(m, cards, layers, size, pool, rows, exact)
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

// mustMuseSeq gives a sequence with a pool to itself.
func mustMuseSeq(t *testing.T, m *muse, cards, layers []int, size, rows int, exact bool) *museSeq {
	t.Helper()
	q := must(mustMuseCards(t, m, cards, layers, size, size, rows, exact).open())(t)
	q.placeAll()
	return q
}

// TestMuseCardGolden holds the exact kernels to the reference's own logits.
func TestMuseCardGolden(t *testing.T) {
	index := card(t)
	g := readGolden(t, "muse-int4")
	a := mustMuseSeq(t, mustLoadMuse(t, filepath.Join("testdata", "muse-int4")), []int{index}, []int{2}, len(g.IDs), 1, true)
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

// roundAsCards has the CPU engine round what the cards do: inputs to int8, and queries, weights and the cache to f16, but not the
// model's weights to bf16. That last matters more than it seems: an input that hardly moves can still move to the next int8.
func roundAsCards(m *muse) {
	m.rounds, m.head.fine = true, true
	for i := range m.layers {
		y := &m.layers[i]
		for _, w := range []*mat{&y.q, &y.k, &y.v, &y.o, &y.gate, &y.open, &y.up, &y.down} {
			w.fine = true
		}
	}
}

// TestMuseCard compares with the CPU engine over several pages of the cache, with windows that end inside a page and at its edge, and one
// so long that the cards take the cache in more than one stretch.
func TestMuseCard(t *testing.T) {
	index := card(t)
	dir := filepath.Join("testdata", "muse-int4")
	for _, window := range []int{5, 64, 70, 200, 1100} {
		tokens := max(330, window*5/4)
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
				a := mustMuseSeq(t, m, cards, layers, tokens, 1, exact)
				r := rand.New(rand.NewPCG(uint64(window), 1))
				var worst, dot, x2, y2 float64
				same := 0
				for range tokens {
					id := r.IntN(m.c.Vocab)
					want, got := must(right.step(id, true))(t), must(a.step(id, true))(t)
					for j, v := range got {
						x, y := float64(want[j]), float64(v)
						worst, dot, x2, y2 = max(worst, math.Abs(x-y)), dot+x*y, x2+x*x, y2+y*y
					}
					same += btoi(argmax(got) == argmax(want))
				}
				likeness := dot / math.Sqrt(x2*y2)
				t.Logf("window %d, exact %v, layers %v: largest difference %.3g, likeness %.6f, same choice %d of %d", window, exact, layers, worst, likeness, same, tokens)
				if exact && !(worst <= 1e-4) || !(likeness > 0.9999) {
					t.Errorf("window %d, exact %v, layers %v: too far", window, exact, layers)
				}
				if _, err := a.step(1, false); exact && a.at[0] >= a.parts[0].size && err == nil {
					t.Error("took more tokens than it has room for")
				}
			}
		}
	}
}

// TestMuseMul checks the product with int8 inputs against the same sums in plain Go.
func TestMuseMul(t *testing.T) {
	index := card(t)
	a := mustMuseCards(t, mustLoadMuse(t, filepath.Join("testdata", "muse-int4")), []int{index}, []int{2}, 1, 1, 70, false)
	g := a.parts[0]
	w := f4Matrix(137, 9*f4Group)
	r := rand.New(rand.NewPCG(7, 8))
	for _, rows := range []int{1, 2, 7, 16, 17, 32, 64, 70} {
		x, got := make([]float32, rows*w.cols), make([]float32, rows*w.rows)
		for i := range x {
			x[i] = float32(r.NormFloat64()) * float32(1+i/w.cols)
		}
		err := g.d.Do(func() error {
			on, v, y := g.matrix(w), g.vec(rows, w.cols), g.alloc(len(got))
			g.s.Upload(v.f, x)
			g.quantize(v, rows)
			g.mul(on, v, y, rows)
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
		for row := range rows {
			x := x[row*w.cols:][:w.cols]
			scale := float64(fromF16(toF16(max(slices.Max(x), -slices.Min(x)) / 127)))
			for i := range w.rows {
				var want, size float64
				for j, v := range x {
					at := (i*w.cols + j) / f4Group
					code := float64(w.f4[(i*w.cols+j)/2] >> (j % 2 * 4) & 15)
					q := math.Max(-127, math.Min(127, math.RoundToEven(float64(v)/scale)))
					part := (code + float64(f16At(w.offsets, at))) * float64(f16At(w.scales, at)) * q * scale
					want, size = want+part, size+math.Abs(part)
				}
				if v := got[row*w.rows+i]; !(math.Abs(float64(v)-want) <= 1e-6*size) {
					t.Fatalf("%d rows, row %d, output %d: %v, want %v", rows, row, i, v, want)
				}
			}
		}
	}
}

// TestMuseBatches reads the same tokens one at a time and in batches of many sizes, and expects the same logits to the bit.
func TestMuseBatches(t *testing.T) {
	index := card(t)
	dir := filepath.Join("testdata", "muse-int4")
	for _, window := range []int{5, 70, 200, 1100} {
		for _, exact := range []bool{true, false} {
			m := mustLoadMuse(t, dir)
			m.layers[0].window = window
			one := mustMuseSeq(t, m, []int{index}, []int{2}, 2300, 1, exact)
			many := mustMuseSeq(t, m, []int{index, index}, []int{1, 1}, 2300, 130, exact)
			r := rand.New(rand.NewPCG(uint64(window), 2))
			ids := make([]int, 2300)
			for i := range ids {
				ids[i] = r.IntN(m.c.Vocab)
			}
			var worst float64
			for i, at := 0, 0; at < len(ids); i++ {
				n := min([]int{1, 2, 7, 8, 63, 64, 65, 130, 200}[i%9], len(ids)-at)
				want := slices.Clone(must(fed(one.feed(t.Context(), ids[at:at+n], true)))(t))
				got := must(fed(many.feed(t.Context(), ids[at:at+n], true)))(t)
				for j, v := range got {
					worst = max(worst, math.Abs(float64(v)-float64(want[j])))
				}
				at += n
			}
			t.Logf("window %d, exact %v: largest difference %.3g", window, exact, worst)
			if worst != 0 {
				t.Errorf("window %d, exact %v: a batch changes the logits", window, exact)
			}
		}
	}
}

func f16At(b []byte, i int) float32 { return fromF16(uint16(b[2*i]) | uint16(b[2*i+1])<<8) }
