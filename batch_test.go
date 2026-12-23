package main

import (
	"math"
	"slices"
	"testing"
)

// TestBatch reads the same tokens one at a time and in batches of many sizes. Without the tensor cores every
// logit must have the same bits, then and for the tokens after, which depend on all the state left behind.
func TestBatch(t *testing.T) {
	index := card(t)
	for seed, layers := range [][]int{{5}, {5}, {2, 3}, {1, 3, 1}} {
		dir := makeModel(t, uint64(seed))
		cards := slices.Repeat([]int{index}, len(layers))
		one := mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false)
		for _, fast := range []bool{false, true} {
			many := mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false)
			if err := many.batches(100, fast); err != nil {
				t.Fatal(err)
			}
			for _, sizes := range [][]int{{2}, {3, 1, 5}, {7, 16, 17}, {64, 1}, {99, 100}, {250}} {
				ids := testIDs(one.parts[0].c, 600, uint64(seed))
				var worst, dot, a, b float64
				at := 0
				for i := 0; at < 500; i++ {
					n := sizes[i%len(sizes)]
					var want []float32
					for _, id := range ids[at : at+n] {
						want = must(one.step(id, true))(t)
					}
					got := must(fed(many.feed(t.Context(), ids[at:at+n], true)))(t)
					at += n
					if i%4 == 3 { // and one alone
						want, got = must(one.step(ids[at], true))(t), must(many.step(ids[at], true))(t)
						at++
					}
					for j, w := range want {
						x, y := float64(w), float64(got[j])
						worst = max(worst, math.Abs(x-y))
						dot, a, b = dot+x*y, a+x*x, b+y*y
					}
				}
				cosine := dot / math.Sqrt(a*b)
				if !fast && worst != 0 {
					t.Errorf("layers %v, batches of %v: logits differ by %v (cosine %v)", layers, sizes, worst, cosine)
				}
				if fast {
					t.Logf("layers %v, fast batches of %v: largest difference %.3g, cosine %.6f", layers, sizes, worst, cosine)
					if !(cosine > 0.99) {
						t.Errorf("layers %v, fast batches of %v: cosine %v", layers, sizes, cosine)
					}
				}
				for _, g := range []*gpus{one, many} {
					if err := g.reset(); err != nil {
						t.Fatal(err)
					}
				}
			}
		}
	}
}

func must(x []float32, err error) func(*testing.T) []float32 {
	return func(t *testing.T) []float32 {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
}
