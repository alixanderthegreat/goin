package main

import (
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"
)

// TestMuseRing feeds a sequence with short rings and one that forgets nothing the same tokens, and has both go back at random: a little,
// or to a mark. Every logit has to be the same to the bit.
func TestMuseRing(t *testing.T) {
	index := card(t)
	const size, rows = 1600, 70
	for _, layers := range [][]int{{2}, {1, 1}} {
		for _, exact := range []bool{false, true} {
			m := mustLoadMuse(t, filepath.Join("testdata", "muse-int4"))
			m.layers[0].window = 100
			cards := slices.Repeat([]int{index}, len(layers))
			short := mustMuseSeq(t, m, cards, layers, size, rows, exact)
			all, err := newMuseCards(m, cards, layers, size, size, rows, exact) // its rings are as long as the sequence
			if err != nil {
				t.Fatal(err)
			}
			whole := must(all.open())(t)
			whole.placeAll()
			if a, b := short.parts[0].ring.tokens, whole.parts[0].ring.tokens; a != 192 || b != size {
				t.Fatalf("rings of %d and %d tokens", a, b)
			}
			r := rand.New(rand.NewPCG(8, 9))
			var marks []*mark
			free, copied, refused := 0, 0, 0
			for range 400 {
				at := short.at[0]
				switch n := max(0, at-r.IntN(300)); {
				case r.IntN(3) > 0 && at < size-200:
				case len(marks) > 0 && r.IntN(2) == 0 || at >= size-200:
					i := 0
					if len(marks) > 0 {
						i = r.IntN(len(marks))
						n = marks[i].pos
						copied += btoi(!short.back(n))
						marks = marks[:i+1]
						must(0, short.restore(marks[i]))(t)
					} else {
						n = 0
						must(0, short.reset())(t)
					}
					must(0, whole.restore(&mark{pos: n}))(t)
				case short.back(n):
					free++
					must(0, short.restore(&mark{pos: n}))(t)
					must(0, whole.restore(&mark{pos: n}))(t)
					marks = slices.DeleteFunc(marks, func(k *mark) bool { return k.pos > n })
				default:
					refused++
					if short.restore(&mark{pos: n}) == nil {
						t.Fatalf("went back from %d to %d, which the ring has lost", at, n)
					}
				}
				ids := make([]int, 1+r.IntN(150))
				for i := range ids {
					ids[i] = r.IntN(m.c.Vocab)
				}
				want := slices.Clone(must(fed(whole.feed(t.Context(), ids, true)))(t))
				if got := must(fed(short.feed(t.Context(), ids, true)))(t); !slices.Equal(got, want) {
					t.Fatalf("layers %v, exact %v: other logits at %d", layers, exact, short.at[0])
				}
				if r.IntN(3) == 0 && len(marks) < 12 {
					marks = append(marks, must(short.save())(t))
				}
			}
			t.Logf("layers %v, exact %v: went back %d times freely and %d by a copy; %d times it couldn't", layers, exact, free, copied, refused)
			if free == 0 || copied == 0 || refused == 0 {
				t.Error("something never happened")
			}
			if err := all.close(); err != nil {
				t.Error(err)
			}
		}
	}
}
