package main

import (
	"errors"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// mustAssisted gives sequences of the small Muse with its drafter, each with pages of its own.
func mustAssisted(t *testing.T, m *muse, d *drafter, layers []int, size, rows, count int, exact bool) []*museSeq {
	t.Helper()
	a := mustMuseCards(t, m, slices.Repeat([]int{card(t)}, len(layers)), layers, size, count*size, rows, false)
	if err := a.assist(d, exact); err != nil {
		t.Fatal(err)
	}
	a.checked(16)
	var all []*museSeq
	for i := range count {
		q := must(a.open())(t)
		pages := make([]int32, pagesOf(size))
		for j := range pages {
			pages[j] = int32(i + count*j)
		}
		q.place(0, pages)
		all = append(all, q)
	}
	return all
}

// TestDraftCard compares the drafter on the cards with the one on the CPU, after steps, batches and ways back, with windows that end in
// a page and at its edge, and past the end of its ring. With int8 the least difference on the way moves a few inputs a whole step, which
// shows in so small a model: most drafts differ a little, and only those where nothing moved tell that the sums are the same.
func TestDraftCard(t *testing.T) {
	closest := math.Inf(1) // of the drafts with int8
	for _, window := range []int{9, 64, 100, 1100} {
		for _, exact := range []bool{true, false} {
			for _, layers := range [][]int{{2}, {1, 1}} {
				dir := filepath.Join("testdata", "muse-int4")
				m, right := mustLoadMuse(t, dir), mustLoadMuse(t, dir)
				roundAsCards(right)
				d, onCard := mustDrafter(t, right), mustDrafter(t, m)
				d.c.Window, onCard.c.Window, d.rounds = window, window, !exact
				d.fc.fine = !exact
				for i := range d.layers {
					y := &d.layers[i]
					for _, w := range []*mat{&y.q, &y.k, &y.v, &y.o, &y.open, &y.up, &y.down} {
						w.fine = !exact
					}
				}
				right.head.fine = !exact
				for i := range right.layers { // so that the big model can go back with its drafter
					right.layers[i].window = 5
				}
				for i := range m.layers {
					m.layers[i].window = 5
				}
				tokens := max(500, 2*window)
				q := mustAssisted(t, m, onCard, layers, tokens+100, 130, 1, exact)[0]
				r := rand.New(rand.NewPCG(uint64(window), 1))
				var ids []int
				var dot, x2, y2, worst float64
				var same, all int
				for at := 0; at < tokens; {
					if back := r.IntN(60); r.IntN(5) == 0 && at > back+1 { // only as far as its ring reaches
						at -= back
						ids, d.now = ids[:at], at
						if err := q.restore(&mark{pos: at}); err != nil {
							t.Fatal(err)
						}
						right.now = at
						for i := range right.layers {
							right.layers[i].keys.n, right.layers[i].values.n = at, at
						}
					}
					n := []int{1, 2, 7, 16, 65, 130}[r.IntN(6)]
					var more []int
					for range n {
						more = append(more, r.IntN(m.c.Vocab))
						must(right.step(more[len(more)-1], false))(t)
						d.read(right.tapped)
					}
					must(fed(q.feed(t.Context(), more, false)))(t)
					ids, at = append(ids, more...), at+n
					id, block := r.IntN(m.c.Vocab), d.c.Draft.Block
					want, logits := d.draft(id, &right.embed, &right.head)
					if f := must(q.guess(id, block+3))(t); len(f.ids) != block+4 {
						t.Fatalf("%d guesses, want %d", len(f.ids)-1, block+3)
					}
					best, gates := q.found(block - 1)
					got := onCard.path(id, best, gates)
					made, last := make([]float32, len(got)*m.c.Vocab), q.parts[len(layers)-1]
					if err := last.d.Do(func() error { return cuda.Download(made, last.draft.logits) }); err != nil {
						t.Fatal(err)
					}
					far := 0.0
					for i, row := range logits {
						for j, x := range row {
							y := float64(made[i*m.c.Vocab+j])
							far, dot, x2, y2 = max(far, math.Abs(float64(x)-y)), dot+float64(x)*y, x2+float64(x)*float64(x), y2+y*y
						}
						same += btoi(got[i] == want[i])
						all++
					}
					if worst = max(worst, far); !exact {
						closest = min(closest, far)
					}
				}
				likeness := dot / math.Sqrt(x2*y2)
				t.Logf("window %d, exact %v, layers %v: largest difference %.3g, likeness %.6f, same choice %d of %d", window, exact, layers, worst, likeness, same, all)
				least, share := 0.9999, 0.9
				if !exact {
					least, share = 0.997, 0.6
				}
				if !(likeness > least) || float64(same) < share*float64(all) {
					t.Errorf("window %d, exact %v, layers %v: too far", window, exact, layers)
				}
			}
		}
	}
	if !(closest < 1e-3) {
		t.Errorf("no draft with int8 is nearer than %v", closest)
	}
}

// TestRank has dflash_best find the likeliest of many tokens, some of them level.
func TestRank(t *testing.T) {
	g := &board{}
	if err := g.open(card(t), (*cuda.Device).Draft, func() error { return nil }); err != nil {
		t.Fatal(err)
	}
	defer g.d.Close()
	const rows, vocab = 5, 20000
	r := rand.New(rand.NewPCG(3, 4))
	logits, found := make([]float32, rows*vocab), make([]int32, rows*2*(1+draftRoom))
	for i := range logits {
		logits[i] = float32(math.Round(r.NormFloat64()*1000) / 100)
	}
	if err := g.d.Do(func() error {
		x, y := g.alloc(len(logits)), g.alloc(len(found))
		if g.err != nil {
			return g.err
		}
		g.s.Upload(x, logits)
		g.s.Launch(g.k["dflash_best"], cuda.Grid{X: rows, Block: 256}, x, y, vocab, mostRanked, draftRoom)
		if err := g.s.Sync(); err != nil {
			return err
		}
		return cuda.Download(found, y)
	}); err != nil {
		t.Fatal(err)
	}
	for i := range rows {
		row := found[i*2*(1+draftRoom):]
		if n := int(row[0]); n < mostRanked || n > draftRoom || !slices.Equal(rank(row)[:mostRanked], bestOf(logits[i*vocab:][:vocab], mostRanked)) {
			t.Errorf("row %d: other tokens, of %d found", i, n)
		}
	}
}

// TestFew compares few with sums on the CPU, in the drafter's sizes, and logs its time beside gemm's.
func TestFew(t *testing.T) {
	g := &board{}
	if err := g.open(card(t), (*cuda.Device).Draft, func() error { return nil }); err != nil {
		t.Fatal(err)
	}
	defer g.d.Close()
	r := rand.New(rand.NewPCG(5, 6))
	random := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = fromF16(toF16(float32(r.NormFloat64())))
		}
		return x
	}
	const in, most = 6656, 16
	for _, outs := range []int{1664, 256} {
		w, x := random(outs*in), random(most*in)
		if err := g.d.Do(func() error {
			m, a, b := halfMat{out: outs, in: in, w: g.halves(w)}, g.floats(x), g.alloc(most*outs)
			if g.err != nil {
				return g.err
			}
			for _, rows := range []int{1, 15, most} {
				g.few(&m, a, b, rows)
				got := make([]float32, rows*outs)
				if err := errors.Join(g.s.Sync(), cuda.Download(got, b)); err != nil {
					return err
				}
				worst := 0.0
				for i, v := range got {
					want := 0.0
					for j, u := range w[i%outs*in:][:in] {
						want += float64(u) * float64(x[i/outs*in+j])
					}
					worst = max(worst, math.Abs(want-float64(v)))
				}
				if !(worst < 1e-3) {
					t.Errorf("%d outputs, %d rows: %.3g away", outs, rows, worst)
				}
			}
			for name, run := range map[string]func(){"few": func() { g.few(&m, a, b, most) }, "gemm": func() { g.gemm(&m, a, b, most, false) }} {
				begin := time.Now()
				for range 200 {
					run()
				}
				if err := g.s.Sync(); err != nil {
					return err
				}
				t.Logf("%d outputs: %s takes %v", outs, name, time.Since(begin)/200)
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
}

// TestMuseCheck is TestCheck with Muse Glimmer, whose drafter guesses meanwhile.
func TestMuseCheck(t *testing.T) {
	index := card(t)
	for _, layers := range [][]int{{2}, {1, 1}} {
		m := mustLoadMuse(t, filepath.Join("testdata", "muse-int4"))
		one := mustMuseSeq(t, m, slices.Repeat([]int{index}, len(layers)), layers, 640, 1, false)
		all := mustAssisted(t, m, mustDrafter(t, m), layers, 640, 70, 2, false)
		testCheck(t, one, []stepChecker{all[0], all[1]}, 16, true, func(s, n int) (ids []int) {
			r := rand.New(rand.NewPCG(uint64(s), 5))
			for range n {
				ids = append(ids, r.IntN(m.c.Vocab))
			}
			return ids
		})
	}
}
