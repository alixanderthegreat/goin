package main

import (
	"context"
	"errors"
	"math/rand/v2"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"
)

func mustTalks(t *testing.T, n, size, pool int) *talks {
	t.Helper()
	a, err := newTalks(newTapes(n, pool), size, pool)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// idsFrom gives n tokens that no other start has.
func idsFrom(start, n int) (ids []int) {
	for i := range n {
		ids = append(ids, start+i)
	}
	return ids
}

// ask runs a request that makes no reply.
func ask(t *testing.T, a *talks, ids []int) (k *talk, reused int) {
	t.Helper()
	k, err := a.take(t.Context(), ids)
	if err != nil {
		t.Fatal(err)
	}
	defer a.give(k)
	logits, reused, err := k.read(t.Context(), ids, 64, len(ids))
	if err != nil || !slices.Equal(logits, logitsOf(ids)) {
		t.Fatalf("other logits, or error %v", err)
	}
	return k, reused
}

func whole(t *testing.T, a *talks) {
	t.Helper()
	seen := slices.Clone(a.free)
	for _, k := range a.all {
		if len(k.ids) > len(k.pages)*pageTokens {
			t.Errorf("%d tokens in %d pages", len(k.ids), len(k.pages))
		}
		seen = append(seen, k.pages...)
	}
	slices.Sort(seen)
	for i := range a.total {
		if len(seen) != a.total || seen[i] != int32(i) {
			t.Fatalf("the pages are %v", seen)
		}
	}
}

func TestTalksTake(t *testing.T) {
	a := mustTalks(t, 2, 6400, 12800)
	one, two := idsFrom(1e4, 1000), idsFrom(2e4, 2000)
	x, _ := ask(t, a, one)
	y, _ := ask(t, a, two)
	if x == y {
		t.Fatal("a second conversation took the first one's place")
	}
	if k, reused := ask(t, a, append(slices.Clone(one), 1, 2, 3)); k != x || reused != 1000 {
		t.Errorf("the first one's next request reused %d", reused)
	}
	if k, reused := ask(t, a, append(slices.Clone(two), 1, 2, 3)); k != y || reused != 2000 {
		t.Errorf("the second one's next request reused %d", reused)
	}
	// One that shares only a start with the longer takes the shorter, which costs less to lose.
	if k, _ := ask(t, a, append(slices.Clone(two[:100]), idsFrom(3e4, 100)...)); k != x {
		t.Error("a long conversation was lost for a short start")
	}
	y.used = time.Now().Add(-10 * time.Hour)
	if k, _ := ask(t, a, idsFrom(4e4, 100)); k != y {
		t.Error("one that nobody wants any more was kept")
	}
	whole(t, a)
}

func TestTalksPool(t *testing.T) {
	const page = pageTokens
	a := mustTalks(t, 2, 10*page, 12*page)
	one, two := idsFrom(1e4, 9*page), idsFrom(2e4, 5*page)
	x, _ := ask(t, a, one[:4*page])
	ask(t, a, one)
	ask(t, a, two) // takes 2 pages of the first, which goes back to its mark at 4
	whole(t, a)
	if len(x.pages) != 4 || len(a.free) != 3 {
		t.Errorf("the first has %d pages, and %d are free", len(x.pages), len(a.free))
	}
	if k, reused := ask(t, a, one[:6*page]); k != x || reused != 4*page {
		t.Errorf("the first reused %d", reused)
	}
	whole(t, a)

	// Both in use: one is refused the page that would take it past its share only when the other waits too.
	x, _ = a.take(t.Context(), one)
	y, _ := a.take(t.Context(), two)
	if _, _, err := x.read(t.Context(), one[:7*page]); err != nil {
		t.Fatal(err)
	}
	if _, _, err := y.read(t.Context(), two[:5*page]); err != nil {
		t.Fatal(err)
	}
	soon, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	if _, err := x.step(soon, 1); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("with the other at work: %v", err)
	}
	got := make(chan error)
	go func() { _, err := y.step(t.Context(), 1); got <- err }()
	if _, err := x.step(t.Context(), 1); !errors.Is(err, errFull) {
		t.Errorf("with the other waiting: %v", err)
	}
	select {
	case err := <-got:
		t.Errorf("it didn't wait: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	a.give(x)
	if err := <-got; err != nil {
		t.Errorf("after the first ended: %v", err)
	}
	a.give(y)
	whole(t, a)

	// Two long requests at once: one lets go of what it had, and gets its turn.
	var both sync.WaitGroup
	for _, ids := range [][]int{one[:9*page], idsFrom(5e4, 9*page)} {
		both.Go(func() { ask(t, a, ids) })
	}
	both.Wait()
	whole(t, a)
}

// TestTalksRandom runs many requests at once over a pool that is too small for them, and checks every answer.
func TestTalksRandom(t *testing.T) {
	for _, reach := range []int{-1, 0, 100} {
		testTalksRandom(t, reach)
	}
}

// testTalksRandom has engines that go back as loose does with that reach, or only to marks if it is -1.
func testTalksRandom(t *testing.T, reach int) {
	const size, pool, count = 1000, 1700, 3
	engines := newTapes(count, pool)
	for i, e := range engines {
		if reach >= 0 {
			engines[i] = &loose{tape: e.(*tape), reach: reach}
		}
	}
	a, err := newTalks(engines, size, pool)
	if err != nil {
		t.Fatal(err)
	}
	var all sync.WaitGroup
	var mu sync.Mutex
	saved, full, gone := 0, 0, 0
	ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
	defer cancel()
	missing := func() bool { // something that is a matter of timing hasn't happened yet
		mu.Lock()
		defer mu.Unlock()
		return saved == 0 || full == 0 || gone == 0
	}
	for who := range 6 {
		all.Go(func() {
			r := rand.New(rand.NewPCG(uint64(who), 5))
			ids := idsFrom(who*1e6, 100)
			for i := 0; i < 400 || missing(); i++ {
				ids = slices.Clone(ids[:1+r.IntN(len(ids))])
				for range r.IntN(500) {
					ids = append(ids, who*1e6+r.IntN(3))
				}
				ids = ids[:min(len(ids), size-1)]
				k, err := a.take(ctx, ids)
				if err != nil {
					t.Error(err)
					return
				}
				own, leave := ctx, func() {}
				if r.IntN(10) == 0 {
					own, leave = context.WithTimeout(ctx, time.Duration(r.IntN(100))*time.Microsecond)
				}
				logits, reused, err := k.read(own, ids, r.IntN(len(ids)+1), len(ids))
				for err == nil && len(ids) < size && r.IntN(150) != 0 {
					if r.IntN(20) == 0 {
						runtime.Gosched() // so that they meet on one processor too
					}
					next := who*1e6 + r.IntN(3)
					if logits, err = k.step(own, next); err == nil {
						ids = append(ids, next)
					}
				}
				leave()
				a.give(k)
				mu.Lock()
				saved += reused
				switch {
				case errors.Is(err, errFull):
					full++
				case errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil:
					gone++
				case err != nil:
					t.Error(err)
				case !slices.Equal(logits, logitsOf(ids)):
					t.Error("the logits of other tokens")
				}
				mu.Unlock()
				if t.Failed() {
					return
				}
			}
		})
	}
	all.Wait()
	whole(t, a)
	t.Logf("%d tokens reused; %d replies ended for want of room, %d callers left", saved, full, gone)
	if missing() {
		t.Error("something never happened")
	}
}

// stepper is an engine that the card tests also step by hand.
type stepper interface {
	engine
	step(id int, want bool) ([]float32, error)
}

// TestTogether runs conversations at the same time on the card, over a pool that is too small for them, and compares
// every logit, by its bits, with an engine that has a card and a pool to itself.
func TestTogether(t *testing.T) {
	index := card(t)
	eachKind(t, [][]int{{5}, {2, 3}, {1, 3, 1}}, func(t *testing.T, seed int, layers []int) {
		dir := makeModel(t, uint64(seed))
		cards := slices.Repeat([]int{index}, len(layers))
		alone := mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false, 64, false)
		var engines []engine
		for _, q := range mustSeqs(t, mustLoad(t, dir), cards, layers, 640, 768, false, 64, false, 2) {
			engines = append(engines, q)
		}
		t.Logf("layers %v", layers)
		testTogether(t, alone, engines, 640, 768, 0, func(who int) []int { return testIDs(alone.parts[0].c, 600, uint64(10*seed+who)) })
	})
}

// TestMuseTogether does so for Muse Glimmer, whose batches may be cut anywhere.
func TestMuseTogether(t *testing.T) {
	index := card(t)
	for _, layers := range [][]int{{2}, {1, 1}} {
		m := mustLoadMuse(t, filepath.Join("testdata", "muse-int4"))
		m.layers[0].window = 70
		cards := slices.Repeat([]int{index}, len(layers))
		alone := mustMuseSeq(t, m, cards, layers, 640, 1, false)
		a := mustMuseCards(t, m, cards, layers, 640, 768, 64, false)
		if err := a.assist(mustDrafter(t, m), false); err != nil {
			t.Fatal(err)
		}
		var engines []engine
		for range 2 {
			engines = append(engines, must(a.open())(t))
		}
		t.Logf("layers %v", layers)
		testTogether(t, alone, engines, 640, 768, 5, func(who int) (ids []int) {
			r := rand.New(rand.NewPCG(uint64(who), 3))
			for range 600 {
				ids = append(ids, r.IntN(m.c.Vocab))
			}
			return ids
		})
	}
}

func testTogether(t *testing.T, alone stepper, engines []engine, size, pool, drafts int, idsOf func(who int) []int) {
	a, err := newTalks(engines, size, pool)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range a.all {
		k.drafts = drafts
	}
	type request struct {
		ids  []int
		want [][]float32 // after the prompt, and after each token of the reply
	}
	var jobs [2][]request
	for who := range jobs {
		ids := idsOf(who)
		for _, n := range []int{150, 290, 450, 451, 200, 420} {
			x := request{ids: ids[:n]}
			if err := alone.reset(); err != nil {
				t.Fatal(err)
			}
			logits := must(fed(alone.feed(t.Context(), x.ids, true)))(t)
			for range 40 {
				x.want = append(x.want, slices.Clone(logits))
				logits = must(alone.step(argmax(logits), true))(t)
			}
			jobs[who] = append(jobs[who], x)
		}
	}
	var all sync.WaitGroup
	var reused, full [len(jobs)]int
	for who := range jobs {
		all.Go(func() {
			for i, x := range jobs[who] {
				k, err := a.take(t.Context(), x.ids)
				if err != nil {
					t.Error(err)
					return
				}
				got, n, err := k.read(t.Context(), x.ids, 40, len(x.ids))
				reused[who] += n
				for j, want := range x.want {
					if errors.Is(err, errFull) {
						full[who]++
						break
					}
					if err != nil || !slices.Equal(got, want) {
						t.Errorf("conversation %d, request %d: other logits %d tokens on, or error %v", who, i, j, err)
						break
					}
					got, err = k.step(t.Context(), argmax(want))
				}
				a.give(k)
			}
		})
	}
	all.Wait()
	whole(t, a)
	t.Logf("reused %v, ended for want of room %v", reused, full)
	if reused[0]+reused[1] == 0 {
		t.Error("nothing was reused")
	}
}
