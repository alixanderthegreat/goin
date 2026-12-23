package main

import (
	"context"
	"errors"
	"math/rand/v2"
	"slices"
	"testing"
)

// tape is an engine that remembers its tokens. Rows past a restore are gone, as on a card they'd be written over.
type tape struct {
	ids  []int
	fed  int
	fail bool
}

func (e *tape) feed(ctx context.Context, ids []int, want bool) ([]float32, int, error) {
	if e.fail {
		e.ids = append(e.ids, -1)
		return nil, 0, errors.New("failed")
	}
	if ctx.Err() != nil { // half way
		e.ids = append(e.ids, ids[:len(ids)/2]...)
		return nil, len(ids) / 2, ctx.Err()
	}
	e.ids = append(e.ids, ids...)
	e.fed += len(ids)
	if !want {
		return nil, len(ids), nil
	}
	return e.logits(), len(ids), nil
}

func (e *tape) logits() []float32 {
	x := make([]float32, len(e.ids))
	for i, id := range e.ids {
		x[i] = float32(id)
	}
	return x
}

func (e *tape) save() (*mark, error) { return &mark{pos: len(e.ids), recent: slices.Clone(e.ids)}, nil }

func (e *tape) restore(k *mark) error {
	if k.pos > len(e.ids) || !slices.Equal(k.recent, e.ids[:k.pos]) {
		return errors.New("the tokens before the mark have changed")
	}
	e.ids = e.ids[:k.pos]
	return nil
}

func (e *tape) reset() error { e.ids = e.ids[:0]; return nil }

func upTo(n int) (ids []int) {
	for i := range n {
		ids = append(ids, i+1)
	}
	return ids
}

func TestTalk(t *testing.T) {
	e := &tape{}
	k, err := newTalk(e)
	if err != nil {
		t.Fatal(err)
	}
	other := func(n, from int) []int { // the first from tokens of upTo, then others
		ids := upTo(n)
		for i := from; i < n; i++ {
			ids[i] += 1000
		}
		return ids
	}
	for _, x := range []struct {
		name   string
		ids    []int
		cuts   []int
		reused int
	}{
		{"the first", upTo(100), []int{10, 100}, 0},
		{"longer", upTo(120), []int{120}, 100},
		{"the same again", upTo(120), nil, 100},
		{"another end", other(130, 110), []int{105}, 100},
		{"back past a mark", other(130, 104), nil, 100},
		{"only the system prompt the same", other(50, 20), []int{0, 50, 99}, 10},
		{"shorter than a mark", upTo(5), nil, 0},
		{"nothing the same", other(30, 0), nil, 0},
		{"one token", upTo(1), []int{1}, 0},
		{"one token again", upTo(1), nil, 0},
	} {
		e.fed = 0
		logits, reused, err := k.read(t.Context(), x.ids, x.cuts...)
		if err != nil {
			t.Fatalf("%s: %v", x.name, err)
		}
		if reused != x.reused || e.fed != len(x.ids)-x.reused {
			t.Errorf("%s: reused %d and read %d of %d, want %d reused", x.name, reused, e.fed, len(x.ids), x.reused)
		}
		if want := (&tape{ids: x.ids}).logits(); !slices.Equal(logits, want) {
			t.Errorf("%s: got the logits of other tokens", x.name)
		}
	}
	if _, _, err := k.read(t.Context(), nil); err == nil {
		t.Error("read nothing without an error")
	}
	if _, _, err := k.read(t.Context(), upTo(9), 5, 3); err == nil {
		t.Error("took cuts out of order")
	}
}

// TestTalkFailure expects nothing read before a failure to be trusted after it.
func TestTalkFailure(t *testing.T) {
	e := &tape{}
	k, _ := newTalk(e)
	if _, _, err := k.read(t.Context(), upTo(50), 20, 50); err != nil {
		t.Fatal(err)
	}
	e.fail = true
	if _, _, err := k.read(t.Context(), upTo(60)); err == nil {
		t.Fatal("no error")
	}
	e.fail = false
	if _, err := k.step(1); err == nil {
		t.Error("stepped on after a failure")
	}
	logits, reused, err := k.read(t.Context(), upTo(60))
	if err != nil || reused != 0 || !slices.Equal(logits, (&tape{ids: upTo(60)}).logits()) {
		t.Errorf("after a failure: reused %d, error %v", reused, err)
	}
}

// TestTalkCancel expects a request that was given up to be taken up where it was left.
func TestTalkCancel(t *testing.T) {
	e := &tape{}
	k, _ := newTalk(e)
	gone, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := k.read(gone, upTo(100)); !errors.Is(err, context.Canceled) {
		t.Fatalf("error %v", err)
	}
	logits, reused, err := k.read(t.Context(), upTo(100))
	if err != nil || reused != 50 || !slices.Equal(logits, (&tape{ids: upTo(100)}).logits()) {
		t.Errorf("reused %d, error %v", reused, err)
	}
}

// fed drops the count of tokens.
func fed(x []float32, _ int, err error) ([]float32, error) { return x, err }

// TestTalkRandom compares every answer with a fresh engine's, over requests that part from the last anywhere.
func TestTalkRandom(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	k, _ := newTalk(&tape{})
	ids, saved := upTo(20), 0
	for i := range 3000 {
		ids = slices.Clone(ids[:1+r.IntN(len(ids))])
		for range r.IntN(40) {
			ids = append(ids, r.IntN(3))
		}
		cuts := []int{r.IntN(len(ids) + 1), len(ids)}
		logits, reused, err := k.read(t.Context(), ids, cuts...)
		if err != nil {
			t.Fatal(err)
		}
		saved += reused
		for range r.IntN(5) {
			ids = append(ids, r.IntN(3))
			if logits, err = k.step(ids[len(ids)-1]); err != nil {
				t.Fatal(err)
			}
		}
		if !slices.Equal(logits, (&tape{ids: ids}).logits()) {
			t.Fatalf("request %d: got the logits of other tokens", i)
		}
		if len(k.marks) > maxMarks {
			t.Fatalf("%d marks", len(k.marks))
		}
	}
	if saved == 0 {
		t.Error("nothing was ever reused")
	}
}

// TestReuse holds a conversation on the card and compares every logit, by its bits, with an engine that reads
// each request whole.
func TestReuse(t *testing.T) {
	index := card(t)
	for seed, layers := range [][]int{{5}, {2, 3}, {1, 3, 1}} {
		dir := makeModel(t, uint64(seed))
		cards := slices.Repeat([]int{index}, len(layers))
		engines := [2]*gpus{}
		for i := range engines {
			engines[i] = mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false)
			if err := engines[i].batches(64, false); err != nil {
				t.Fatal(err)
			}
		}
		kept, whole := engines[0], engines[1]
		k, err := newTalk(kept)
		if err != nil {
			t.Fatal(err)
		}
		a, b := testIDs(whole.parts[0].c, 600, uint64(seed)), testIDs(whole.parts[0].c, 600, uint64(seed)+100)
		part := func(n, from int) []int { return slices.Concat(a[:from], b[from:n]) }
		for i, x := range []struct {
			ids    []int
			cuts   []int
			reused int
		}{
			{a[:301], []int{43, 299}, 0}, {part(420, 300), []int{419}, 299}, {part(450, 300), nil, 419},
			{part(333, 100), []int{331}, 43}, {part(333, 100), nil, 331}, {part(500, 20), nil, 0},
		} {
			got, reused, err := k.read(t.Context(), x.ids, x.cuts...)
			if err != nil {
				t.Fatal(err)
			}
			if reused != x.reused {
				t.Errorf("layers %v, request %d: reused %d, want %d", layers, i, reused, x.reused)
			}
			if err := whole.reset(); err != nil {
				t.Fatal(err)
			}
			want := must(fed(whole.feed(t.Context(), x.ids, true)))(t)
			for j := range 12 { // and a reply, which depends on all the state
				if !slices.Equal(got, want) {
					t.Fatalf("layers %v, request %d: other logits %d tokens on", layers, i, j)
				}
				id := argmax(want)
				got, want = must(k.step(id))(t), must(whole.step(id, true))(t)
			}
		}
	}
}

// TestReuseBites spoils one saved buffer at a time and expects other logits: a mark holds nothing that isn't needed.
func TestReuseBites(t *testing.T) {
	index := card(t)
	dir := makeModel(t, 1)
	g := mustGPUs(t, mustLoad(t, dir), []int{index, index}, []int{2, 3}, 320, false)
	ids := testIDs(g.parts[0].c, 120, 1)
	const cut = 99
	must(fed(g.feed(t.Context(), ids[:cut], false)))(t)
	k, err := g.save()
	if err != nil {
		t.Fatal(err)
	}
	after := func() (all []float32) {
		if err := g.restore(k); err != nil {
			t.Fatal(err)
		}
		for _, id := range ids[cut:] {
			all = append(all, must(g.step(id, true))(t)...)
		}
		return all
	}
	want := after()
	if !slices.Equal(after(), want) {
		t.Fatal("two restores of one mark differ")
	}
	for i, state := range k.state {
		for j, values := range state {
			good := slices.Clone(values)
			clear(values)
			if slices.Equal(after(), want) {
				t.Errorf("card %d's buffer %d of %d values doesn't matter", i, j, len(values))
			}
			copy(values, good)
		}
	}
	k.recent[0]++
	if slices.Equal(after(), want) {
		t.Error("the recent tokens don't matter")
	}
}
