package main

import (
	"context"
	"errors"
	"math/rand/v2"
	"slices"
	"testing"
)

// tape is an engine that remembers its tokens, in pages of a memory that it may share, as on a card.
type tape struct {
	mem   []int
	table []int32
	pos   int
	fed   int
	fail  bool
}

func newTapes(n, pool int) (all []engine) {
	mem := make([]int, pagesOf(pool)*pageTokens)
	for range n {
		all = append(all, &tape{mem: mem})
	}
	return all
}

func (e *tape) show(pictures) {}

func (e *tape) place(at int, pages []int32) { e.table = append(e.table[:at:at], pages...) }

func (e *tape) at(i int) *int { return &e.mem[int(e.table[i/pageTokens])*pageTokens+i%pageTokens] }

func (e *tape) feed(ctx context.Context, ids []int, want bool) ([]float32, int, error) {
	if e.fail {
		*e.at(e.pos) = -1
		e.pos++
		return nil, 0, errors.New("failed")
	}
	err := ctx.Err()
	if err != nil {
		ids = ids[:len(ids)/2] // half way
	}
	for _, id := range ids {
		*e.at(e.pos) = id
		e.pos++
	}
	e.fed += len(ids)
	if !want || err != nil {
		return nil, len(ids), err
	}
	x := make([]float32, e.pos)
	for i := range x {
		x[i] = float32(*e.at(i))
	}
	return x, len(ids), nil
}

func logitsOf(ids []int) (x []float32) {
	for _, id := range ids {
		x = append(x, float32(id))
	}
	return x
}

func (e *tape) save() (*mark, error) {
	k := &mark{pos: e.pos}
	for i := range e.pos {
		k.recent = append(k.recent, *e.at(i))
	}
	return k, nil
}

func (e *tape) restore(k *mark) error {
	for i, id := range k.recent {
		if *e.at(i) != id {
			return errors.New("the tokens before the mark have changed")
		}
	}
	e.pos = k.pos
	return nil
}

func (e *tape) reset() error { e.pos = 0; return nil }

// loose is a tape that can go back without a mark, but not further than reach from the furthest it was, unless reach is 0.
type loose struct {
	*tape
	reach, low int
}

func (e *loose) back(n int) bool { return n >= e.low }

func (e *loose) feed(ctx context.Context, ids []int, want bool) ([]float32, int, error) {
	x, n, err := e.tape.feed(ctx, ids, want)
	if e.reach > 0 {
		e.low = max(e.low, e.pos-e.reach)
	}
	return x, n, err
}

func (e *loose) restore(k *mark) error {
	if !e.back(k.pos) {
		if len(k.recent) != k.pos {
			return errors.New("too far back without a mark")
		}
		e.low = k.pos
	}
	return e.tape.restore(k)
}

func (e *loose) reset() error { e.low = 0; return e.tape.reset() }

// talkOf is a conversation with a pool to itself.
func talkOf(t *testing.T, e engine, size int) *talk {
	t.Helper()
	all, err := newTalks([]engine{e}, size, size)
	if err != nil {
		t.Fatal(err)
	}
	all.all[0].busy = true
	return all.all[0]
}

func newTape() *tape { return newTapes(1, 1<<16)[0].(*tape) }

func upTo(n int) (ids []int) {
	for i := range n {
		ids = append(ids, i+1)
	}
	return ids
}

func TestTalk(t *testing.T) {
	e := newTape()
	k := talkOf(t, e, 1<<16)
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
		{"the same again", upTo(120), nil, 120},
		{"another end", other(130, 110), []int{105}, 100},
		{"back past a mark", other(130, 104), nil, 100},
		{"only the system prompt the same", other(50, 20), []int{0, 50, 99}, 10},
		{"shorter than a mark", upTo(5), nil, 0},
		{"nothing the same", other(30, 0), nil, 0},
		{"one token", upTo(1), []int{1}, 0},
		{"one token again", upTo(1), nil, 1},
	} {
		e.fed = 0
		logits, reused, err := k.read(t.Context(), x.ids, x.cuts...)
		if err != nil {
			t.Fatalf("%s: %v", x.name, err)
		}
		if reused != x.reused || e.fed != len(x.ids)-x.reused {
			t.Errorf("%s: reused %d and read %d of %d, want %d reused", x.name, reused, e.fed, len(x.ids), x.reused)
		}
		if want := logitsOf(x.ids); !slices.Equal(logits, want) {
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

// TestTalkRepeat asks the same again after a reply, which may spoil the logits it got, and with and without a mark at the end.
func TestTalkRepeat(t *testing.T) {
	e := newTape()
	k := talkOf(t, e, 1<<16)
	for i, x := range []struct {
		cuts   []int
		reused int
	}{{[]int{20}, 0}, {[]int{20, 50}, 20}, {[]int{20, 50}, 50}, {nil, 50}} {
		logits, reused, err := k.read(t.Context(), upTo(50), x.cuts...)
		if err != nil || reused != x.reused || !slices.Equal(logits, logitsOf(upTo(50))) {
			t.Fatalf("time %d: reused %d, want %d; error %v; or the logits are others", i, reused, x.reused, err)
		}
		clear(logits)
		if got, err := k.step(t.Context(), 7); err != nil || !slices.Equal(got, logitsOf(append(upTo(50), 7))) {
			t.Fatalf("time %d: a step went wrong, error %v", i, err)
		}
	}
}

// TestTalkFailure expects nothing read before a failure to be trusted after it.
func TestTalkFailure(t *testing.T) {
	e := newTape()
	k := talkOf(t, e, 1<<16)
	if _, _, err := k.read(t.Context(), upTo(50), 20, 50); err != nil {
		t.Fatal(err)
	}
	e.fail = true
	if _, _, err := k.read(t.Context(), upTo(60)); err == nil {
		t.Fatal("no error")
	}
	e.fail = false
	if _, err := k.step(t.Context(), 1); err == nil {
		t.Error("stepped on after a failure")
	}
	logits, reused, err := k.read(t.Context(), upTo(60))
	if err != nil || reused != 0 || !slices.Equal(logits, logitsOf(upTo(60))) {
		t.Errorf("after a failure: reused %d, error %v", reused, err)
	}
}

// TestTalkCancel expects a request that was given up to be taken up where it was left.
func TestTalkCancel(t *testing.T) {
	e := newTape()
	k := talkOf(t, e, 1<<16)
	gone, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := k.read(gone, upTo(100)); !errors.Is(err, context.Canceled) {
		t.Fatalf("error %v", err)
	}
	logits, reused, err := k.read(t.Context(), upTo(100))
	if err != nil || reused != 50 || !slices.Equal(logits, logitsOf(upTo(100))) {
		t.Errorf("reused %d, error %v", reused, err)
	}
}

// fed drops the count of tokens.
func fed(x []float32, _ int, err error) ([]float32, error) { return x, err }

// TestTalkRandom compares every answer with a fresh engine's, over requests that part from the last anywhere.
func TestTalkRandom(t *testing.T) {
	marked, some := testTalkRandom(t, newTape()), testTalkRandom(t, &loose{tape: newTape(), reach: 30})
	roaming := testTalkRandom(t, &loose{tape: newTape()})
	if marked == 0 || some <= marked || roaming <= some {
		t.Errorf("reused %d tokens with marks, %d with some freedom, and %d without the need for any", marked, some, roaming)
	}
}

func testTalkRandom(t *testing.T, e engine) (saved int) {
	r := rand.New(rand.NewPCG(1, 2))
	k := talkOf(t, e, 1<<16)
	l, ok := e.(*loose)
	free := ok && l.reach == 0
	ids := upTo(20)
	for i := range 3000 {
		before := ids
		ids = slices.Clone(ids[:1+r.IntN(len(ids))])
		for range r.IntN(40) {
			ids = append(ids, r.IntN(3))
		}
		cuts := []int{r.IntN(len(ids) + 1), len(ids)}
		logits, reused, err := k.read(t.Context(), ids, cuts...)
		if err != nil {
			t.Fatal(err)
		}
		if free && i > 0 && reused < same(before, ids)-1 {
			t.Fatalf("request %d: reused %d of %d", i, reused, same(before, ids))
		}
		saved += reused
		for range r.IntN(5) {
			ids = append(ids, r.IntN(3))
			if logits, err = k.step(t.Context(), ids[len(ids)-1]); err != nil {
				t.Fatal(err)
			}
		}
		if !slices.Equal(logits, logitsOf(ids)) {
			t.Fatalf("request %d: got the logits of other tokens", i)
		}
		if len(k.marks) > maxMarks {
			t.Fatalf("%d marks", len(k.marks))
		}
	}
	return saved
}

// same counts the tokens that a and b both start with.
func same(a, b []int) (n int) {
	for n < min(len(a), len(b)) && a[n] == b[n] {
		n++
	}
	return n
}

// TestReuse holds a conversation on the card and compares every logit, by its bits, with an engine that reads
// each request whole.
func TestReuse(t *testing.T) {
	index := card(t)
	eachKind(t, [][]int{{5}, {2, 3}, {1, 3, 1}}, func(t *testing.T, seed int, layers []int) {
		dir := makeModel(t, uint64(seed))
		cards := slices.Repeat([]int{index}, len(layers))
		engines := [2]*seq{}
		for i := range engines {
			engines[i] = mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false, 64, false)
		}
		kept, whole := engines[0], engines[1]
		k := talkOf(t, kept, 640)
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
				got, want = must(k.step(t.Context(), id))(t), must(whole.step(id, true))(t)
			}
		}
	})
}

// TestReuseBites spoils one saved buffer at a time and expects other logits: a mark holds nothing that isn't needed.
func TestReuseBites(t *testing.T) {
	index := card(t)
	dir := makeModel(t, 1)
	m := mustLoad(t, dir)
	m.mtp = nil // what it guesses changes no logits: TestGuess is for it
	g := mustGPUs(t, m, []int{index, index}, []int{2, 3}, 320, false, 0, false)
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
