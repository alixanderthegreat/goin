package main

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// checkTape is a tape that takes guesses.
type checkTape struct {
	*tape
	start int
	on    []int
	r     *rand.Rand
}

// guess says 0, 1 and 2 in any lines.
func (e *checkTape) guess(id, most int) (fork, error) {
	f := fork{ids: []int{id}, on: []int{-1}}
	for i := range e.r.IntN(most + 1) {
		f.ids, f.on = append(f.ids, e.r.IntN(3)), append(f.on, max(i-e.r.IntN(3), 0))
	}
	return f, nil
}

func (e *checkTape) check(f fork) (int, error) {
	n := min(len(f.ids), len(e.table)*pageTokens-e.pos)
	e.start, e.on = e.pos, slices.Clone(f.on)
	for _, id := range f.ids[:n] {
		*e.at(e.pos) = id
		e.pos++
	}
	return n, nil
}

func (e *checkTape) after(i int) (x []float32, err error) {
	for j := range e.start {
		x = append(x, float32(*e.at(j)))
	}
	path := rowsTo(i + 1)
	if e.on != nil {
		path = []int{i}
		for i = e.on[i]; i >= 0; i = e.on[i] {
			path = append([]int{i}, path...)
		}
	}
	for _, row := range path {
		x = append(x, float32(*e.at(e.start + row)))
	}
	return x, nil
}

func (e *checkTape) keep(rows []int) error {
	for i, row := range rows {
		*e.at(e.start + i) = *e.at(e.start + row)
	}
	e.pos = e.start + len(rows)
	return nil
}

// rowsTo gives the first n rows.
func rowsTo(n int) (rows []int) {
	for i := range n {
		rows = append(rows, i)
	}
	return rows
}

// TestTalkDrafts holds conversations that repeat themselves, in a pool that is short, and compares every answer.
func TestTalkDrafts(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	var engines []engine
	for _, e := range newTapes(2, 3*pageTokens) {
		engines = append(engines, &checkTape{tape: e.(*tape), r: r})
	}
	a, err := newTalks(engines, 2*pageTokens, 3*pageTokens)
	if err != nil {
		t.Fatal(err)
	}
	said := [][]int{upTo(20), upTo(30)}
	steps, right := 0, 0
	for i := range 2000 {
		ids := said[r.IntN(2)]
		ids = slices.Clone(ids[:1+r.IntN(len(ids))])
		for range r.IntN(40) {
			ids = append(ids, r.IntN(3))
		}
		if len(ids) > 2*pageTokens-50 {
			ids = ids[:10]
		}
		k, err := a.take(t.Context(), ids)
		if err != nil {
			t.Fatal(err)
		}
		k.drafts = 5
		logits, _, err := k.read(t.Context(), ids, r.IntN(len(ids)+1), len(ids))
		if err != nil {
			t.Fatal(err)
		}
		for range r.IntN(50) {
			if !slices.Equal(logits, logitsOf(ids)) {
				t.Fatalf("request %d: got the logits of other tokens", i)
			}
			id := ids[max(0, len(ids)-7)] // mostly a repetition
			if r.IntN(6) == 0 {
				id = r.IntN(3)
			}
			if steps++; len(k.path) > 0 && k.ahead.next(k.row(), id) > 0 {
				right++
			}
			if logits, err = k.step(t.Context(), id); err != nil {
				t.Fatal(err)
			}
			ids = append(ids, id)
		}
		said[r.IntN(2)] = ids
		a.give(k)
	}
	if right < steps/4 || right > steps*9/10 {
		t.Errorf("%d of %d tokens were guessed", right, steps)
	}
}

func TestCopier(t *testing.T) {
	for _, x := range []struct {
		ids, want []int
	}{
		{[]int{1, 2, 3}, nil},
		{[]int{1, 2, 3, 4}, nil},
		{[]int{1, 2, 3, 4, 5, 1, 2, 3}, []int{4, 5}},
		{[]int{1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3}, []int{5, 1}}, // the last time counts
		{[]int{7, 7, 7, 7}, []int{7, 7}},
		{[]int{1, 2, 1, 2, 1}, []int{2, 1}},
		{[]int{9, 1, 2, 3, 4, 5, 1, 2, 3, 4}, []int{5, 1, 2}}, // more is the same, so more is guessed
		{slices.Repeat([]int{1, 2, 3}, 5), []int{1, 2, 3, 1, 2, 3, 1, 2, 3}},
	} {
		var c copier
		if got := c.next(x.ids, 9); !slices.Equal(got, x.want) {
			t.Errorf("after %v: %v, want %v", x.ids, got, x.want)
		}
	}
	var c copier // one that a conversation is cut short under
	c.next([]int{1, 2, 3, 4, 5, 6, 7, 8}, 2)
	if got := c.next([]int{1, 2, 3, 9, 1, 2, 3}, 2); got != nil && !slices.Equal(got, []int{9, 1}) {
		t.Errorf("after a cut: %v", got)
	}
}

// TestCheck checks with models of several layers on one card or more.
func TestCheck(t *testing.T) {
	index := card(t)
	eachKind(t, [][]int{{5}, {2, 3}, {1, 3, 1}}, func(t *testing.T, seed int, layers []int) {
		dir := makeModel(t, uint64(seed))
		cards := slices.Repeat([]int{index}, len(layers))
		one := mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false, 0, false)
		a := mustDrafts(t, mustLoad(t, dir), cards, layers, 640, 9, 2)
		testCheck(t, one, []stepChecker{a.seqs[0], a.seqs[1]}, 9, false, func(s, n int) []int { return testIDs(one.parts[0].c, n, uint64(seed+10*s)) })
	})
}

type stepChecker interface {
	stepper
	checker
}

// testCheck compares checks of up to rows guesses, right and wrong ones, with single steps, by the bits of every logit. Two sequences
// take turns, so that what one keeps outlives the other's checks. With forks the guesses are in more lines than one.
func testCheck(t *testing.T, one stepper, seqs []stepChecker, rows int, forks bool, idsOf func(s, n int) []int) {
	t.Helper()
	const total = 400
	r := rand.New(rand.NewPCG(uint64(rows), 9))
	var ids [2][]int
	var want [2][][]float32
	for s := range ids {
		ids[s] = idsOf(s, total+rows+1)
		if err := one.reset(); err != nil {
			t.Fatal(err)
		}
		for _, id := range ids[s] {
			want[s] = append(want[s], slices.Clone(must(one.step(id, true))(t)))
		}
	}
	same := func(what string, s, at int, got []float32) {
		t.Helper()
		if !slices.Equal(got, want[s][at]) {
			t.Fatalf("sequence %d, %s: other logits after token %d", s, what, at)
		}
	}
	var at, open [2]int // tokens settled, and rows of a check that isn't yet
	var kept [2][]int   // and which of them are right
	for at[0] < total || at[1] < total {
		s := r.IntN(2)
		q := seqs[s]
		if open[s] > 0 {
			if err := q.keep(kept[s]); err != nil {
				t.Fatal(err)
			}
			at[s], open[s] = at[s]+len(kept[s]), 0
		}
		if at[s] >= total {
			continue
		}
		if r.IntN(2) == 0 { // what it says isn't used, but asking must change nothing
			must(q.guess(ids[s][at[s]], rows))(t)
		}
		switch r.IntN(4) {
		case 0:
			same("a step", s, at[s], must(q.step(ids[s][at[s]], true))(t))
			at[s]++
		case 1:
			n := 2 + r.IntN(rows)
			got := must(fed(q.feed(t.Context(), ids[s][at[s]:at[s]+n], true)))(t)
			at[s] += n
			same("a batch", s, at[s]-1, got)
		default:
			guess := slices.Clone(ids[s][at[s]:][:1+r.IntN(rows)])
			right := rowsTo(1 + r.IntN(len(guess)))
			for i := len(right); i < len(guess); i++ {
				guess[i] = (guess[i] + 1 + r.IntN(60)) % 64
			}
			f := fork{ids: guess}
			if forks && r.IntN(4) > 0 {
				right, f.on = []int{0}, []int{-1}
				for i := 1; i < len(guess); i++ {
					on, id := right[len(right)-1], ids[s][at[s]+len(right)]
					if r.IntN(2) == 0 {
						right = append(right, i)
					} else {
						on, id = r.IntN(i), (id+1+r.IntN(60))%64
					}
					guess[i], f.on = id, append(f.on, on)
				}
			}
			n, err := q.check(f)
			if err != nil || n != len(guess) {
				t.Fatalf("checked %d of %d, error %v", n, len(guess), err)
			}
			for i, row := range right {
				logits := must(q.after(row))(t)
				same("a check", s, at[s]+i, logits)
				if q, ok := q.(ranker); ok {
					if best, n := q.best(row), min(mostRanked, len(logits)); len(best) < n || !slices.Equal(best[:n], bestOf(logits, n)) {
						t.Fatalf("other likeliest tokens after row %d of a check", row)
					}
				}
			}
			open[s], kept[s] = n, right
		}
	}
}

// mustDrafts is a model with sequences that check up to so many tokens, each with pages of its own.
func mustDrafts(t *testing.T, m *model, cards, layers []int, size, rows, count int) *gpus {
	t.Helper()
	a, err := newGPUs(m, cards, layers, size, count*size, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { a.close() })
	if err := a.batches(100, false); err != nil {
		t.Fatal(err)
	}
	a.drafts(rows)
	for i := range count {
		q, err := a.open()
		if err != nil {
			t.Fatal(err)
		}
		pages := make([]int32, pagesOf(size))
		for j := range pages {
			pages[j] = int32(i + count*j)
		}
		q.place(0, pages)
	}
	return a
}
