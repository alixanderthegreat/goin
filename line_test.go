package main

import (
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
)

func TestLine(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var l line
		var order []int
		l.lock(9)
		if l.yield(9) {
			t.Error("yielded to nobody")
		}
		for i, work := range []int{0, 5, 0, 7} {
			go func() {
				l.lock(work)
				order = append(order, i)
				if yielded := l.yield(work); yielded != (i == 1 || i == 3) { // to 2, and to 1, which is behind it by then
					t.Errorf("%d yielded: %v", i, yielded)
				}
				order = append(order, i)
				l.unlock()
			}()
			synctest.Wait()
		}
		if l.yield(0) {
			t.Error("yielded to those with as much to do or more")
		}
		if !l.yield(9) {
			t.Error("didn't yield")
		}
		if want := []int{0, 0, 1, 2, 2, 3}; !slices.Equal(order, want) {
			t.Errorf("order %v, not %v", order, want)
		}
		l.unlock()
		synctest.Wait()
		if len(order) != 8 || l.held || len(l.queue) > 0 {
			t.Errorf("left with order %v, held %v, %d waiting", order, l.held, len(l.queue))
		}
	})
}

// TestBeside reads and replies in one sequence while another's prompt is read, and compares both, by their bits, with what each
// gives alone. On one card something of the first happens between every two layers of the prompt's batches.
func TestBeside(t *testing.T) {
	index := card(t)
	eachKind(t, [][]int{{5}, {2, 3}, {1, 3, 1}}, func(t *testing.T, seed int, layers []int) {
		dir := makeModel(t, uint64(seed))
		a := mustDrafts(t, mustLoad(t, dir), slices.Repeat([]int{index}, len(layers)), layers, 640, 10, 2)
		long, reply := a.seqs[0], a.seqs[1]
		c := a.parts[0].c
		prompt, ids := testIDs(c, 630, uint64(seed+20)), testIDs(c, 640, uint64(seed+30))
		read := func() [][]float32 {
			var all [][]float32
			for at := 0; at < len(prompt); at += 210 {
				all = append(all, slices.Clone(must(fed(long.feed(t.Context(), prompt[at:at+210], true)))(t)))
				guess, err := long.guess(prompt[at], 3)
				if err != nil {
					t.Fatal(err)
				}
				for _, id := range guess.ids {
					all = append(all, []float32{float32(id)})
				}
			}
			return all
		}
		// next does one thing of the reply's, the same ones in the same order after every start.
		var r *rand.Rand
		var said [][]float32
		at := 0
		start := func() {
			if err := reply.reset(); err != nil {
				t.Fatal(err)
			}
			r, said, at = rand.New(rand.NewPCG(uint64(seed), 4)), nil, 0
		}
		next := func() error {
			if at+10 > len(ids) {
				return nil
			}
			switch r.IntN(4) {
			case 0:
				logits, err := reply.step(ids[at], true)
				said = append(said, slices.Clone(logits))
				at++
				return err
			case 1:
				guess, err := reply.guess(ids[at], 3)
				for _, id := range guess.ids {
					said = append(said, []float32{float32(id)})
				}
				return err
			case 2:
				n := min(2+r.IntN(60), len(ids)-at)
				logits, _, err := reply.feed(t.Context(), ids[at:at+n], true)
				said = append(said, slices.Clone(logits))
				at += n
				return err
			}
			n, err := reply.check(fork{ids: ids[at : at+1+r.IntN(10)]})
			if err != nil {
				return err
			}
			right := 1 + r.IntN(n)
			for i := range right {
				logits, err := reply.after(i)
				if err != nil {
					return err
				}
				said = append(said, slices.Clone(logits))
			}
			at += right
			return reply.keep(rowsTo(right))
		}
		same := func(what string, got, want [][]float32) {
			t.Helper()
			if len(want) == 0 || !slices.EqualFunc(got, want, slices.Equal[[]float32]) {
				t.Errorf("layers %v: %s is another beside the other", layers, what)
			}
		}

		wantRead := read()
		wantEnd := slices.Clone(long.logits)
		start()
		for at+10 <= len(ids) {
			if err := next(); err != nil {
				t.Fatal(err)
			}
		}
		wantSaid := said

		if err := long.reset(); err != nil {
			t.Fatal(err)
		}
		start()
		if len(layers) == 1 {
			g, gaps := a.parts[0], 0
			if err := long.lay(prompt); err != nil {
				t.Fatal(err)
			}
			for from := 0; from < len(prompt); from += 90 {
				err := long.on(0, func(g *gpu) error {
					return long.own[0].batch.run(prompt[from:from+90], true, nil, nil, func() error {
						gaps++
						g.line.unlock()
						err := next()
						g.line.lock(0)
						if err != nil {
							return err
						}
						return g.use(long, 0)
					})
				})
				if err != nil {
					t.Fatal(err)
				}
			}
			if want := len(prompt) / 90 * (len(g.layers) - 1); gaps != want {
				t.Errorf("%d gaps, not %d", gaps, want)
			}
			same("the prompt's end", [][]float32{long.logits}, [][]float32{wantEnd})
			same("the reply", said, wantSaid[:len(said)])
			if err := long.reset(); err != nil {
				t.Fatal(err)
			}
			start()
		}
		var got [][]float32
		var both sync.WaitGroup
		both.Go(func() { got = read() })
		for at+10 <= len(ids) {
			if err := next(); err != nil {
				t.Error(err)
				break
			}
		}
		both.Wait()
		same("the prompt", got, wantRead)
		same("the reply", said, wantSaid)
	})
}
