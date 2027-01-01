package main

import (
	"context"
	"encoding/binary"
	"errors"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"
)

// leaver is a tape that can be parked. With a window it goes back without a mark only as far as the page low, and its marks have a state.
type leaver struct {
	*tape
	window int
	low    int
	moves  int // the tokens that went either way
}

func (e *leaver) shape() shape {
	s := shape{bytes: 8 * pageTokens, long: 1, known: 1}
	if e.window > 0 {
		s.short = 1
	}
	return s
}

func (e *leaver) first(n int) int { return max(0, n-e.window+1) }

func (e *leaver) back(n int) bool { return e.window == 0 || e.low <= e.first(n) }

func (e *leaver) near(from, n int) bool { return e.window == 0 || from*pageTokens <= e.first(n) }

func (e *leaver) feed(ctx context.Context, ids []int, want bool) ([]float32, int, error) {
	x, n, err := e.tape.feed(ctx, ids, want)
	e.low = max(e.low, e.pos-4*pageTokens)
	return x, n, err
}

func (e *leaver) save() (*mark, error) {
	k, err := e.tape.save()
	if err == nil && e.window > 0 {
		k.state = [][][]float32{{{float32(k.pos), 2, 3}, {4}}, {make([]float32, 200)}}
		k.state[1][0][199] = 5
	}
	k.recent = nil
	return k, err
}

func (e *leaver) restore(k *mark) error {
	if !e.back(k.pos) {
		if k.state == nil || k.state[0][0][0] != float32(k.pos) || k.state[1][0][199] != 5 {
			return errors.New("the mark has lost its state")
		}
		e.low = e.first(k.pos)
	}
	e.pos = k.pos
	return nil
}

func (e *leaver) reset() error { e.pos, e.low = 0, 0; return nil }

func (e *leaver) knows() [2]int { return [2]int{0, e.pos} }

func (e *leaver) spread(end int, marks []*mark) (int, []*mark) {
	if from := e.first(end) / pageTokens; e.window > 0 && e.back(end) && e.low <= from*pageTokens {
		return from, marks
	}
	return pagesOf(end), slices.DeleteFunc(slices.Clone(marks), func(k *mark) bool { return e.window > 0 && k.state == nil })
}

func (e *leaver) move(out bool, parcels []parcel, at func(int32) []byte) error {
	if e.fail {
		return errors.New("failed")
	}
	for _, p := range parcels {
		if p.kind != longParcel {
			continue
		}
		e.moves += pageTokens
		x, host := e.mem[int(e.table[p.page])*pageTokens:][:pageTokens], at(p.chunks[0])
		for i := range x {
			if out {
				binary.LittleEndian.PutUint64(host[8*i:], uint64(x[i]))
			} else {
				x[i] = int(binary.LittleEndian.Uint64(host[8*i:]))
			}
		}
	}
	return nil
}

func (e *leaver) arrive(n, from int, _ [2]int, _ []*mark) { e.pos, e.low = n, from*pageTokens }

// shelvedTalks has room for n conversations and pool tokens, and a shelf of so many chunks.
func shelvedTalks(t *testing.T, n, size, pool, window, chunks int) *talks {
	t.Helper()
	engines := newTapes(n, pool)
	for i, e := range engines {
		engines[i] = &leaver{tape: e.(*tape), window: window}
	}
	a, err := newTalks(engines, size, pool)
	if err != nil {
		t.Fatal(err)
	}
	a.shelf = newShelf(engines[0].(parker), make([]byte, chunks*8*pageTokens))
	return a
}

// shelved checks that the shelf's chunks are all free or used as often as it says.
func shelved(t *testing.T, s *shelf) {
	t.Helper()
	uses := make([]int32, len(s.uses))
	for _, p := range s.items {
		if p.taken != 0 {
			t.Error("a conversation is still taken")
		}
		for _, part := range append(slices.Concat(p.long, p.short), p.known) {
			for _, c := range part {
				uses[c]++
			}
		}
		for _, k := range p.marks {
			for _, c := range k.chunks {
				uses[c]++
			}
		}
	}
	if !slices.Equal(uses, s.uses) {
		t.Error("the uses of chunks are miscounted")
	}
	for _, c := range s.free {
		if uses[c]--; uses[c] != -1 {
			t.Error("a chunk is free twice, or in use")
		}
	}
	if free := len(slices.DeleteFunc(uses, func(n int32) bool { return n != -1 })); free != len(s.free) {
		t.Errorf("%d free chunks of %d", free, len(s.free))
	}
}

func TestShelf(t *testing.T) {
	for _, window := range []int{0, 100} {
		const page = pageTokens
		a := shelvedTalks(t, 1, 40*page, 40*page, window, 400)
		one, two := idsFrom(1e4, 30*page), idsFrom(5e4, 25*page)
		e := a.all[0].e.(*leaver)
		ask(t, a, one)
		ask(t, a, two)
		if len(a.shelf.items) != 1 || e.moves != 30*page {
			t.Fatalf("window %d: %d conversations on the shelf, and %d tokens moved", window, len(a.shelf.items), e.moves)
		}
		e.fed, e.moves = 0, 0
		more := append(slices.Clone(one), idsFrom(9e4, 2*page)...)
		k, reused := ask(t, a, more)
		if reused != len(one) || k.returned != len(one) || e.fed != 2*page {
			t.Errorf("window %d: reused %d, of which %d came back, and %d were read", window, reused, k.returned, e.fed)
		}
		// The longer one needs only its new pages, and takes the place of the shorter.
		e.moves = 0
		ask(t, a, two)
		if out := e.moves - 25*page; out != 2*page || len(a.shelf.items) != 2 {
			t.Errorf("window %d: %d tokens went out, and there are %d conversations", window, out, len(a.shelf.items))
		}
		// One that parts from it early has the same beginning. With a window it can only go on from a mark, and those are too early or too late.
		_, reused = ask(t, a, append(slices.Clone(one[:10*page+5]), idsFrom(12e4, 20*page)...))
		if reused != 0 {
			t.Errorf("window %d: a part of it reused %d, which isn't worth a copy", window, reused)
		}
		ask(t, a, two)
		_, reused = ask(t, a, append(slices.Clone(one[:20*page+5]), idsFrom(13e4, 99)...))
		if want := map[int]int{0: 20*page + 5, 100: 0}[window]; reused != want {
			t.Errorf("window %d: a part of it reused %d, not %d", window, reused, want)
		}
		// The same again needs nothing, if it ended there.
		ask(t, a, two)
		if _, reused = ask(t, a, more); reused != len(more) {
			t.Errorf("window %d: the same again reused %d", window, reused)
		}
		shelved(t, a.shelf)
		whole(t, a)
	}
}

// TestShelfMark has two conversations that share a long beginning with a mark at its end.
func TestShelfMark(t *testing.T) {
	const page = pageTokens
	a := shelvedTalks(t, 1, 60*page, 60*page, 100, 400)
	begin := idsFrom(1e4, 20*page+7)
	for i := range 4 {
		ids := append(slices.Clone(begin), idsFrom(5e4*(i+1), 20*page)...)
		k := must(a.take(t.Context(), ids))(t)
		logits, reused, err := k.read(t.Context(), ids, len(begin), len(ids))
		if err != nil || !slices.Equal(logits, logitsOf(ids)) {
			t.Fatalf("other logits, or error %v", err)
		}
		if want := btoi(i > 0) * len(begin); reused != want {
			t.Errorf("conversation %d reused %d", i, reused)
		}
		a.give(k)
	}
	shelved(t, a.shelf)
}

// TestShelfFull has conversations that don't fit together, and one that never does.
func TestShelfFull(t *testing.T) {
	const page = pageTokens
	a := shelvedTalks(t, 1, 100*page, 100*page, 0, 50)
	for i := range 4 {
		ask(t, a, idsFrom(1e4*(i+1), 20*page))
	}
	if n := len(a.shelf.items); n != 2 {
		t.Errorf("%d conversations on the shelf", n)
	}
	if _, reused := ask(t, a, idsFrom(1e4, 20*page)); reused != 0 {
		t.Error("the oldest is still there")
	}
	ask(t, a, idsFrom(9e4, 60*page))
	was := len(a.shelf.items)
	ask(t, a, idsFrom(1e4, 20*page))
	if n := len(a.shelf.items); n != was {
		t.Errorf("one that can't fit left %d conversations of %d", n, was)
	}
	shelved(t, a.shelf)
	// A card that fails costs the conversation, and no more.
	e := a.all[0].e.(*leaver)
	e.fail = true
	if _, _, err := a.all[0].read(t.Context(), idsFrom(7e4, 100)); err == nil {
		t.Error("a failed move went unnoticed")
	}
	e.fail = false
	ask(t, a, idsFrom(7e4, 100))
	shelved(t, a.shelf)
}

// TestShelfRandom runs many requests at once over a pool and a shelf that are too small for them, and checks every answer.
func TestShelfRandom(t *testing.T) {
	for _, window := range []int{0, 100} {
		const page = pageTokens
		a := shelvedTalks(t, 3, 40*page, 60*page, window, 300)
		var all sync.WaitGroup
		ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
		defer cancel()
		var mu sync.Mutex
		returned := 0
		for who := range 6 {
			all.Go(func() {
				r := rand.New(rand.NewPCG(uint64(who), 1))
				ids := idsFrom(1e5*(who/2+1), 20*page)
				for range 150 {
					if len(ids) > 36*page || r.IntN(10) == 0 {
						ids = slices.Clone(ids[:min(len(ids), 17*page+r.IntN(3*page))])
					}
					k, err := a.take(ctx, ids)
					if err != nil {
						t.Error(err)
						return
					}
					logits, _, err := k.read(ctx, ids, 64, len(ids))
					if err != nil || !slices.Equal(logits, logitsOf(ids)) {
						t.Errorf("window %d: other logits, or error %v", window, err)
					}
					mu.Lock()
					returned += k.returned
					mu.Unlock()
					a.give(k)
					ids = append(ids, idsFrom(1e6*(who+1)+1000*r.IntN(900), r.IntN(100))...)
					time.Sleep(time.Duration(r.IntN(300)) * time.Microsecond)
				}
			})
		}
		all.Wait()
		if returned == 0 {
			t.Error("nothing ever came back")
		}
		shelved(t, a.shelf)
		whole(t, a)
	}
}

// TestShelfMuse has more conversations than the cards hold, with rings that are short, and expects every logit to be the one of a
// sequence that reads all of it, to the bit.
func TestShelfMuse(t *testing.T) {
	index := card(t)
	const size, rows = 4096, 70
	for _, layers := range [][]int{{2}, {1, 1}} {
		m := mustLoadMuse(t, filepath.Join("testdata", "muse-int4"))
		m.layers[0].window = 100
		cards := mustMuseCards(t, m, slices.Repeat([]int{index}, len(layers)), layers, size, 2*size, rows, false)
		engines := []engine{must(cards.open())(t), must(cards.open())(t)}
		a := must(newTalks(engines, size, size+size/2))(t)
		a.shelf = newShelf(engines[0].(parker), make([]byte, 24<<20))
		fresh := mustMuseSeq(t, m, slices.Repeat([]int{index}, len(layers)), layers, size, rows, false)
		r := rand.New(rand.NewPCG(5, 6))
		texts := make([][]int, 5)
		more := func(ids []int, n int) []int {
			for range n {
				ids = append(ids, r.IntN(m.c.Vocab))
			}
			return ids
		}
		begin := more(nil, 1300)
		for i := range texts {
			texts[i] = more(slices.Clone(begin), 200*i)
		}
		returned, unwanted := 0, 0
		for range 60 {
			i := r.IntN(len(texts))
			ids := texts[i]
			if r.IntN(4) == 0 {
				ids = slices.Clone(ids[:max(1100, len(ids)-r.IntN(1500))]) // at times further back than the rings go
			}
			if ids = more(ids, 1+r.IntN(200)); len(ids) > size-300 {
				ids = ids[:1300]
			}
			k := must(a.take(t.Context(), ids))(t)
			logits, reused, err := k.read(t.Context(), ids, 1100, len(ids))
			if err != nil {
				t.Fatal(err)
			}
			must(0, fresh.reset())(t)
			want := must(fed(fresh.feed(t.Context(), ids, true)))(t)
			if !slices.Equal(logits, want) {
				t.Fatalf("layers %v: other logits after %d tokens, %d reused and %d of them from the shelf", layers, len(ids), reused, k.returned)
			}
			returned += btoi(k.returned > 0)
			unwanted += btoi(reused == 0)
			for range r.IntN(150) { // a reply
				id := r.IntN(m.c.Vocab)
				must(k.step(t.Context(), id))(t)
				ids = append(ids, id)
			}
			texts[i] = slices.Clone(ids)
			a.give(k)
		}
		t.Logf("layers %v: %d of 60 came back, %d were read from the start", layers, returned, unwanted)
		if returned < 5 {
			t.Error("too few came back to tell")
		}
		shelved(t, a.shelf)
		whole(t, a)
	}
}

func TestAvailableIn(t *testing.T) {
	if n := availableIn([]byte("MemTotal:       64000000 kB\nMemAvailable:       2048 kB\n")); n != 2<<20 {
		t.Error(n)
	}
	if n := availableIn([]byte("nothing")); n != 0 {
		t.Error(n)
	}
}

// TestArriveWithoutRing has a card whose layers all look at everything. What comes back to the others mustn't keep it from going back.
func TestArriveWithoutRing(t *testing.T) {
	ringed, plain := &museCard{ring: museRing{window: 100, tokens: 192}}, &museCard{}
	q := &museSeq{museCards: &museCards{parts: []*museCard{ringed, plain}}, at: make([]int, 2), own: make([]museOwn, 2)}
	q.arrive(1100, 20, [2]int{}, nil) // the windows begin at token 1280, so it can only go on from a mark
	if q.back(1100) {
		t.Error("it can go back to what the ring doesn't have")
	}
	q.own[0].low = ringed.ring.first(1100) // as unspare does
	if !q.back(1100) || !q.back(1150) {
		t.Error("the card without a ring holds it back")
	}
}
