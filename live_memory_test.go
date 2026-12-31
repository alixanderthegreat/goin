package main

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"
)

// slowReader is an actor whose long reads can be held up.
type slowReader struct {
	*actor
	gate chan error // what a read of more than a unit waits for, or nil
}

func (e *slowReader) feed(ctx context.Context, ids []int, want bool) ([]float32, int, error) {
	if e.gate != nil && len(ids) > 500 {
		select {
		case err := <-e.gate:
			if err != nil {
				return nil, 0, err
			}
		case <-ctx.Done():
			return nil, 0, ctx.Err()
		}
	}
	return e.actor.feed(ctx, ids, want)
}

func (e *slowReader) restore(k *mark) error {
	e.read = e.read[:k.pos]
	return e.tape.restore(k)
}

// TestLiveMemory has a conversation with pictures outgrow its memory.
func TestLiveMemory(t *testing.T) {
	const size = 32768
	k, m := liveWriter(t)
	var readers []*slowReader
	var engines []engine
	for i, e := range newTapes(2, 2*size) {
		r := &slowReader{actor: &actor{tape: e.(*tape), heard: i * 100000}}
		readers, engines = append(readers, r), append(engines, r)
	}
	all, err := newTalks(engines, size, 2*size)
	if err != nil {
		t.Fatal(err)
	}
	l := &live{t: k, m: m, out: &diary{}, who: "Be brief."}
	first, err := all.take(t.Context(), nil)
	if err != nil {
		t.Fatal(err)
	}
	first.drafts = 3
	if err := l.hold(first); err != nil {
		t.Fatal(err)
	}
	if err := l.start(t.Context()); err != nil {
		t.Fatal(err)
	}
	mine := func() *slowReader { return l.k.e.(*slowReader) }
	other := func() *slowReader {
		if mine() == readers[0] {
			return readers[1]
		}
		return readers[0]
	}
	shown := 0
	unit := func() {
		t.Helper()
		mine().lines = []int{m.listen}
		shown++
		sight := &picture{id: firstPicture + (500000+shown)*pictureTokens, rows: 1, cols: 60, sound: []float32{0}, vectors: make([]float32, 60)}
		if err := l.next(t.Context(), make([]float32, liveSecond), &liveFrame{small: sight}, nil, false); err != nil {
			t.Fatal(err)
		}
		if len(l.ids) > size-size/8+200 {
			t.Fatalf("it has grown to %d tokens", len(l.ids))
		}
	}
	// until runs units until f.
	until := func(what string, f func() bool) {
		t.Helper()
		for range 400 {
			if f() {
				return
			}
			unit()
		}
		t.Fatalf("%s never came", what)
	}
	check := func() {
		t.Helper()
		l.read(t.Context()) // the unit's end, which else waits for the next
		if !slices.Equal(mine().read, l.ids) || !slices.Equal(l.k.ids, l.ids) {
			t.Fatalf("the engine has read %d tokens, and the conversation has %d", len(mine().read), len(l.ids))
		}
		for i, at := range l.units {
			if _, sight := l.lens(i); l.ids[at] != m.unit || l.ids[at+1] != m.video && l.ids[at+1] != m.sound || sight != 0 && l.ids[at+sight] != m.videoEnd {
				t.Fatalf("unit %d of %d isn't one", i, len(l.units))
			}
		}
		if got := l.among(l.ids); len(got) != len(l.seen) {
			t.Fatalf("%d pictures and sounds are kept for %d", len(l.seen), len(got))
		}
	}
	unit()
	other().gate = make(chan error)
	until("a copy", func() bool { return l.copy != nil })
	gate, was, units := other().gate, l.k, len(l.units)
	for range 5 { // the conversation doesn't wait for it
		unit()
	}
	if l.k != was || len(l.units) != units+5 {
		t.Fatal("it didn't go on while the copy was read")
	}
	close(gate) // it reads in parts
	until("the change", func() bool { time.Sleep(time.Millisecond); return l.k != was })
	other().gate, mine().gate = nil, nil
	check()
	if was.busy || was.drafts != 3 || !l.k.busy {
		t.Error("the first talk wasn't given back as it was")
	}
	blind := 0
	for i := range l.units {
		if _, sight := l.lens(i); sight == 0 {
			blind++
		}
	}
	if len(l.units) != shown || blind == 0 || blind > shown-liveSights {
		t.Errorf("after %d units it has %d, %d of them without a picture", shown, len(l.units), blind)
	}

	// It goes on like that, and reads less each time than all it has.
	for range 3 {
		was = l.k
		until("the next change", func() bool { time.Sleep(time.Millisecond); return l.k != was })
		check()
	}

	// A copy that fails leaves the conversation as it is.
	other().gate = make(chan error, 1)
	other().gate <- errors.New("a card fell off")
	was, first = l.k, nil
	until("the failure", func() bool { time.Sleep(time.Millisecond); return l.patience > 0 })
	if l.k != was || l.copy != nil {
		t.Error("it follows a copy that failed")
	}
	other().gate = nil
	check()

	// If no talk is free, it stops and reads by itself.
	busy := all.spare(nil)
	if busy == nil || all.spare(nil) != nil {
		t.Fatal("one talk of two must be free")
	}
	was, before := l.k, 0
	until("the pause", func() bool { shorter := len(l.ids) < before; before = len(l.ids); return shorter })
	if l.k != was {
		t.Error("it took a talk that was busy")
	}
	check()
	all.give(busy)

	// A copy that never ends is given up, and its talk with it.
	other().gate = make(chan error)
	until("another copy", func() bool { return l.copy != nil })
	before = 0
	until("the last pause", func() bool { shorter := len(l.ids) < before; before = len(l.ids); return shorter })
	check()
	until("one more copy", func() bool { return l.copy != nil })
	l.forgo()
	l.leave()
	if len(all.turns) != 0 || slices.ContainsFunc(all.all, func(t *talk) bool { return t.busy }) {
		t.Error("a talk is still taken")
	}
}
