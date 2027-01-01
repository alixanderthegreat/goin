package main

import (
	"context"
	"errors"
	"math"
	"slices"
	"sync"
	"time"
)

// talks are the conversations a server holds. Each request has one to itself until it ends. The pages that their
// tokens are in come from one pool, so one can be long while the others are short.
//
// A conversation that no request has gives up its end when another needs the pages. When all have one, whoever finds no
// page waits for another request to end. If they all wait, one that has more than its share of the pool gives way.
type talks struct {
	turns chan struct{} // one for every conversation in use
	total int           // pages
	size  int           // the most tokens in one
	shelf *shelf        // for those that lose their pages, or nil

	mu      sync.Mutex
	all     []*talk
	free    []int32
	changed chan struct{} // closed when pages or conversations may have become free
}

// errFull is that a conversation can't go on, as others need the room.
var errFull = errors.New("no room for a longer conversation")

// newTalks makes a conversation of each engine, which pool tokens are for.
func newTalks(engines []engine, size, pool int) (*talks, error) {
	if len(engines) == 0 || pool < size {
		return nil, errors.New("the pool has no room for a whole conversation")
	}
	a := &talks{turns: make(chan struct{}, len(engines)), total: pagesOf(pool), size: size, changed: make(chan struct{})}
	for i := a.total - 1; i >= 0; i-- {
		a.free = append(a.free, int32(i))
	}
	for _, e := range engines {
		t, err := newTalk(e)
		if err != nil {
			return nil, err
		}
		t.in = a
		a.all = append(a.all, t)
	}
	return a, nil
}

// take waits for a conversation, and gives the one that suits a request best.
func (a *talks) take(ctx context.Context, ids []int) (*talk, error) {
	select {
	case a.turns <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return a.pick(ids), nil
}

// spare is take, but gives nil if no conversation is free.
func (a *talks) spare(ids []int) *talk {
	select {
	case a.turns <- struct{}{}:
		return a.pick(ids)
	default:
		return nil
	}
}

func (a *talks) pick(ids []int) *talk {
	a.mu.Lock()
	defer a.mu.Unlock()
	shelved, loss := 0, 1.0
	if a.shelf != nil {
		p, n := a.shelf.find(ids)
		a.shelf.done(p)
		shelved, loss = n, lossParked
	}
	for {
		if t := a.best(ids, shelved, loss); t != nil {
			t.busy = true
			return t
		}
		changed := a.changed // the free one is on its way to the shelf
		a.mu.Unlock()
		<-changed
		a.mu.Lock()
	}
}

// lossParked is what a token that goes on the shelf costs, next to one that has to be read again.
const lossParked = 0.05

// best gives the conversation that suits ids best, or nil if all are busy. shelved of them are on the shelf, and loss is what it costs to lose
// a token.
func (a *talks) best(ids []int, shelved int, loss float64) *talk {
	var best *talk
	least := math.Inf(1)
	for _, t := range a.all {
		if t.busy {
			continue
		}
		// What it costs is the tokens to read, and those that are lost, which matter less the longer nobody wants them.
		kept := t.reusable(ids)
		lost := loss * float64(len(t.ids)-kept) * math.Exp2(-time.Since(t.used).Minutes()/10)
		if cost := float64(len(ids)-max(kept, shelved)) + lost; cost < least {
			best, least = t, cost
		}
	}
	return best
}

// give ends a request's use of a conversation, which stays for the next.
func (a *talks) give(t *talk) {
	a.mu.Lock()
	t.busy, t.used = false, time.Now()
	a.tell()
	a.mu.Unlock()
	<-a.turns
}

// tell wakes those who wait. The caller has the lock.
func (a *talks) tell() {
	close(a.changed)
	a.changed = make(chan struct{})
}

// claim gives t the pages for n tokens, no more and no less. If start is set, t is about to read a request: rather than
// give way, it lets go of all it has and waits on.
func (a *talks) claim(ctx context.Context, t *talk, n int, start bool) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	defer func() { t.waits = false }()
	for {
		have, want := len(t.pages), pagesOf(n)
		if want <= have {
			a.drop(t, want)
			return nil
		}
		if short := want - have - len(a.free); short > 0 && a.squeeze(short) {
			continue
		} else if short <= 0 {
			at := len(a.free) - (want - have)
			t.pages = append(t.pages, a.free[at:]...)
			a.free = a.free[:at]
			t.e.place(have, t.pages[have:])
			return nil
		}
		if !t.waits {
			t.waits = true
			a.tell()
		}
		if have > 0 && want*len(a.all) > a.total && a.stuck() {
			if !start {
				return errFull
			}
			t.cut(0)
			a.drop(t, 0)
			continue
		}
		changed := a.changed
		a.mu.Unlock()
		select {
		case <-changed:
		case <-ctx.Done():
		}
		a.mu.Lock()
		if err := ctx.Err(); err != nil {
			return err
		}
	}
}

// drop frees t's pages from the page n on.
func (a *talks) drop(t *talk, n int) {
	if n < len(t.pages) {
		a.free = append(a.free, t.pages[n:]...)
		t.pages = t.pages[:n]
		t.e.place(n, nil)
		a.tell()
	}
}

// squeeze frees pages of the conversation that has been left alone the longest, at least n if it has them. While that goes on the
// shelf others have the lock.
func (a *talks) squeeze(n int) bool {
	var t *talk
	for _, x := range a.all {
		if !x.busy && len(x.pages) > 0 && (t == nil || x.used.Before(t.used)) {
			t = x
		}
	}
	if t == nil {
		return false
	}
	if a.shelf != nil {
		t.busy = true
		a.mu.Unlock()
		t.park() // if it fails, the talk is lost, and its next request reads all of it
		a.mu.Lock()
		t.busy = false
		a.tell()
	}
	t.cut(max(0, len(t.pages)-n) * pageTokens)
	a.drop(t, pagesOf(len(t.ids)))
	return true
}

// stuck tells whether every request waits for pages.
func (a *talks) stuck() bool {
	return !slices.ContainsFunc(a.all, func(t *talk) bool { return t.busy && !t.waits })
}
