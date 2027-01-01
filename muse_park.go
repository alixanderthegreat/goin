package main

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"syscall"

	"github.com/alixanderthegreat/goin/cuda"
)

// muse_park.go: how a sequence of Muse Glimmer leaves the cards for the shelf and comes back. Each chunk has the keys of a page of
// tokens in one layer, and then the values. A page's chunks are in the order of the layers, over all cards.

func (q *museSeq) shape() shape {
	s := shape{bytes: 2 * pageTokens * q.parts[0].tokenBytes()}
	for _, g := range q.parts {
		for _, l := range g.layers {
			if l.window > 0 {
				s.short++
			} else {
				s.long++
			}
		}
	}
	if q.draft != nil {
		s.known = 2 * len(q.draft.layers) * ((q.knownBytes() + s.bytes - 1) / s.bytes)
	}
	return s
}

// knownBytes is what the drafter keeps of a sequence in one layer as keys, and as much again as values.
func (q *museSeq) knownBytes() int {
	return q.draft.ring * q.draft.d.c.KVHeads * q.draft.d.c.HeadDim * 2
}

func (q *museSeq) knows() [2]int { return [2]int{q.learned.from, q.learned.to} }

func (q *museSeq) near(from, n int) bool {
	return !slices.ContainsFunc(q.parts, func(g *museCard) bool { return g.ring.window > 0 && from*pageTokens > g.ring.first(n) })
}

func (q *museSeq) spread(end int, marks []*mark) (from int, kept []*mark) {
	lowest := 0 // the first page that no ring has begun to use again
	for i, g := range q.parts {
		if g.ring.window > 0 {
			lowest = max(lowest, pagesOf(q.own[i].low), pagesOf(end)-g.ring.tokens/pageTokens)
		}
	}
	from = pagesOf(end)
	need := func(n int) bool { // the windows before n
		if !q.near(lowest, n) {
			return false
		}
		for _, g := range q.parts {
			if g.ring.window > 0 {
				from = min(from, g.ring.first(n)/pageTokens)
			}
		}
		return true
	}
	need(end)
	for _, k := range marks {
		if k.state != nil || need(k.pos) {
			kept = append(kept, k)
		}
	}
	return from, kept
}

// move has both cards copy at once. A reply that waits for a card has it between two layers.
func (q *museSeq) move(out bool, parcels []parcel, at func(int32) []byte) error {
	errs := make([]error, len(q.parts))
	var all sync.WaitGroup
	long, short := 0, 0 // the layers of each kind on the cards before
	for i, g := range q.parts {
		l, s := long, short
		for _, y := range g.layers {
			if y.window > 0 {
				short++
			} else {
				long++
			}
		}
		all.Go(func() { errs[i] = q.moveCard(i, l, s, out, parcels, at) })
	}
	all.Wait()
	return errors.Join(errs...)
}

func (q *museSeq) moveCard(i, long, short int, out bool, parcels []parcel, at func(int32) []byte) error {
	g, page := q.parts[i], pageTokens*q.parts[i].tokenBytes()
	carry := func(card cuda.Buf, host []byte) {
		if out {
			g.s.Fetch(host, card)
		} else {
			g.s.Put(card, host)
		}
	}
	turn := func(f func()) error { // at the card
		g.line.lock(1)
		defer g.line.unlock()
		return g.d.Do(func() error { f(); return g.s.Sync() })
	}
	for j := range g.layers {
		l := &g.layers[j]
		kind, nth, keys, values := longParcel, long, l.keys, l.values
		if l.window > 0 {
			kind, nth, keys, values = shortParcel, short, q.own[i].short+l.keys, q.own[i].short+l.values
			short++
		} else {
			long++
		}
		err := turn(func() {
			for _, p := range parcels {
				if p.kind != kind {
					continue
				}
				place := 0
				if kind == longParcel {
					place = int(q.table[p.page])
				} else {
					place = p.page % (g.ring.tokens / pageTokens)
				}
				host := at(p.chunks[nth])
				carry(keys+cuda.Buf(place*page), host[:page])
				carry(values+cuda.Buf(place*page), host[page:])
			}
		})
		if err != nil {
			return err
		}
	}
	if !g.last {
		return nil
	}
	return turn(func() {
		for _, p := range parcels {
			if p.kind != knownParcel {
				continue
			}
			rest := p.chunks
			for _, b := range append(slices.Clone(q.learned.keys), q.learned.values...) {
				for done, whole := 0, q.knownBytes(); done < whole; rest = rest[1:] {
					host := at(rest[0])
					host = host[:min(len(host), whole-done)]
					carry(b+cuda.Buf(done), host)
					done += len(host)
				}
			}
		}
	})
}

func (q *museSeq) arrive(n, from int, knows [2]int, marks []*mark) {
	for i, g := range q.parts {
		if q.at[i] = n; g.ring.window > 0 {
			q.own[i].low = from * pageTokens
		}
	}
	q.learned.from, q.learned.to = knows[0], knows[1]
	q.marks = nil
	for _, k := range marks {
		if k.state == nil {
			q.marks = append(q.marks, k)
		}
	}
}

// pinned gives so many bytes of the host's memory that stay in place, so that the cards copy to and from them at full speed. That
// takes them from everything else on the machine, so it refuses more than is free.
func (g *museCard) pinned(bytes int) (room []byte, free func() error, err error) {
	info, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return nil, nil, err
	}
	if left := availableIn(info); left < bytes+spareMemory {
		return nil, nil, fmt.Errorf("%d GB of memory are free, and %d have to stay so", left>>30, spareMemory>>30)
	}
	room, err = syscall.Mmap(-1, 0, bytes, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		return nil, nil, err
	}
	if err := g.d.Do(func() error { return cuda.Pin(room) }); err != nil {
		return nil, nil, errors.Join(err, syscall.Munmap(room))
	}
	return room, func() error {
		return errors.Join(g.d.Do(func() error { return cuda.Unpin(room) }), syscall.Munmap(room))
	}, nil
}

const spareMemory = 4 << 30

// availableIn reads the bytes that /proc/meminfo says are available, or 0.
func availableIn(info []byte) int {
	for line := range strings.Lines(string(info)) {
		var kb int
		if n, _ := fmt.Sscanf(line, "MemAvailable: %d kB", &kb); n == 1 {
			return kb << 10
		}
	}
	return 0
}
