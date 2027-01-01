package main

import (
	"context"
	"slices"
	"sync"
	"unsafe"
)

// shelf.go: conversations that lost their place on the cards. What a conversation keeps of its tokens is copied to the host's memory
// before others take its room, and a request that goes on from it gets it back, which takes far less time than reading it again.
//
// The memory is in chunks, each what one layer keeps of a page of tokens. The same tokens from the start on give the same bits, so
// conversations that begin alike share the chunks of that part, and one that went on needs only its new ones.

// parker is an engine whose sequence can leave the cards and come back.
type parker interface {
	shape() shape
	// spread gives the first page that the windows before the end and before the marks begin in, of those that the cards still have, and
	// which of the marks can be gone back to from there. Without any it is the page after the last.
	spread(end int, marks []*mark) (from int, kept []*mark)
	// near is whether the sequence can go back to its first n tokens, if the cards have the windows from a page on.
	near(from, n int) bool
	// knows is the run of tokens that the guesser has read.
	knows() [2]int
	// move copies parcels from the cards, or to them. at gives a chunk's memory.
	move(out bool, parcels []parcel, at func(chunk int32) []byte) error
	// arrive tells it what move has brought: the first n tokens, and the windows from a page on.
	arrive(n, from int, knows [2]int, marks []*mark)
}

// shape is what a sequence needs: the bytes of a chunk, how many chunks a page has in the pool and in the windows' rings, and how many
// its guesser has in all.
type shape struct{ bytes, long, short, known int }

// parcel is some of a sequence: a page in the pool, or one in the rings, or all that its guesser knows.
type parcel struct {
	kind   int
	page   int
	chunks []int32
}

const (
	longParcel = iota
	shortParcel
	knownParcel
)

// worthParking is how many tokens it takes to copy them rather than to read them again.
const worthParking = 1024

// parked is a conversation on the shelf.
type parked struct {
	ids         []int
	marks       []*parkedMark // the first and the last
	from        int           // the first page of short
	long, short [][]int32
	known       []int32
	knows       [2]int
	taken       int // by how many requests right now: it stays while there are any
}

// parkedMark is a mark whose state is in chunks: sizes says how long its slices are, one after the other.
type parkedMark struct {
	mark
	sizes  [][]int
	chunks []int32
}

func (k *parkedMark) bytes() (n int) {
	for _, card := range k.sizes {
		for _, size := range card {
			n += 4 * size
		}
	}
	return n
}

// copy copies the state to the chunks, or from them.
func (k *parkedMark) copy(state [][][]float32, out bool, at func(int32) []byte) {
	if len(k.chunks) == 0 {
		return
	}
	done, whole := 0, len(at(k.chunks[0]))
	for _, card := range state {
		for _, x := range card {
			for b := floatBytes(x); len(b) > 0; {
				c := at(k.chunks[done/whole])[done%whole:]
				n := min(len(b), len(c))
				if out {
					copy(c, b[:n])
				} else {
					copy(b, c[:n])
				}
				b, done = b[n:], done+n
			}
		}
	}
}

func floatBytes(x []float32) []byte {
	if len(x) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), 4*len(x))
}

type shelf struct {
	e shape
	p parker // any of them: for what is the same for all

	mu    sync.Mutex
	room  []byte
	free  []int32
	uses  []int32   // of each chunk, by how many of items
	items []*parked // the one that nobody wanted for the longest first
}

// newShelf uses room for the sequences of engines like p.
func newShelf(p parker, room []byte) *shelf {
	s := &shelf{e: p.shape(), p: p, room: room}
	n := len(room) / s.e.bytes
	s.uses = make([]int32, n)
	for i := n - 1; i >= 0; i-- {
		s.free = append(s.free, int32(i))
	}
	return s
}

// chunks is how many it takes for so many bytes.
func (s *shelf) chunks(bytes int) int { return (bytes + s.e.bytes - 1) / s.e.bytes }

func (s *shelf) at(chunk int32) []byte { return s.room[int(chunk)*s.e.bytes:][:s.e.bytes] }

// common is how many tokens two texts begin with alike.
func common(a, b []int) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// reach gives the length that a request for ids can go on from, if it had p.
func (s *shelf) reach(p *parked, ids []int) int {
	same := common(p.ids, ids)
	if same == len(ids) {
		if slices.ContainsFunc(p.marks, func(k *parkedMark) bool { return k.pos == same && k.logits != nil }) {
			return same
		}
		same--
	}
	if same <= 0 || s.p.near(p.from, same) {
		return max(0, same)
	}
	best := 0
	for _, k := range p.marks {
		if k.pos <= same {
			best = max(best, k.pos)
		}
	}
	return best
}

// find gives the conversation that leaves the least to read of ids, and how much of it there is. Whoever asks says when it is done with it.
func (s *shelf) find(ids []int) (best *parked, n int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, p := range s.items {
		if m := s.reach(p, ids); m > n {
			best, n = p, m
		}
	}
	if best != nil {
		best.taken++
	}
	return best, n
}

func (s *shelf) done(p *parked) {
	if p != nil {
		s.mu.Lock()
		p.taken--
		s.mu.Unlock()
	}
}

// touch makes p the last to go. The caller has the lock.
func (s *shelf) touch(p *parked) {
	if i := slices.Index(s.items, p); i >= 0 {
		s.items = append(slices.Delete(s.items, i, i+1), p)
	}
}

// share adds n to the uses of p's chunks, and frees those that have none left. The caller has the lock.
func (s *shelf) share(p *parked, n int32) {
	parts := [][][]int32{p.long, p.short, {p.known}}
	for _, k := range p.marks {
		parts = append(parts, [][]int32{k.chunks})
	}
	for _, part := range parts {
		for _, chunks := range part {
			for _, c := range chunks {
				if s.uses[c] += n; s.uses[c] == 0 {
					s.free = append(s.free, c)
				}
			}
		}
	}
}

// drop takes a conversation off the shelf. The caller has the lock.
func (s *shelf) drop(p *parked) {
	s.items = slices.DeleteFunc(s.items, func(x *parked) bool { return x == p })
	s.share(p, -1)
}

// clear frees n chunks if it can, of those that nobody wanted for the longest. The caller has the lock.
func (s *shelf) clear(n int) bool {
	for len(s.free) < n {
		i := slices.IndexFunc(s.items, func(p *parked) bool { return p.taken == 0 })
		if i < 0 {
			return false
		}
		s.drop(s.items[i])
	}
	return true
}

// put copies a sequence of ids to the shelf, unless it is there. If there is no room for it, nothing happens.
func (s *shelf) put(e parker, ids []int, marks []*mark) error {
	p := &parked{ids: slices.Clone(ids), knows: e.knows()}
	if len(marks) > 2 {
		marks = []*mark{marks[0], marks[len(marks)-1]}
	}
	p.from, marks = e.spread(len(ids), marks)
	for _, k := range marks {
		x := &parkedMark{mark: mark{pos: k.pos, logits: k.logits}}
		for _, card := range k.state {
			var sizes []int
			for _, part := range card {
				sizes = append(sizes, len(part))
			}
			x.sizes = append(x.sizes, sizes)
		}
		p.marks = append(p.marks, x)
	}
	pages, parcels, old := pagesOf(len(ids)), []parcel(nil), (*parked)(nil)

	s.mu.Lock()
	same := 0
	for _, x := range s.items {
		if n := common(x.ids, ids); n > same {
			old, same = x, n
		}
	}
	if old != nil && same == len(ids) && s.p.near(old.from, same) {
		s.touch(old)
		s.mu.Unlock()
		return nil
	}
	p.long, p.short = make([][]int32, pages), make([][]int32, max(0, pages-p.from))
	for i := range same / pageTokens {
		p.long[i] = old.long[i]
		if at := i - old.from; i >= p.from && at >= 0 && at < len(old.short) {
			p.short[i-p.from] = old.short[at]
		}
	}
	for _, k := range p.marks {
		if old == nil || k.pos > same || k.sizes == nil {
			continue
		}
		if i := slices.IndexFunc(old.marks, func(x *parkedMark) bool { return x.pos == k.pos && x.sizes != nil }); i >= 0 {
			k.chunks = old.marks[i].chunks
		}
	}
	s.share(p, 1)
	need := s.e.known
	for _, k := range p.marks {
		if k.chunks == nil {
			need += s.chunks(k.bytes())
		}
	}
	for i := range pages {
		if p.long[i] == nil {
			need += s.e.long
		}
		if i >= p.from && p.short[i-p.from] == nil {
			need += s.e.short
		}
	}
	if need > len(s.uses) || !s.clear(need) {
		s.share(p, -1)
		s.mu.Unlock()
		return nil
	}
	chunks := func(n int) []int32 {
		at := len(s.free) - n
		chunks := slices.Clone(s.free[at:])
		s.free = s.free[:at]
		for _, c := range chunks {
			s.uses[c] = 1
		}
		return chunks
	}
	take := func(kind, page, n int) (c []int32) {
		if n > 0 {
			c = chunks(n)
			parcels = append(parcels, parcel{kind, page, c})
		}
		return c
	}
	states := make([][][][]float32, len(marks))
	for i, k := range p.marks {
		if k.sizes != nil && k.chunks == nil {
			k.chunks, states[i] = chunks(s.chunks(k.bytes())), marks[i].state
		}
	}
	for i := range pages {
		if p.long[i] == nil {
			p.long[i] = take(longParcel, i, s.e.long)
		}
		if i >= p.from && p.short[i-p.from] == nil {
			p.short[i-p.from] = take(shortParcel, i, s.e.short)
		}
	}
	p.known = take(knownParcel, 0, s.e.known)
	s.mu.Unlock()

	for i, k := range p.marks {
		k.copy(states[i], true, s.at)
	}
	err := e.move(true, parcels, s.at)

	s.mu.Lock()
	defer s.mu.Unlock()
	if err != nil {
		s.share(p, -1)
		return err
	}
	// What this one went on from isn't needed, but for the end of a reply that wasn't sent back.
	if old != nil && old.taken == 0 && len(old.ids)-same < worthParking && len(ids) >= len(old.ids) && slices.Contains(s.items, old) {
		s.drop(old)
	}
	s.items = append(s.items, p)
	return nil
}

// bring copies the first n tokens of p to a sequence, whose pages before the page first have them already.
func (s *shelf) bring(e parker, p *parked, first, n int) ([]*mark, error) {
	var parcels []parcel
	for i := first; i < pagesOf(n); i++ {
		parcels = append(parcels, parcel{longParcel, i, p.long[i]})
	}
	if s.e.short > 0 && s.p.near(p.from, n) {
		for i := p.from; i < pagesOf(n); i++ {
			parcels = append(parcels, parcel{shortParcel, i, p.short[i-p.from]})
		}
	}
	if len(p.known) > 0 {
		parcels = append(parcels, parcel{knownParcel, 0, p.known})
	}
	if err := e.move(false, parcels, s.at); err != nil {
		return nil, err
	}
	var marks []*mark
	for _, k := range p.marks {
		if k.pos <= n {
			own := k.mark
			for _, card := range k.sizes {
				var parts [][]float32
				for _, size := range card {
					parts = append(parts, make([]float32, size))
				}
				own.state = append(own.state, parts)
			}
			k.copy(own.state, false, s.at)
			marks = append(marks, &own)
		}
	}
	e.arrive(n, p.from, [2]int{min(p.knows[0], n), min(p.knows[1], n)}, marks)
	s.mu.Lock()
	s.touch(p)
	s.mu.Unlock()
	return marks, nil
}

// park puts the talk on the shelf, if there is one and it is worth that.
func (t *talk) park() error {
	e, ok := t.e.(parker)
	if !ok || t.in.shelf == nil || t.lost || len(t.ids) < worthParking {
		return nil
	}
	err := t.settle()
	if err == nil {
		err = t.in.shelf.put(e, t.ids, t.marks)
	}
	t.lost = err != nil
	return err
}

// room gets the talk the pages for ids. What it would lose by going on to them goes on the shelf, and what is there of them comes back.
func (t *talk) room(ctx context.Context, ids []int) error {
	t.returned = 0
	s := t.in.shelf
	if s == nil {
		return t.in.claim(ctx, t, len(ids), true)
	}
	kept := t.reusable(ids)
	p, n := s.find(ids)
	defer func() { s.done(p) }()
	better := n >= kept+worthParking
	left := kept
	if better {
		left = common(t.ids, ids[:n])
	}
	if len(t.ids)-left >= worthParking {
		if err := t.park(); err != nil {
			return err
		}
	}
	if err := t.in.claim(ctx, t, len(ids), true); err != nil || !better {
		return err
	}
	first := 0
	if !t.lost {
		first = common(t.ids, ids[:n]) / pageTokens
	}
	marks, err := s.bring(t.e.(parker), p, first, n)
	if err != nil {
		t.lost = true
		return err
	}
	t.ids, t.marks, t.path = slices.Clone(ids[:n]), marks, t.path[:0]
	t.lost, t.moved, t.returned = false, true, n-kept
	return nil
}
