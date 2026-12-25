package main

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"time"
)

// pace is what the sequences on the same cards know of each other.
type pace struct {
	stepped atomic.Int64 // when it last took a token alone, in Unix milliseconds
	left    atomic.Int64 // how many tokens of a prompt it still has to read
}

type paces []*pace

// besideRows is how many tokens a batch may have while another sequence makes a reply or reads a shorter prompt, which
// waits for one of its layers each time it needs a card. With more the reply loses more than the prompt gains.
var besideRows = 256

// most is how many tokens the next batch of p may have, rows if it has the cards to itself.
func (all paces) most(p *pace, rows int) int {
	for _, x := range all {
		if x == p {
			continue
		}
		left := x.left.Load()
		if shorter := left > 0 && left < p.left.Load(); shorter || time.Now().UnixMilli()-x.stepped.Load() < 1000 {
			return min(rows, besideRows)
		}
	}
	return rows
}

// pipe runs tokens in batches, every card on its own: while one is at a batch, the card before is at the next.
type pipe struct {
	cards   int
	streams [][]float32         // two buffers for every card but the last, to pass on what it made
	next    func(taken int) int // how many tokens the next batch may have
	run     func(card int, ids []int, want bool, in, out []float32) error
}

// pass is a batch, with what the card before made of it.
type pass struct {
	ids  []int
	want bool
	made []float32
}

// link is between two cards: batches go one way, and their buffers come back.
type link struct {
	full  chan pass
	empty chan []float32
}

func newLink(buffers [][]float32) *link {
	l := &link{make(chan pass, len(buffers)), make(chan []float32, len(buffers))}
	for _, b := range buffers {
		l.empty <- b
	}
	return l
}

// feed gives how many of ids were taken. Only the first card heeds ctx: the others finish what it began, so all end at the
// same token.
func (p *pipe) feed(ctx context.Context, ids []int, want bool) (taken int, err error) {
	errs := make([]error, p.cards)
	stop := make(chan struct{}) // closed at the first error
	var once sync.Once
	var all sync.WaitGroup
	take := func() (x pass, ok bool) {
		if taken == len(ids) || ctx.Err() != nil {
			return x, false
		}
		x.ids = ids[taken:min(taken+p.next(taken), len(ids))]
		x.want = want && taken+len(x.ids) == len(ids)
		return x, true
	}
	done := func(x pass) { taken += len(x.ids) }
	for i := range p.cards {
		var out *link
		if i+1 < p.cards {
			out = newLink(p.streams[2*i:][:2])
		}
		from, back := take, done
		all.Go(func() {
			if errs[i] = p.work(i, from, back, out, stop); errs[i] != nil {
				once.Do(func() { close(stop) })
			}
		})
		if out != nil {
			take = func() (pass, bool) { return receive(out.full, stop) }
			done = func(x pass) { out.empty <- x.made }
		}
	}
	all.Wait()
	if err := errors.Join(errs...); err != nil {
		return taken, err
	}
	if taken < len(ids) {
		return taken, ctx.Err()
	}
	return taken, nil
}

// work runs a card's part of every batch that take gives, and passes on what it made to out, if there is a card after it.
func (p *pipe) work(card int, take func() (pass, bool), done func(pass), out *link, stop <-chan struct{}) error {
	if out != nil {
		defer close(out.full)
	}
	for {
		x, ok := take()
		if !ok {
			return nil
		}
		y := pass{ids: x.ids, want: x.want}
		if out != nil {
			if y.made, ok = receive(out.empty, stop); !ok {
				return nil
			}
		}
		if err := p.run(card, x.ids, x.want, x.made, y.made); err != nil {
			return err
		}
		done(x)
		if out != nil {
			out.full <- y
		}
	}
}

// receive waits for the next of c, and gives false if there is none, or when stop is closed.
func receive[T any](c <-chan T, stop <-chan struct{}) (x T, ok bool) {
	select {
	case x, ok = <-c:
	case <-stop:
	}
	return x, ok
}
