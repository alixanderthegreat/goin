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

// feed gives how many of ids were taken. Only the first card heeds ctx: the others finish what it began, so all end at the
// same token.
func (p *pipe) feed(ctx context.Context, ids []int, want bool) (taken int, err error) {
	type pass struct {
		ids     []int
		want    bool
		streams []float32
	}
	errs := make([]error, p.cards)
	stop := make(chan struct{}) // closed at the first error
	var once sync.Once
	var all sync.WaitGroup
	var in, back chan pass // from the card before, and its buffers back to it
	for i := range p.cards {
		var out, free chan pass
		if i+1 < p.cards {
			out, free = make(chan pass, 2), make(chan pass, 2)
			for j := range 2 {
				free <- pass{streams: p.streams[i*2+j]}
			}
		}
		from, done := in, back
		all.Go(func() {
			if out != nil {
				defer close(out)
			}
			for {
				var x, y pass
				if from != nil {
					var more bool
					select {
					case x, more = <-from:
					case <-stop:
					}
					if !more {
						return
					}
				} else {
					if taken == len(ids) || ctx.Err() != nil {
						return
					}
					x.ids = ids[taken:min(taken+p.next(taken), len(ids))]
					x.want = want && taken+len(x.ids) == len(ids)
				}
				if free != nil {
					select {
					case y = <-free:
					case <-stop:
						return
					}
				}
				err := p.run(i, x.ids, x.want, x.streams, y.streams)
				if err != nil {
					errs[i] = err
					once.Do(func() { close(stop) })
					return
				}
				if done != nil {
					done <- x
				} else {
					taken += len(x.ids)
				}
				if out != nil {
					y.ids, y.want = x.ids, x.want
					out <- y
				}
			}
		})
		in, back = out, free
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
