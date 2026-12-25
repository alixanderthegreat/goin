package main

import (
	"context"
	"errors"
	"fmt"
	"testing"
)

// Every card adds up what the one before made of a batch, so a batch that is lost, late or in a buffer still in use shows.
func TestPipe(t *testing.T) {
	broken := errors.New("broken")
	const size = 5
	for cards := 1; cards <= 4; cards++ {
		for _, n := range []int{1, 4, 5, 98, 100} {
			for fails := -1; fails < cards; fails++ {
				for _, stops := range []bool{false, true} {
					if stops && fails >= 0 {
						continue
					}
					t.Run(fmt.Sprintf("%d cards, %d tokens, fails %d, stops %v", cards, n, fails, stops), func(t *testing.T) {
						ids := make([]int, n)
						for i := range ids {
							ids[i] = i
						}
						at := n / 2 / size // the batch that something happens at
						ctx, cancel := context.WithCancel(t.Context())
						defer cancel()
						streams := make([][]float32, 2*(cards-1))
						for i := range streams {
							streams[i] = make([]float32, size)
						}
						seen, wanted := make([]int, cards), make([]int, cards)
						p := pipe{cards, streams, func(int) int { return size }, func(card int, part []int, want bool, in, out []float32) error {
							if (in == nil) != (card == 0) || (out == nil) != (card == cards-1) {
								t.Errorf("card %d has the wrong buffers", card)
							}
							for i, id := range part {
								x := float32(id)
								if in != nil {
									x = in[i]
								}
								if id != seen[card]+i || x != float32(id+card) {
									t.Errorf("card %d has token %d as %v, after %d", card, id, x, seen[card]+i)
								}
								if out != nil {
									out[i] = x + 1
								}
							}
							if part[0]/size == at {
								if card == fails {
									return broken
								}
								if stops && card == 0 {
									cancel()
								}
							}
							seen[card] += len(part)
							if want {
								wanted[card]++
							}
							return nil
						}}
						taken, err := p.feed(ctx, ids, true)
						if fails >= 0 {
							if !errors.Is(err, broken) {
								t.Fatalf("the error is %v", err)
							}
							return
						}
						all := n
						if stops {
							all = min(n, (at+1)*size)
						}
						if taken != all || (err != nil) != (all < n) || err != nil && !errors.Is(err, context.Canceled) {
							t.Fatalf("it took %d of %d, with %v", taken, n, err)
						}
						for card := range cards {
							if seen[card] != all || wanted[card] != btoi(all == n) {
								t.Errorf("card %d had %d tokens, and was asked for logits %d times", card, seen[card], wanted[card])
							}
						}
					})
				}
			}
		}
	}
}
