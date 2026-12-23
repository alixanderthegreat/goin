package main

import (
	"cmp"
	"math"
	"math/rand/v2"
	"slices"
)

// sampler picks tokens. A temperature of 0 takes the likeliest; otherwise one is drawn from the topK likeliest (0: all),
// less the tail beyond topP of their probability and any under minP of the first one's.
type sampler struct {
	temperature, topP, minP float64
	topK                    int
	random                  *rand.Rand
	best                    []choice
}

type choice struct {
	id    int
	logit float32
	share float64
}

// pick gives a token that allow takes, or -1 if there is none. A nil allow takes them all.
func (s *sampler) pick(logits []float32, allow func(id int) bool) int {
	if allow == nil {
		allow = func(int) bool { return true }
	}
	if s.temperature <= 0 {
		best := -1
		for id, x := range logits {
			if (best < 0 || x > logits[best]) && allow(id) {
				best = id
			}
		}
		return best
	}
	k := s.topK
	if k <= 0 || k > len(logits) {
		k = len(logits)
	}
	before := func(a, b choice) int { return cmp.Or(cmp.Compare(b.logit, a.logit), a.id-b.id) }
	best := s.best[:0]
	if k > 256 {
		for id, x := range logits {
			if allow(id) {
				best = append(best, choice{id: id, logit: x})
			}
		}
		slices.SortFunc(best, before)
		best = best[:min(k, len(best))]
	} else {
		for id, x := range logits {
			if len(best) == k && x <= best[k-1].logit || !allow(id) {
				continue
			}
			c := choice{id: id, logit: x}
			at, _ := slices.BinarySearchFunc(best, c, before)
			if len(best) == k {
				best = best[:k-1]
			}
			best = slices.Insert(best, at, c)
		}
	}
	s.best = best
	if len(best) == 0 {
		return -1
	}
	sum := 0.0
	for i := range best {
		best[i].share = math.Exp(float64(best[i].logit-best[0].logit) / s.temperature)
		sum += best[i].share
	}
	kept, upTo := 0.0, len(best)
	for i, c := range best {
		if i > 0 && (kept >= s.topP*sum || c.share < s.minP) { // the first one's share is 1
			upTo = i
			break
		}
		kept += c.share
	}
	at := s.random.Float64() * kept
	for _, c := range best[:upTo] {
		if at -= c.share; at < 0 {
			return c.id
		}
	}
	return best[0].id
}
