package main

import (
	"math/rand/v2"
	"sync"
)

const (
	knownStep = 256     // tokens between two digests
	knownMost = 1 << 18 // digests, which is 67 million tokens
)

// known remembers what the conversations have held since the server started, so that a text that is new can be told from one that was
// dropped. It has digests alone, which begin at random and never leave the process.
type known struct {
	mu   sync.Mutex
	seed uint64
	all  map[uint64]bool
	ring []uint64 // the same, the oldest at next once it is full
	next int
	most int
}

func newKnown(most int) *known {
	return &known{seed: rand.Uint64(), all: map[uint64]bool{}, most: most}
}

// each gives f the digest of every start of ids that is a multiple of knownStep long.
func (k *known) each(ids []int, f func(n int, digest uint64)) {
	h := k.seed
	for i, id := range ids {
		h = (h ^ uint64(id)) * 0x9e3779b97f4a7c15
		h ^= h >> 32
		if n := i + 1; n%knownStep == 0 {
			f(n, h)
		}
	}
}

// of is how many of the first tokens of ids a conversation has held before, to a multiple of knownStep.
func (k *known) of(ids []int) (most int) {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.each(ids, func(n int, digest uint64) {
		if k.all[digest] {
			most = n
		}
	})
	return most
}

// add remembers ids, and forgets the oldest if that is too much.
func (k *known) add(ids []int) {
	k.mu.Lock()
	defer k.mu.Unlock()
	k.each(ids, func(_ int, digest uint64) {
		if k.all[digest] {
			return
		}
		k.all[digest] = true
		if len(k.ring) < k.most {
			k.ring = append(k.ring, digest)
			return
		}
		delete(k.all, k.ring[k.next])
		k.ring[k.next] = digest
		k.next = (k.next + 1) % k.most
	})
}
