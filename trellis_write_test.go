package main

import (
	"math/rand/v2"
	"strconv"
	"testing"
)

// TestTrellisWriter writes tiles of random weights, reads them back, and compares the error with what sushi's encoder reaches at the same
// rate, as a part of the weights' own squares (docs/usage-stq.md there, over 8,192 tiles).
func TestTrellisWriter(t *testing.T) {
	for rate, want := range map[int]float64{24: 0.13496, 32: 0.068637, 40: 0.034947, 48: 0.017925, 56: 0.0092501, 64: 0.0047839} {
		t.Run(strconv.Itoa(rate), func(t *testing.T) {
			t.Parallel()
			const cols, tiles = 64, 16
			random := rand.New(rand.NewPCG(1, uint64(rate)))
			w, m := newTrellisWriter(rate), &trellis{rate: rate, codes: make([]byte, tiles*2*rate)}
			var off, all float64
			for i := range tiles {
				var x, got, read trellisWeights
				for a := range x {
					for b := range x[a] {
						x[a][b] = 1.05 * float32(random.NormFloat64())
					}
				}
				w.write(&x, m.codes[i*2*rate:][:2*rate], &got)
				m.tile(i/8*2+i%2, i/2%4, cols, &read)
				if read != got {
					t.Fatalf("tile %d reads back other weights than were written", i)
				}
				for a := range x {
					for b, v := range x[a] {
						off += float64((got[a][b] - v) * (got[a][b] - v))
						all += float64(v * v)
					}
				}
			}
			if got := off / all; got > want*1.05 {
				t.Errorf("the error is %.5f, and sushi's %.5f", got, want)
			}
		})
	}
}
