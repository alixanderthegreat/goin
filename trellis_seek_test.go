package main

import (
	"math/rand/v2"
	"testing"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// TestTrellisSeek holds the card's search to the CPU's: its codes have to stand for the weights it gives, and to be as near.
func TestTrellisSeek(t *testing.T) {
	index := card(t)
	g := &board{}
	if err := g.open(index, (*cuda.Device).Seek, func() error { return nil }); err != nil {
		t.Fatal(err)
	}
	defer g.d.Close()
	const many, some = 2304, 16
	random := rand.New(rand.NewPCG(1, 2))
	want, got := make([]float32, many*256), make([]float32, many*256)
	for i := range want {
		want[i] = 1.05 * float32(random.NormFloat64())
	}
	for _, rate := range []int{40, 48, 50, 54, 56, 58, 62, 64} {
		codes, c, size := make([]byte, many*2*rate), codeOf(rate), 2*rate
		var took time.Duration
		if err := g.d.Do(func() error {
			in, to, out, off, back := g.floats(want), g.alloc(len(codes)/4), g.alloc(len(got)), g.alloc(len(got)), g.alloc(many*trellisPairs*seekStates/2)
			if g.err != nil {
				return g.err
			}
			defer func() {
				for _, b := range []cuda.Buf{in, to, out, off, back} {
					g.d.Free(b)
				}
			}()
			for range 2 {
				start := time.Now()
				g.s.Launch(g.k["trellis_seek"], cuda.Grid{X: many, Block: 256}, in, in, out, off, to, back, trellisTile, rate, rate, int(c.mult), c.turn, int(c.first), int(c.second))
				if err := g.s.Sync(); err != nil {
					return err
				}
				took = time.Since(start)
			}
			if err := cuda.Download(codes, to); err != nil {
				return err
			}
			return cuda.Download(got, out)
		}); err != nil {
			t.Fatal(err)
		}
		near := make([][2]float64, some)
		par(some, func(i int) {
			var x, y, read trellisWeights
			for a := range x {
				for b := range x[a] {
					x[a][b] = want[i*256+b*16+a]
				}
			}
			newTrellisWriter(rate).write(&x, make([]byte, size), &y)
			m := &trellis{rate: rate, codes: append(codes[i*size:][:size:size], make([]byte, 3*size)...)}
			m.tile(0, 0, 32, &read)
			for a := range x {
				for b, v := range x[a] {
					mine := got[i*256+b*16+a]
					if mine != read[a][b] {
						t.Errorf("rate %d: tile %d reads back other weights", rate, i)
						return
					}
					near[i][0] += float64((mine - v) * (mine - v))
					near[i][1] += float64((y[a][b] - v) * (y[a][b] - v))
				}
			}
		})
		for i, n := range near {
			if n[0] > n[1]*1.0001 || n[0] < n[1]*0.9999 {
				t.Errorf("rate %d: tile %d is %v away, and the CPU's %v", rate, i, n[0], n[1])
			}
		}
		t.Logf("rate %d: %.0f tiles a second", rate, many/took.Seconds())
	}
}
