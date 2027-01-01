package main

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/alixanderthegreat/goin/cuda"
)

// TestTrellisCard has the card make a matrix that the CPU makes too, and expects it to be as good.
func TestTrellisCard(t *testing.T) {
	index := card(t)
	const rows, cols = 256, 640
	c, err := newFitCard(index, rows*cols, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	defer c.d.Close()
	random := rand.New(rand.NewPCG(3, 4))
	w := make([]float32, rows*cols)
	for i := range w {
		w[i] = 0.02 * float32(random.NormFloat64()*math.Exp(0.5*math.Sin(float64(i%cols))))
	}
	g := madeGram(cols, 2000, random)
	for _, rate := range []int{48, 64} {
		f := must(newTrellisFit(w, rows, cols, rate, 1))(t)
		if err := f.factor(f.turned(g)); err != nil {
			t.Fatal(err)
		}
		pull := make([]float32, cols*cols)
		f.fitScale()
		slow, says := f.write(0, rows/trellisBlock, g)
		theirs := must(newTrellis(rows, cols, rate, slow))(t)
		var data []byte
		var off float64
		if err := c.d.Do(func() (err error) {
			if err := c.factor(f.turned(g), cols); err != nil {
				return err
			}
			if err := cuda.Download(pull, c.square); err != nil {
				return err
			}
			sum := c.floats(g.sum)
			if c.err != nil {
				return c.err
			}
			data, off, err = c.write(f, f.inners(), f.turned(g), sum, g)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		var apart, size float64
		for i := range cols {
			for j := (i/trellisTile + 1) * trellisTile; j < cols; j++ {
				d, v := float64(pull[i*cols+j]-f.pull[i*cols+j]), float64(f.pull[i*cols+j])
				apart, size = apart+d*d, size+v*v
			}
		}
		if apart > 1e-4*size {
			t.Errorf("rate %d: what an error adds is %v away", rate, math.Sqrt(apart/size))
		}
		ours := must(newTrellis(rows, cols, rate, data))(t)
		mine, want := costOf(w, ours.floats(), g), costOf(w, theirs.floats(), g)
		t.Logf("rate %d: %.4g on the card, %.4g on the CPU, and it says %.4g", rate, mine, want, off)
		if math.Abs(mine/want-1) > 0.03 || math.Abs(off/mine-1) > 0.01 || math.Abs(says/want-1) > 0.01 {
			t.Errorf("rate %d: another error", rate)
		}
	}
}
