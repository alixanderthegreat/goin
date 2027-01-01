package main

import (
	"math"
	"math/bits"
)

// muse_eyes.go: a picture on its way to Muse Glimmer's tower. How large it is made, and in what order and from where the tower takes it.

// museEyes is the most pixels in a picture, or in a video's frame.
type museEyes int

func (e museEyes) picture(url string) (*picture, error) {
	rgb, w, h, err := readImage(url)
	if err != nil {
		return nil, err
	}
	line := museLens.line()
	rows, cols := fitMuse(h, w, line, min(museTokens, int(e)/(line*line)))
	return museLens.frames(resize(rgb, w, h, cols*line, rows*line, lanczos), nil, rows, cols), nil
}

func (e museEyes) video(urls []string, rate float64) (*video, error) {
	line := museFilm.line()
	return museFilm.video(urls, rate, museFrames, lanczos, func(_, h, w int) (rows, cols int) {
		return fitMuse(h, w, line, min(museFrame, int(e)/(line*line)))
	})
}

// patches is the most that the tower has to take at once.
func (e museEyes) patches() int {
	return max(min(museTokens, int(e)/(museLens.line()*museLens.line()))*4, min(museFrame, int(e)/(museFilm.line()*museFilm.line()))*16)
}

// fitMuse gives the rows and columns of tokens, so many pixels wide, for a picture: of the four sizes around its own, or around
// the largest that most allows, the one nearest to it in shape. That is the reference's smart_resize.
func fitMuse(h, w, line, most int) (rows, cols int) {
	high, wide := float64(h)/float64(line), float64(w)/float64(line)
	if ratio := wide / high; high*wide > float64(most) {
		high = math.Sqrt(float64(most) / ratio)
		wide = high * ratio
	}
	nearest := math.Inf(1)
	for _, x := range pythonOrder(int(high), int(math.Ceil(high)), int(wide), int(math.Ceil(wide))) {
		if x[0] < 1 || x[1] < 1 || x[0]*x[1] > most {
			continue
		}
		if d := math.Abs(float64(x[0])/float64(x[1]) - float64(h)/float64(w)); d < nearest {
			nearest, rows, cols = d, x[0], x[1]
		}
	}
	if rows == 0 {
		rows, cols = max(1, int(math.RoundToEven(high))), max(1, int(math.RoundToEven(wide)))
	}
	// A picture so narrow that a row of tokens is longer than most: the reference would let it through.
	return min(rows, most), min(cols, most)
}

// pythonOrder gives the pairs of a or b and c or d in the order of a Python set of them. The reference takes the first of equally
// good sizes in that order, and for every square picture there are two.
func pythonOrder(a, b, c, d int) (all [][2]int) {
	var slots [8]*[2]int
	for _, x := range [][2]int{{a, c}, {a, d}, {b, c}, {b, d}} {
		const p1, p2, p5 = 11400714785074694791, 14029467366897019727, 2870177450012600261
		h := uint64(p5)
		for _, v := range x {
			h = bits.RotateLeft64(h+uint64(v)*p2, 31) * p1
		}
		h += 2 ^ (p5 ^ 3527539)
		at := h & 7
		for slots[at] != nil && *slots[at] != x {
			h >>= 5
			at = (at*5 + 1 + h) & 7
		}
		slots[at] = &x
	}
	for _, x := range slots {
		if x != nil {
			all = append(all, *x)
		}
	}
	return all
}

// windows gives the order in which the tower takes a picture's patches, square after square, and where each square ends.
func windows(rows, cols, side int) (order, ends []int) {
	for top := 0; top < rows; top += side {
		for left := 0; left < cols; left += side {
			for y := top; y < min(top+side, rows); y++ {
				for x := left; x < min(left+side, cols); x++ {
					order = append(order, y*cols+x)
				}
			}
			ends = append(ends, len(order))
		}
	}
	return order, ends
}

// place gives the place vectors of a picture's patches in that order, and the cosines and sines of their rotations, by column
// and by row. Past the edge of the table of places everything is 0, as in torch's grid_sample.
func (v *museVision) place(order []int, rows, cols int) (places, cos, sin []float32) {
	t := v.c.Tower
	const half, each = museHeadDim / 2, museHeadDim / 4
	n, wide := len(order), t.Hidden
	places, cos, sin = make([]float32, n*wide), make([]float32, n*half), make([]float32, n*half)
	table, freq := make([]float32, t.Rows*t.Cols*wide), make([]float32, each)
	par(v.places.rows, func(i int) { v.places.row(i, table[i*wide:][:wide]) })
	for i := range freq {
		freq[i] = float32(math.Pow(t.Rope.Theta, -float64(2*i)/half))
	}
	between := func(i, n, side int) (int, float32) {
		x := (float32(i)+0.5)*float32(side)/float32(n) - 0.5
		low := float32(math.Floor(float64(x)))
		return int(low), x - low
	}
	par(n, func(i int) {
		row, col := order[i]/cols, order[i]%cols
		y, dy := between(row, rows, t.Rows)
		x, dx := between(col, cols, t.Cols)
		for _, near := range []struct {
			y, x int
			k    float32
		}{{y, x, (1 - dy) * (1 - dx)}, {y, x + 1, (1 - dy) * dx}, {y + 1, x, dy * (1 - dx)}, {y + 1, x + 1, dy * dx}} {
			if near.y >= 0 && near.y < t.Rows && near.x >= 0 && near.x < t.Cols {
				axpy(places[i*wide:][:wide], table[(near.y*t.Cols+near.x)*wide:][:wide], near.k)
			}
		}
		for part, at := range [2]int{col + 1, row + 1} {
			for j, f := range freq {
				s, c := math.Sincos(float64(float32(at) * f))
				sin[i*half+part*each+j], cos[i*half+part*each+j] = float32(s), float32(c)
			}
		}
	})
	return places, cos, sin
}

// fold gives the patches that each token is made of, by where they are in order: four after each other, or for a video four
// squares of four.
func (p *picture) fold(order []int) []int32 {
	at := make([]int32, len(order))
	for i, x := range order {
		at[x] = int32(i)
	}
	cols, square := p.cols*p.lens.token, p.lens.token/2
	all := make([]int32, 0, len(order))
	for token := range p.rows * p.cols {
		top, left := token/p.cols*p.lens.token, token%p.cols*p.lens.token
		for part := range 4 {
			for i := range square * square {
				y, x := top+part/2*square+i/square, left+part%2*square+i%square
				all = append(all, at[y*cols+x])
			}
		}
	}
	return all
}
