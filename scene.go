package main

import (
	"fmt"
	"io"
	"math"
	"slices"
)

const (
	sceneLine  = 56   // pixels on a side of a token's square
	sceneBest  = 448  // of a square that is as large as a view should be
	mostSlices = 9    // of a picture
	mostScene  = 2048 // patches in a view: more than the narrowest picture has
)

// omniLens is MiniCPM-o's: four patches become one inside its tower, and four of those one behind it.
var omniLens = lens{patch: 14, token: 4, nested: true}

// marks are the control tokens that a scene has around its views.
type marks struct{ open, shut, sliceOpen, sliceShut, line int }

// scene is a picture as MiniCPM-o takes it: a view of the whole and, of a large one, a closer view of every slice. In a prompt it is
// one row of tokens, the marks among them.
type scene struct {
	views  []*picture
	tokens []sceneToken
	apart  int32 // places left free before it: 1 for a video's frame that follows another
}

// sceneToken is a mark, or a view's next token if word is -1. All lie on one canvas, in the scene's time.
type sceneToken struct {
	word int
	at   spot
}

// newScene makes a scene of an RGB image, in at most so many slices.
func newScene(rgb []uint8, w, h, most int, m marks) *picture {
	view := func(toW, toH int) []uint8 { return resize(rgb, w, h, toW, toH, cubic) }
	across, down := sliceGrid(w, h, most)
	s := &scene{}
	wide, high := viewSize(float64(w), float64(h), across == 0)
	whole := omniLens.frames(view(wide, high), nil, high/sceneLine, wide/sceneLine)
	s.views = append(s.views, whole)

	rows, cols := whole.rows, whole.cols // the canvas
	if across > 0 {
		wide, high = viewSize(evenly(w, across), evenly(h, down), true)
		all := view(wide*across, high*down)
		rows, cols = high/sceneLine, wide/sceneLine
		for i := range across * down {
			one := make([]uint8, 0, 3*wide*high)
			for y := range high {
				one = append(one, all[3*((i/across*high+y)*wide*across+i%across*wide):][:3*wide]...)
			}
			s.views = append(s.views, omniLens.frames(one, nil, rows, cols))
		}
	}
	high, wide = rows*max(down, 1), cols*max(across, 1)

	mark := func(word, row, col int) {
		s.tokens = append(s.tokens, sceneToken{word, spot{0, int32(row), int32(col)}})
	}
	mark(m.open, -1, -1)
	for i := range whole.rows * whole.cols {
		mark(-1, spread(i/whole.cols, whole.rows, high), spread(i%whole.cols, whole.cols, wide))
	}
	mark(m.shut, high, wide)
	for i := range across * down {
		row, col := i/across*rows, i%across*cols
		if i > 0 && col == 0 {
			mark(m.line, row-1, wide)
		}
		mark(m.sliceOpen, row, col)
		for j := range rows * cols {
			mark(-1, row+j/cols, col+j%cols)
		}
		mark(m.sliceShut, row+rows-1, col+cols-1)
	}
	if across > 0 { // what follows starts after the whole's last mark, not the slice's
		s.tokens[len(s.tokens)-1].at[3] = 1
	}
	p := &picture{rows: 1, cols: len(s.tokens), scene: s}
	p.name()
	return p
}

// name gives a scene the id of its first token.
func (p *picture) name() {
	p.id = idOf(firstPicture, func(w io.Writer) {
		fmt.Fprintln(w, "scene", p.scene.apart, p.scene.tokens)
		for _, v := range p.scene.views {
			fmt.Fprintln(w, v.id)
		}
	})
}

// follow is the same picture as a video's frame right after another.
func (p *picture) follow() *picture {
	s := *p.scene
	s.apart = 1
	next := &picture{rows: 1, cols: p.cols, scene: &s}
	next.name()
	return next
}

// spread puts the i-th of n over to places, as torch's linspace does, rounded to even.
func spread(i, n, to int) int {
	if n < 2 || n == to {
		return i
	}
	step := float32(to-1) / float32(n-1)
	at := float32(i) * step
	if i >= n/2 {
		at = float32(to-1) - step*float32(n-1-i)
	}
	return int(math.RoundToEven(float64(at)))
}

// evenly gives a slice's side when so many are to share a line.
func evenly(n, among int) float64 {
	return max(math.RoundToEven(float64(n)/float64(among)), 1)
}

// viewSize gives a view the shape of w by h, in whole tokens. A small one grows only if grow is set.
func viewSize(w, h float64, grow bool) (int, int) {
	if w*h > sceneBest*sceneBest || grow {
		r := w / h
		h = math.Trunc(sceneBest / math.Sqrt(r))
		w = math.Trunc(h * r)
	}
	to := func(x float64) int { return max(int(math.RoundToEven(x/sceneLine))*sceneLine, sceneLine) }
	return to(w), to(h)
}

// sliceGrid gives how a picture is sliced, or 0 and 0 if it isn't: about as many slices as it has views' sizes, in the grid whose
// shape is nearest to the picture's.
func sliceGrid(w, h, most int) (across, down int) {
	n := min(int(math.Ceil(float64(w*h)/(sceneBest*sceneBest))), most)
	if n <= 1 {
		return 0, 0
	}
	shape, least := math.Log(float64(w)/float64(h)), math.Inf(1)
	across, down = 1, 1
	for _, n := range []int{n - 1, n, n + 1} {
		if n == 1 || n > most {
			continue
		}
		for a := 1; a <= n; a++ {
			if n%a != 0 {
				continue
			}
			if off := math.Abs(shape - math.Log(float64(a)/float64(n/a))); off < least {
				across, down, least = a, n/a, off
			}
		}
	}
	return across, down
}

// fill sets the scene's vectors: those of its views, one after another, and between them the marks', which word gives.
func (s *scene) fill(p *picture, views []float32, word func(id int, x []float32)) error {
	n := 0
	for _, t := range s.tokens {
		n += btoi(t.word < 0)
	}
	if n == 0 || len(views)%n != 0 {
		return fmt.Errorf("%d values for %d tokens", len(views), n)
	}
	each := len(views) / n
	vectors := make([]float32, 0, each*len(s.tokens))
	for _, t := range s.tokens {
		if t.word < 0 {
			vectors, views = append(vectors, views[:each]...), views[each:]
			continue
		}
		vectors = slices.Grow(vectors, each)[:len(vectors)+each]
		word(t.word, vectors[len(vectors)-each:])
	}
	p.vectors = vectors
	return nil
}
