package main

const (
	fineEvery  = 5  // units from one picture in slices to the next
	fineSquare = 28 // pixels on a side of what is compared of two pictures
	fineChange = 6  // how far a square's values must be off, on average, for a picture to be another
)

// liveFrame is a picture that a live conversation is shown. The model sees the last one again in every unit, so it is small there: a view
// of the whole. What is written in a screen can't be read in that, so the model sees the slices too, once, when the picture is another.
type liveFrame struct {
	small  *picture
	pixels []uint8         // of the small view, as they are compared
	wide   int             // of them in a line
	fine   func() *picture // with slices, or nil if there are none
	must   bool            // the client asked for the slices
}

// fineView is what is known of the last picture shown in slices.
type fineView struct {
	id     int
	unit   int // units ago
	pixels []uint8
}

// newLiveFrame takes the detail as OpenAI has it: auto or nothing, low or high.
func newLiveFrame(rgb []uint8, w, h int, detail string, m marks) *liveFrame {
	f := &liveFrame{small: newScene(rgb, w, h, 1, m), must: detail == "high"}
	whole := f.small.scene.views[0]
	f.pixels, f.wide = whole.rgb, whole.cols*sceneLine
	if across, _ := sliceGrid(w, h, mostSlices); across > 0 && detail != "low" {
		f.fine = func() *picture { return newScene(rgb, w, h, mostSlices, m) }
	}
	return f
}

// look gives the picture for this unit: the last one shown, in slices if those are due.
func (l *live) look() *picture {
	f, last := l.frame, &l.fine
	last.unit++
	if f.fine == nil {
		return f.small
	}
	known := l.seen[last.id] != nil // and not forgotten with the older half of the conversation
	if !f.must && known && (last.unit < fineEvery || !changed(last.pixels, f.pixels, f.wide)) {
		return f.small
	}
	p := f.fine()
	*last = fineView{id: p.id, pixels: f.pixels}
	f.must = false
	return p
}

// changed tells if two pictures, so wide, differ in a square: somebody turned a page, and not only the light or the noise did.
func changed(a, b []uint8, wide int) bool {
	if len(a) != len(b) {
		return true
	}
	line := 3 * wide
	for y := 0; y < len(a)/line; y += fineSquare {
		for x := 0; x < line; x += 3 * fineSquare {
			off, n := 0, 0
			for at := y*line + x; at < min((y+fineSquare)*line, len(a)); at += line {
				for i := at; i < min(at+3*fineSquare, at-x+line); i++ {
					off += max(int(a[i])-int(b[i]), int(b[i])-int(a[i]))
					n++
				}
			}
			if off > fineChange*n {
				return true
			}
		}
	}
	return false
}
