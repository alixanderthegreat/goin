package main

import (
	"slices"
	"testing"
)

// page is a screen of w by h with lines of writing from a place on.
func page(w, h, from int) []uint8 {
	rgb := slices.Repeat([]uint8{250}, 3*w*h)
	for y := from; y < min(from+60, h); y++ {
		for x := w / 4; x < w/2; x++ {
			if y%20 < 12 && x%6 < 3 {
				copy(rgb[3*(y*w+x):], []uint8{20, 20, 20})
			}
		}
	}
	return rgb
}

// TestLook: a screen is seen in slices when it is another, and small in between.
func TestLook(t *testing.T) {
	const w, h = 1280, 720
	l := &live{seen: pictures{}}
	show := func(rgb []uint8, detail string) { l.frame = newLiveFrame(rgb, w, h, detail, testMarks) }
	noisy := page(w, h, 100)
	for i := range noisy {
		noisy[i] = uint8(int(noisy[i]) + i*7%5 - 2)
	}
	for i, x := range []struct {
		say  string
		do   func()
		fine bool
	}{
		{"the first", func() { show(page(w, h, 100), "") }, true},
		{"nothing new", func() {}, false},
		{"another, but too soon", func() { show(page(w, h, 400), "auto") }, false},
		{"still too soon", func() {}, false},
		{"still too soon", func() {}, false},
		{"now it is time", func() {}, true},
		{"asked for", func() { show(page(w, h, 100), "high") }, true},
		{"only once", func() {}, false},
		{"unwanted", func() { show(page(w, h, 600), "low") }, false},
		{"a while", func() { l.fine.unit = 50 }, false},
		{"as the last in slices, with noise", func() { show(noisy, "") }, false},
		{"the last in slices is forgotten", func() { delete(l.seen, l.fine.id) }, true},
	} {
		x.do()
		p := l.look()
		l.place(nil, p)
		if fine := len(p.scene.views) > 1; fine != x.fine {
			t.Errorf("%d, %s: %d views", i, x.say, len(p.scene.views))
		}
	}
	l = &live{seen: pictures{}, frame: newLiveFrame(make([]uint8, 3*300*200), 300, 200, "high", testMarks)}
	if p := l.look(); len(p.scene.views) != 1 {
		t.Errorf("a small picture has %d views", len(p.scene.views))
	}
}
