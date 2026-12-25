package main

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/alixanderthegreat/goin/cuda"
)

var musePictures = filepath.Join("testdata", "muse-pictures")

type musePicturesGolden struct {
	golden
	Vectors [][]float32      `json:"vectors"`
	Seen    [][3]any         `json:"seen"`
	Fit     [][6]int         `json:"fit"`
	Resized map[string][]int `json:"resized"`
}

func readMusePictures(t *testing.T) (g musePicturesGolden) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(musePictures, "golden.json"))
	if err == nil {
		err = json.Unmarshal(data, &g)
	}
	if err != nil || len(g.Next) != 12 || len(g.Seen) != 3 || len(g.Vectors) != 19 || len(g.Fit) < 1000 || len(g.Resized) != 3 {
		t.Fatalf("a bad golden.json: %v", err)
	}
	return g
}

// pictures gives what tools/muse_vision_fixtures.py paints, and puts their ids in place of the pads, 3 and 4.
func (g *musePicturesGolden) pictures() (all []*picture, seen pictures, ids []int) {
	seen, ids = pictures{}, slices.Clone(g.IDs)
	at := 0
	for _, x := range g.Seen {
		rows, cols := int(x[1].(float64)), int(x[2].(float64))
		p := museLens.frames(paint(28*rows, 28*cols), nil, rows, cols)
		if x[0] == "video" {
			p = museFilm.frames(paint(56*rows, 56*cols), paintFrame(56*rows, 56*cols, 1), rows, cols)
		}
		all, seen[p.id] = append(all, p), p
		at += slices.IndexFunc(ids[at:], func(id int) bool { return id == 3 || id == 4 })
		for i := range rows * cols {
			ids[at] = p.id + i
			at++
		}
	}
	return all, seen, ids
}

func TestMuseFit(t *testing.T) {
	for _, x := range readMusePictures(t).Fit {
		if rows, cols := fitMuse(x[0], x[1], x[2], x[3]); rows != x[4] || cols != x[5] {
			t.Errorf("%dx%d in tokens of %d, at most %d: %dx%d, want %dx%d", x[0], x[1], x[2], x[3], rows, cols, x[4], x[5])
		}
	}
	r := rand.New(rand.NewPCG(1, 1))
	for range 200_000 {
		h, w, most := 1+r.IntN(6000), 1+r.IntN(6000), 1+r.IntN(4096)
		if r.IntN(4) == 0 {
			h = 1 + r.IntN(30)
		}
		if rows, cols := fitMuse(h, w, 28, most); rows < 1 || cols < 1 || rows*cols > most {
			t.Fatalf("%dx%d, at most %d: %dx%d", h, w, most, rows, cols)
		}
	}
}

func TestLanczos(t *testing.T) {
	for name, want := range readMusePictures(t).Resized {
		var h, w, toH, toW, off int
		fmt.Sscan(name, &h, &w, &toH, &toW)
		got := resize(paint(h, w), w, h, toW, toH, lanczos)
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		for i, v := range want {
			d := max(int(got[i])-v, v-int(got[i]))
			if d > 1 {
				t.Fatalf("%s: value %d is %d, want %d", name, i, got[i], v)
			}
			off += d
		}
		if off*50 > len(want) {
			t.Errorf("%s: %d of %d values are off by one", name, off, len(want))
		}
	}
}

// TestMusePicturePrompt holds a chat's pictures and videos to the marks that the reference leaves around them.
func TestMusePicturePrompt(t *testing.T) {
	k := mustMuseTokenizer(t, museText)
	data, err := os.ReadFile(filepath.Join(museText, "golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Seen []struct {
			Chat json.RawMessage
			IDs  []int
		}
	}
	if err := json.Unmarshal(data, &g); err != nil || len(g.Seen) != 3 {
		t.Fatalf("%d chats with pictures: %v", len(g.Seen), err)
	}
	m := image.NewGray(image.Rect(0, 0, 28, 28))
	fill := []string{"PICTURE", dataURL(t, m)}
	for i := range 2 {
		m.Pix[0] = uint8(i + 1)
		fill = append(fill, fmt.Sprint("FRAME", i), dataURL(t, m))
	}
	for i, x := range g.Seen {
		c := chat{eyes: museEyes(1 << 21)}
		if err := json.Unmarshal([]byte(strings.NewReplacer(fill...).Replace(string(x.Chat))), &c); err != nil {
			t.Fatal(err)
		}
		ids, _, err := k.musePrompt(&c, "2026-12-24")
		if err != nil {
			t.Fatal(err)
		}
		films := 0
		for j, id := range ids {
			if p, _ := c.pictures.of(id); p != nil {
				ids[j] = k.special["<|patch|>"]
				if p.second != nil {
					ids[j] = k.special["<|video|>"]
					films++
				}
			}
		}
		if !slices.Equal(ids, x.IDs) {
			t.Errorf("chat %d:\n got %v\nwant %v", i, ids, x.IDs)
		}
		if films != strings.Count(string(x.Chat), `"video"`) { // a video names itself twice, and has two pairs
			t.Errorf("chat %d has %d pairs of frames", i, films)
		}
		c.eyes = nil
		if _, _, err := k.musePrompt(&c, "2026-12-24"); err == nil {
			t.Errorf("chat %d: pictures without eyes", i)
		}
	}
	c := chat{eyes: museEyes(1 << 21)}
	if err := json.Unmarshal([]byte(`{"messages":[{"role":"system","content":[{"type":"image_url","image_url":"`+fill[1]+`"}]}]}`), &c); err != nil {
		t.Fatal(err)
	}
	if _, _, err := k.musePrompt(&c, "2026-12-24"); err == nil {
		t.Error("the system's instructions had a picture")
	}
}

// TestMuseWindows checks that every patch is in one window, and that every token has its own patches.
func TestMuseWindows(t *testing.T) {
	for _, p := range []*picture{museLens.frames(nil, nil, 3, 5), museLens.frames(nil, nil, 2, 2), museFilm.frames(nil, nil, 2, 3)} {
		rows, cols := p.rows*p.lens.token, p.cols*p.lens.token
		order, ends := windows(rows, cols, 4)
		if want := (rows + 3) / 4 * ((cols + 3) / 4); len(ends) != want || ends[want-1] != p.patches() {
			t.Errorf("%dx%d patches: windows end at %v", rows, cols, ends)
		}
		from := 0
		for _, end := range ends {
			for _, x := range order[from:end] {
				if first := order[from]; x/cols/4 != first/cols/4 || x%cols/4 != first%cols/4 {
					t.Fatalf("%dx%d patches: %d and %d share a window", rows, cols, first, x)
				}
			}
			from = end
		}
		seen, each := map[int32]bool{}, p.lens.token*p.lens.token
		for i, at := range p.fold(order) {
			seen[at] = true
			row, col := order[at]/cols, order[at]%cols
			if token := row/p.lens.token*p.cols + col/p.lens.token; token != i/each {
				t.Fatalf("%dx%d patches: token %d has a patch of %d", rows, cols, i/each, token)
			}
		}
		if len(seen) != p.patches() {
			t.Errorf("%dx%d patches: the tokens have %d of them", rows, cols, len(seen))
		}
	}
}

func mustMuseVision(t *testing.T, m *muse) *museVision {
	t.Helper()
	v, err := loadMuseVision(musePictures, m.c)
	if err != nil || v == nil {
		t.Fatalf("no tower: %v", err)
	}
	return v
}

// TestMuseTower holds the tower's kernels to the reference: two images and two frames of a video.
func TestMuseTower(t *testing.T) {
	index := card(t)
	g := readMusePictures(t)
	m := mustLoadMuse(t, musePictures)
	v := mustMuseVision(t, m)
	a := mustMuseCards(t, m, []int{index}, []int{2}, 64, 64, 32, true)
	direct := func(f func() error) error { return a.parts[0].d.Do(f) }

	// The weights, as the card unpacks them.
	if err := a.see(v, 60); err != nil {
		t.Fatal(err)
	}
	for name, x := range map[string]struct {
		m *fineMat
		p *packedMat
	}{"int4": {&v.blocks[1].up, &a.tower.blocks[1].up}, "int8": {&v.blocks[1].down, &a.tower.blocks[1].down}} {
		got := make([]uint16, x.m.rows*x.m.cols)
		err := direct(func() error {
			a.tower.unpack(x.p)
			if err := a.tower.g.s.Sync(); err != nil {
				return err
			}
			return cuda.Download(got, a.tower.open)
		})
		if err != nil {
			t.Fatal(err)
		}
		row := make([]float32, x.m.cols)
		for i := range x.m.rows {
			x.m.row(i, row)
			for j, want := range row {
				if got[i*x.m.cols+j] != toF16(want) {
					t.Fatalf("%s: weight %d of row %d is %v, want %v", name, j, i, fromF16(got[i*x.m.cols+j]), want)
				}
			}
		}
	}

	see := func() (worst float64) {
		all, _, _ := g.pictures()
		at := 0
		for _, p := range all {
			if err := a.tower.see(p, direct); err != nil {
				t.Fatal(err)
			}
			for i := range p.rows * p.cols {
				for j, want := range g.Vectors[at] {
					worst = max(worst, math.Abs(float64(p.vectors[i*m.c.Hidden+j]-want)))
				}
				at++
			}
		}
		return worst
	}
	worst := see()
	t.Logf("largest difference of a vector's value %.3g", worst)
	if !(worst < 0.01) {
		t.Errorf("vectors differ by up to %v", worst)
	}
	// Each of these mistakes would show.
	c := v.c.Tower
	for what, spoil := range map[string]func() func(){
		"windows everywhere": func() func() { b := &a.tower.blocks[3]; b.window = true; return func() { b.window = false } },
		"no window":          func() func() { b := &a.tower.blocks[1]; b.window = false; return func() { b.window = true } },
		"another turn":       func() func() { c.Rope.Theta = 9000; return func() { c.Rope.Theta = 10000 } },
		"the two frames' weights swapped": func() func() {
			f := &a.tower.frames
			f[0], f[1] = f[1], f[0]
			return func() { f[0], f[1] = f[1], f[0] }
		},
	} {
		undo := spoil()
		if bad := see(); bad < 5*worst {
			t.Errorf("%s: vectors differ by only %v", what, bad)
		}
		undo()
	}
	if err := a.see(v, 59); err != nil {
		t.Fatal(err)
	}
	all, _, _ := g.pictures()
	if err := a.tower.see(all[0], direct); err == nil {
		t.Error("a picture larger than the room was taken")
	}
}

// TestMuseSees holds what the model makes of a text with pictures to the reference, and expects the same bits however it is read.
func TestMuseSees(t *testing.T) {
	index := card(t)
	g := readMusePictures(t)
	m := mustLoadMuse(t, musePictures)
	v := mustMuseVision(t, m)
	open := func(rows int, exact bool) *museSeq {
		a := mustMuseCards(t, m, []int{index, index}, []int{1, 1}, 64, 64, rows, exact)
		if err := a.see(v, 60); err != nil {
			t.Fatal(err)
		}
		q := must(a.open())(t)
		q.placeAll()
		return q
	}
	q := open(1, true)
	_, seen, ids := g.pictures()
	if _, err := q.step(ids[3], true); err == nil {
		t.Error("a token of a picture that it wasn't shown was taken")
	}
	q.show(seen)
	var worst float64
	for i, id := range ids {
		for j, v := range must(q.step(id, true))(t) {
			worst = max(worst, math.Abs(float64(v)-float64(g.Logits[i][j])))
		}
	}
	next := []int{argmax(q.logits)}
	for len(next) < len(g.Next) {
		next = append(next, argmax(must(q.step(next[len(next)-1], true))(t)))
	}
	t.Logf("largest logit difference %.3g", worst)
	if !(worst < 0.01) || !slices.Equal(next, g.Next) {
		t.Errorf("logits differ by up to %v, and it made %v, want %v", worst, next, g.Next)
	}
	one, many := open(1, false), open(32, false)
	for _, q := range []*museSeq{one, many} {
		_, seen, _ := g.pictures()
		q.show(seen)
	}
	for at := 0; at < len(ids); {
		n := min(17, len(ids)-at)
		want := slices.Clone(must(fed(one.feed(t.Context(), ids[at:at+n], true)))(t))
		if got := must(fed(many.feed(t.Context(), ids[at:at+n], true)))(t); !slices.Equal(got, want) {
			t.Errorf("a batch from token %d changes the logits", at)
		}
		at += n
	}
}
