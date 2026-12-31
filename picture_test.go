package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/alixanderthegreat/goin/cuda"
)

type pictureGolden struct {
	golden
	Pictures [][2]int         `json:"pictures"`
	Vectors  [][]float32      `json:"vectors"`
	Patches  [][]int          `json:"patches"`
	Fit      [][5]int         `json:"fit"`
	Resized  map[string][]int `json:"resized"`
}

func readPictures(t *testing.T) (g pictureGolden) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "pictures", "golden.json"))
	if err == nil {
		err = json.Unmarshal(data, &g)
	}
	if err != nil || len(g.Pictures) != 2 || len(g.Next) != 12 || len(g.Fit) == 0 || len(g.Resized) == 0 {
		t.Fatalf("a bad golden.json: %v", err)
	}
	return g
}

// paint makes the picture that tools/fixtures.py does.
func paint(h, w int) []uint8 {
	rgb := make([]uint8, 3*h*w)
	for i := range rgb {
		y, x, c := i/3/w, i/3%w, i%3
		rgb[i] = uint8(x*x/7 + x*y/5 + 3*y*c + 40*c)
	}
	return rgb
}

// seen gives the golden pictures, and puts their ids in place of the pads.
func (g *pictureGolden) seen(c *config) (all pictures, ids []int) {
	all, ids = pictures{}, slices.Clone(g.IDs)
	at := 0
	for _, size := range g.Pictures {
		p := newPicture(paint(32*size[0], 32*size[1]), size[0], size[1])
		all[p.id] = p
		at += slices.Index(ids[at:], c.pad)
		for i := range p.rows * p.cols {
			ids[at] = p.id + i
			at++
		}
	}
	return all, ids
}

// TestGoldenPictures holds the text model to the reference around two pictures, whose vectors are given.
func TestGoldenPictures(t *testing.T) {
	g := readPictures(t)
	m := mustLoad(t, filepath.Join("testdata", "pictures"))
	all, ids := g.seen(m.c)
	at := 0
	for _, id := range ids {
		if p, i := all.of(id); p != nil {
			if p.vectors == nil {
				p.vectors = make([]float32, p.rows*p.cols*m.c.Hidden)
			}
			copy(p.vectors[i*m.c.Hidden:], g.Vectors[at])
			at++
		}
	}
	if at != len(g.Vectors) {
		t.Fatalf("%d vectors, want %d", at, len(g.Vectors))
	}
	g.IDs, m.pictures = ids, all
	checkGolden(t, m, g.golden)

	// Were the rows and columns of no account, it would fail.
	m = mustLoad(t, filepath.Join("testdata", "pictures"))
	m.pictures, m.c.Rope.Section = all, [3]int{}
	if worst, _ := compare(t, m, g.golden); worst <= tolerance {
		t.Errorf("without rows and columns the logits differ by only %v", worst)
	}
}

func TestFit(t *testing.T) {
	for _, x := range readPictures(t).Fit {
		if rows, cols := fit(x[0], x[1], x[4]); 32*rows != x[2] || 32*cols != x[3] {
			t.Errorf("%dx%d within %d: %dx%d, want %dx%d", x[0], x[1], x[4], 32*rows, 32*cols, x[2], x[3])
		}
	}
	for range 200_000 {
		w := 1 + rand.IntN(20_000)
		h := (w+199)/200 + rand.IntN(min(5000, 199*w))
		for _, most := range []int{1 << 18, 1 << 21, mostPixels} {
			if rows, cols := fit(h, w, most); rows < 1 || cols < 1 || rows*cols*tokenPixels > most {
				t.Fatalf("%dx%d within %d: %d by %d tokens", h, w, most, rows, cols)
			}
		}
	}
}

func TestResize(t *testing.T) {
	for name, want := range readPictures(t).Resized {
		var h, w, toH, toW int
		fmt.Sscan(name, &h, &w, &toH, &toW)
		got, off := resize(paint(h, w), w, h, toW, toH, cubic), 0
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
		if off*50 > len(want) { // they round halves in other ways
			t.Errorf("%s: %d of %d values are off by one", name, off, len(want))
		}
	}
}

func TestPatches(t *testing.T) {
	p := newPicture(paint(128, 32), 4, 1)
	got := p.values(p.rgb)
	const plane = patchSide * patchSide
	for i, row := range readPictures(t).Patches {
		for j, want := range row { // of each color's two frames, which are the same
			at := i*patchValues + j/(2*plane)*plane + j%plane
			if got[at] != (float32(want)-127.5)/127.5 {
				t.Fatalf("patch %d, value %d: %v, want %d", i, j, got[at], want)
			}
		}
	}
}

func dataURL(t *testing.T, m image.Image) string {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, m); err != nil {
		t.Fatal(err)
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(b.Bytes())
}

func TestReadPicture(t *testing.T) {
	m := image.NewNRGBA(image.Rect(0, 0, 320, 256))
	for i := range 320 * 256 {
		m.SetNRGBA(i%320, i/320, color.NRGBA{200, 100, 0, uint8(255 * (i % 320 / 160))}) // its left half is clear
	}
	p, err := readPicture(dataURL(t, m), 1<<21)
	if err != nil {
		t.Fatal(err)
	}
	if p.rows != 8 || p.cols != 10 || !bytes.Equal(p.rgb[:3], []uint8{255, 255, 255}) || !bytes.Equal(p.rgb[len(p.rgb)-3:], []uint8{200, 100, 0}) {
		t.Errorf("%d by %d, from %v to %v", p.rows, p.cols, p.rgb[:3], p.rgb[len(p.rgb)-3:])
	}
	again, _ := readPicture(dataURL(t, m), 1<<21)
	m.SetNRGBA(319, 255, color.NRGBA{200, 100, 1, 255})
	other, _ := readPicture(dataURL(t, m), 1<<21)
	if again.id != p.id || other.id == p.id {
		t.Errorf("the ids are %d, %d for the same, and %d for another", p.id, again.id, other.id)
	}
	if got, at := (pictures{p.id: p}).of(p.id + 79); got != p || at != 79 {
		t.Errorf("the last token is %d of %v", at, got)
	}

	whole := dataURL(t, m)
	for name, url := range map[string]string{
		"elsewhere": "https://example.com/a.png", "no data": "", "not base64": "data:image/png;base64,??", "text": "data:text/plain,abc",
		"not a picture": "data:image/png;base64,aGVsbG8gd29ybGQ=", "cut short": whole[:len(whole)/8*4],
		"narrow": dataURL(t, image.NewGray(image.Rect(0, 0, 2010, 10))),
	} {
		if _, err := readPicture(url, 1<<21); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// TestPicturePrompt puts pictures in every place that a message has.
func TestPicturePrompt(t *testing.T) {
	k := mustTokenizer(t, filepath.Join("testdata", "text"))
	m := image.NewGray(image.Rect(0, 0, 256, 256))
	one := dataURL(t, m)
	m.Pix[0] = 9
	two := dataURL(t, m)
	ask := func(s string, e eyes) (*chat, []int, error) {
		c := &chat{eyes: e}
		s = strings.NewReplacer("ONE", `{"type":"image_url","image_url":{"url":"`+one+`"}}`, "TWO", `{"type":"image_url","image_url":"`+two+`"}`).Replace(s)
		if err := json.Unmarshal([]byte(`{"messages":[`+s+`]}`), c); err != nil {
			t.Fatal(err)
		}
		ids, _, err := k.prompt(c)
		return c, ids, err
	}
	const said = `{"role":"user","content":[{"type":"text","text":"a"},ONE,"b",TWO,ONE]},{"role":"assistant","content":[" x ",ONE," y "]},{"role":"assistant","content":[" ",ONE," z "]},{"role":"assistant","content":[" z ",ONE," "]},{"role":"tool","content":[TWO]}`
	c, ids, err := ask(said, qwenEyes(1<<21))
	if err != nil {
		t.Fatal(err)
	}
	if len(c.pictures) != 2 {
		t.Fatalf("%d different pictures, want 2", len(c.pictures))
	}
	var text strings.Builder
	for i := 0; i < len(ids); i++ {
		p, at := c.pictures.of(ids[i])
		if p == nil {
			if name, ok := k.names[ids[i]]; ok {
				text.WriteString(name)
			} else {
				text.WriteString(k.piece(ids[i]))
			}
			continue
		}
		for j := range 64 {
			if q, at := c.pictures.of(ids[i+j]); q != p || at != j {
				t.Fatalf("token %d is number %d of its picture, want %d", i+j, at, j)
			}
		}
		if at != 0 {
			t.Fatalf("a picture starts at its token %d", at)
		}
		i += 63
		text.WriteString(map[uint8]string{0: "ONE", 9: "TWO"}[p.rgb[0]])
	}
	see := func(s string) string { return seeOpen + s + seeClose }
	want := imStart + "user\na" + see("ONE") + "b" + see("TWO") + see("ONE") + imEnd + "\n" +
		imStart + "assistant\n" + thinkOpen + thinkClose + "x " + see("ONE") + " y" + imEnd + "\n" +
		imStart + "assistant\n" + thinkOpen + thinkClose + see("ONE") + " z" + imEnd + "\n" +
		imStart + "assistant\n" + thinkOpen + thinkClose + "z " + see("ONE") + imEnd + "\n" +
		imStart + "tool\n" + see("TWO") + "\n" + imEnd + "\n"
	if !strings.Contains(text.String(), want) {
		t.Errorf("the prompt is %q, want it to have %q", text.String(), want)
	}
	if _, _, err := ask(said, nil); err == nil {
		t.Error("a picture was taken where there can be none")
	}
}

// withPictures gives ids some made-up pictures of random vectors, at the places given.
func withPictures(c *config, ids []int, seed uint64, sizes map[int][2]int) (pictures, []int) {
	r := rand.New(rand.NewPCG(seed, 2))
	all, ids := pictures{}, slices.Clone(ids)
	for _, at := range slices.Sorted(maps.Keys(sizes)) {
		p := newPicture([]uint8{uint8(at), uint8(at >> 8)}, sizes[at][0], sizes[at][1])
		p.vectors = make([]float32, p.rows*p.cols*c.Hidden)
		for i := range p.vectors {
			p.vectors[i] = float32(r.NormFloat64() / 2)
		}
		all[p.id] = p
		for i := range p.rows * p.cols {
			ids[at+i] = p.id + i
		}
	}
	return all, ids
}

var somePictures = map[int][2]int{3: {2, 5}, 13: {1, 1}, 40: {7, 3}, 90: {3, 30}, 201: {12, 4}}

// TestPicturesGPU holds the cards to the CPU engine, and batches to single tokens, with pictures among the tokens.
func TestPicturesGPU(t *testing.T) {
	index := card(t)
	dir := makeModel(t, 1)
	cpu := mustLoad(t, dir)
	all, ids := withPictures(cpu.c, testIDs(cpu.c, 300, 5), 5, somePictures)
	exact := mustGPUs(t, mustLoad(t, dir), []int{index}, []int{5}, 640, true, 0, false)
	cpu.pictures = all
	exact.show(all)
	worst, wrong := gpuDiffers(t, exact, cpu, ids)
	t.Logf("largest difference from the CPU's logits %.3g", worst)
	if worst > 2e-3 || wrong > 0 {
		t.Errorf("the logits differ from the CPU's by %v, %d first choices do", worst, wrong)
	}

	cards, layers := []int{index, index}, []int{2, 3}
	one := mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false, 0, false)
	many := mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false, 100, false)
	for _, sizes := range [][]int{{300}, {7}, {2, 1, 64}, {5, 100}} {
		for _, q := range []*seq{one, many} {
			if err := q.reset(); err != nil {
				t.Fatal(err)
			}
			q.show(all)
		}
		for at, i := 0, 0; at < len(ids); i++ {
			n := min(sizes[i%len(sizes)], len(ids)-at)
			var want []float32
			for _, id := range ids[at : at+n] {
				want = must(one.step(id, true))(t)
			}
			if got := must(fed(many.feed(t.Context(), ids[at:at+n], true)))(t); !slices.Equal(got, want) {
				t.Fatalf("batches of %v: other logits after token %d", sizes, at+n)
			}
			at += n
		}
	}

	// A conversation that goes back to before a picture and gets another one there.
	k := talkOf(t, many, 640)
	k.show(all)
	if _, _, err := k.read(t.Context(), ids[:150], 85, 150); err != nil {
		t.Fatal(err)
	}
	another := maps.Clone(somePictures)
	delete(another, 90)
	another[91] = [2]int{4, 6}
	other, changed := withPictures(cpu.c, testIDs(cpu.c, 300, 5), 5, another)
	k.show(other)
	got, reused, err := k.read(t.Context(), changed[:200])
	if err != nil {
		t.Fatal(err)
	}
	if reused != 85 {
		t.Errorf("%d tokens reused, want 85", reused)
	}
	fresh := mustGPUs(t, mustLoad(t, dir), cards, layers, 640, false, 0, false)
	fresh.show(other)
	if want := must(fed(fresh.feed(t.Context(), changed[:200], true)))(t); !slices.Equal(got, want) {
		t.Error("other logits after going back to before a picture")
	}
}

// TestTower holds the tower on a card to the reference.
func TestTower(t *testing.T) {
	index := card(t)
	g := readPictures(t)
	m := mustLoad(t, filepath.Join("testdata", "pictures"))
	all, ids := g.seen(m.c)
	// The text model is too narrow for the card, so the tower borrows one that isn't.
	q := mustGPUs(t, mustLoad(t, makeModel(t, 0)), []int{index}, []int{5}, 64, true, 0, false)
	q.parts[0].m.vision = m.vision
	if err := q.see(1 << 16); err != nil {
		t.Fatal(err)
	}
	if err := q.see(1); err != nil {
		t.Fatal(err)
	}
	for _, p := range all {
		if err := q.tower.see(p, func(f func() error) error { return f() }); err == nil {
			t.Error("a picture larger than the room was taken")
		}
	}
	if err := q.see(1 << 16); err != nil {
		t.Fatal(err)
	}
	x, got := []float32{-9, -3, -1.5, -0.7, -0.1, 0, 0.2, 1, 2.5, 8}, make([]float32, 10)
	for exact := range 2 {
		err := q.on(0, func(g *gpu) error {
			g.s.Upload(q.tower.(*tower).x, x)
			g.gelu(q.tower.(*tower).x, len(x), exact)
			if err := g.s.Sync(); err != nil {
				return err
			}
			return cuda.Download(got, q.tower.(*tower).x)
		})
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range x {
			v := float64(v)
			want := v / 2 * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(v+0.044715*v*v*v)))
			if exact == 1 {
				want = v / 2 * math.Erfc(-v/math.Sqrt2)
			}
			if math.Abs(float64(got[i])-want) > 2e-6 {
				t.Errorf("GELU %d of %v is %v, want %v", exact, v, got[i], want)
			}
		}
	}

	q.show(all)
	if err := q.look(t.Context(), ids); err != nil {
		t.Fatal(err)
	}
	var worst float64
	at := 0
	for _, id := range ids {
		if p, i := all.of(id); p != nil {
			for j, want := range g.Vectors[at] {
				worst = max(worst, math.Abs(float64(p.vectors[i*len(g.Vectors[at])+j]-want)))
			}
			at++
		}
	}
	t.Logf("%d vectors, largest difference %.3g", at, worst)
	if !(worst < 0.0015) || at != len(g.Vectors) {
		t.Errorf("%d vectors differ by up to %v", at, worst)
	}
}
