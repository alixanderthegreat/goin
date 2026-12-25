package main

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

type videoGolden struct {
	golden
	Vectors [][]float32 `json:"vectors"`
	Patches [][]int     `json:"patches"`
	Fit     [][5]int    `json:"fit"`
	Times   []struct {
		Frames int      `json:"frames"`
		Rate   float64  `json:"fps"`
		Text   []string `json:"text"`
	} `json:"times"`
}

func readVideoGolden(t *testing.T) (g videoGolden) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "video", "golden.json"))
	if err == nil {
		err = json.Unmarshal(data, &g)
	}
	if err != nil || len(g.Next) != 12 || len(g.Vectors) != 16 || len(g.Patches) != 48 || len(g.Fit) == 0 || len(g.Times) == 0 {
		t.Fatalf("a bad golden.json: %v", err)
	}
	return g
}

// paintFrame makes the i-th frame of the video that tools/fixtures.py does.
func paintFrame(h, w, i int) []uint8 {
	rgb := paint(h, w)
	for j := range rgb {
		rgb[j] += uint8(i * (j/3/w + 60))
	}
	return rgb
}

// seen gives the golden video's pictures and the image after it, and puts their ids in place of the pads.
func (g *videoGolden) seen(c *config) (all pictures, ids []int) {
	frame := func(i int) []uint8 { return paintFrame(64, 96, i) }
	all, ids = pictures{}, slices.Clone(g.IDs)
	at := 0
	for _, x := range []struct {
		p   *picture
		pad int
	}{{newFrames(frame(0), frame(1), 2, 3), c.framePad}, {newFrames(frame(2), frame(2), 2, 3), c.framePad}, {newPicture(paint(128, 32), 4, 1), c.pad}} {
		all[x.p.id] = x.p
		at += slices.Index(ids[at:], x.pad)
		for i := range x.p.rows * x.p.cols {
			ids[at] = x.p.id + i
			at++
		}
	}
	return all, ids
}

// TestGoldenVideo holds the text model to the reference around a video and an image, whose vectors are given.
func TestGoldenVideo(t *testing.T) {
	g := readVideoGolden(t)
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

	// The n-gram table knows a video's tokens as others than an image's.
	m = mustLoad(t, filepath.Join("testdata", "pictures"))
	m.pictures, m.c.framePad = all, m.c.pad
	if worst, _ := compare(t, m, g.golden); worst <= tolerance {
		t.Errorf("with an image's token for a video the logits differ by only %v", worst)
	}
}

func TestVideoPatches(t *testing.T) {
	const plane = patchSide * patchSide
	for pair, frames := range [][2]int{{0, 1}, {2, 2}} {
		p := newFrames(paintFrame(64, 96, frames[0]), paintFrame(64, 96, frames[1]), 2, 3)
		got := [2][]float32{p.values(p.rgb), p.values(p.second)}
		for i, row := range readVideoGolden(t).Patches[pair*24:][:24] {
			for j, want := range row {
				if v := got[j/plane%2][i*patchValues+j/(2*plane)*plane+j%plane]; v != (float32(want)-127.5)/127.5 {
					t.Fatalf("frames %v, patch %d, value %d: %v, want %d", frames, i, j, v, want)
				}
			}
		}
	}
}

func TestFitVideo(t *testing.T) {
	for _, x := range readVideoGolden(t).Fit {
		n, h, w := x[0], x[1], x[2]
		if rows, cols := fitVideo(n, h, w, mostPixels); rows*tokenLine != x[3] || cols*tokenLine != x[4] {
			t.Errorf("%d frames of %dx%d: %dx%d, want %dx%d", n, h, w, rows*tokenLine, cols*tokenLine, x[3], x[4])
		}
		if rows, cols := fitVideo(n, h, w, 1<<18); rows*cols*tokenPixels > 1<<18 || rows < 1 || cols < 1 {
			t.Errorf("%d frames of %dx%d: %d by %d tokens in a picture, more than there is room for", n, h, w, rows, cols)
		}
	}
}

// flat is a frame of one color.
func flat(t *testing.T, w, h int, y uint8) string {
	m := image.NewGray(image.Rect(0, 0, w, h))
	for i := range m.Pix {
		m.Pix[i] = y
	}
	return dataURL(t, m)
}

func quoted(urls []string) string {
	b, _ := json.Marshal(urls)
	return string(b)
}

// TestVideoPrompt holds the times to the reference, and the marks to what its Qwen3VLProcessor makes of them.
func TestVideoPrompt(t *testing.T) {
	k := mustTokenizer(t, filepath.Join("testdata", "text"))
	for _, x := range readVideoGolden(t).Times {
		var urls []string
		for i := range x.Frames {
			urls = append(urls, flat(t, 64, 32, uint8(5*i)))
		}
		c := &chat{eyes: qwenEyes(1 << 18)}
		body := `{"messages":[{"role":"user","content":[{"type":"text","text":"a "},{"type":"video","video":` + quoted(urls) +
			`,"fps":` + strconv.FormatFloat(x.Rate, 'g', -1, 64) + `},{"type":"text","text":" b"}]}]}`
		if err := json.Unmarshal([]byte(body), c); err != nil {
			t.Fatal(err)
		}
		ids, _, err := k.prompt(c)
		if err != nil {
			t.Fatal(err)
		}
		var got, want strings.Builder
		var last *picture
		for _, id := range ids {
			if p, at := c.pictures.of(id); p == nil {
				if name, ok := k.names[id]; ok {
					got.WriteString(name)
				} else {
					got.WriteString(k.piece(id))
				}
			} else if at == 0 {
				got.WriteString("V")
				last = p
			}
		}
		want.WriteString(imStart + "user\na ")
		for _, time := range x.Text {
			want.WriteString(time + seeOpen + "V" + seeClose)
		}
		want.WriteString(" b" + imEnd)
		if !strings.Contains(got.String(), want.String()) {
			t.Errorf("%d frames at %v a second: the prompt is %q, want it to have %q", x.Frames, x.Rate, got.String(), want.String())
		}
		if pairs := (x.Frames + 1) / 2; len(c.pictures) != pairs || last.second[0] != uint8(5*(x.Frames-1)) {
			t.Errorf("%d frames: %d pictures, and the last frame is %d", x.Frames, len(c.pictures), last.second[0])
		}
	}
}

func TestReadVideo(t *testing.T) {
	a, b, c := flat(t, 320, 256, 0), flat(t, 320, 256, 100), flat(t, 320, 288, 0)
	v, err := readVideo([]string{a, b, b, a, a}, 2, 1<<21)
	if err != nil {
		t.Fatal(err)
	}
	if len(v.pairs) != 3 || !slices.Equal(v.times, []float64{0.25, 1.25, 2}) {
		t.Fatalf("%d pairs at %v", len(v.pairs), v.times)
	}
	for _, p := range v.pairs {
		if p.rows != 8 || p.cols != 10 || p.id < firstFrames || p.id+p.rows*p.cols <= p.id {
			t.Errorf("%d by %d tokens from %d on", p.rows, p.cols, p.id)
		}
	}
	image, err := readPicture(a, 1<<21)
	if err != nil {
		t.Fatal(err)
	}
	again, _ := readVideo([]string{a, b}, 7, 1<<21)
	if again.pairs[0].id != v.pairs[0].id || v.pairs[1].id == v.pairs[0].id || image.id >= firstFrames || image.id == v.pairs[2].id {
		t.Error("the same frames have other ids, or others the same")
	}
	many := slices.Repeat([]string{a}, mostFrames+1)
	for name, x := range map[string]struct {
		urls []string
		rate float64
	}{
		"none": {nil, 2}, "one": {[]string{a}, 2}, "too many": {many, 2}, "other sizes": {[]string{a, c}, 2}, "no frame": {[]string{a, ""}, 2},
		"no time": {[]string{a, b}, 0}, "back": {[]string{a, b}, -1}, "no number": {[]string{a, b}, math.NaN()}, "endless": {[]string{a, b}, math.Inf(1)},
	} {
		if _, err := readVideo(x.urls, x.rate, 1<<21); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestServeVideo(t *testing.T) {
	h, e, s, out := testServer(t, "</think>x<|im_end|>")
	ask := func(part string) (int, string) {
		return post(t, h, `{"messages":[{"role":"user","content":[`+part+`,{"type":"text","text":"what happens?"}]}]}`)
	}
	two := quoted([]string{flat(t, 320, 256, 0), flat(t, 320, 256, 9)})
	if status, body := ask(`{"type":"video","video":` + two + `}`); status != 400 || !strings.Contains(body, "no pictures") {
		t.Errorf("without a tower: status %d: %s", status, body)
	}
	s.eyes = qwenEyes(1 << 18)
	if status, body := ask(`{"type":"video","video":` + two + `,"fps":null}`); status != 200 || len(e.shown) != 1 {
		t.Errorf("status %d, %d pictures: %s", status, len(e.shown), body)
	}
	for part, want := range map[string]string{
		`{"type":"video","video":"https://example.com/a.mp4"}`:                  "list of data: URLs",
		`{"type":"video","video":["https://example.com/a.png","b"]}`:            "frame 0",
		`{"type":"video","video":` + two + `,"fps":"fast"}`:                     "fps",
		`{"type":"video","video":` + two + `,"fps":[2]}`:                        "fps",
		`{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}`: "isn't supported",
	} {
		if status, body := ask(part); status != 400 || !strings.Contains(body, want) {
			t.Errorf("%s: status %d: %s", part[:40], status, body)
		}
	}
	if strings.Contains(out.String(), "base64") {
		t.Error("the log has a frame")
	}
}

// TestTowerVideo holds the tower on a card to the reference, for a video whose frames differ and the image after it.
func TestTowerVideo(t *testing.T) {
	index := card(t)
	g := readVideoGolden(t)
	m := mustLoad(t, filepath.Join("testdata", "pictures"))
	all, ids := g.seen(m.c)
	// The text model is too narrow for the card, so the tower borrows one that isn't.
	q := mustGPUs(t, mustLoad(t, makeModel(t, 0)), []int{index}, []int{5}, 64, true, 0, false)
	q.parts[0].m.vision = m.vision
	if err := q.see(1 << 16); err != nil {
		t.Fatal(err)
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
