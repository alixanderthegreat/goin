package main

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// scenesGolden is what tools/omni_eyes_fixtures.py writes.
type scenesGolden struct {
	Sizes, Frames [][]int
	Nearest       []uint32
	Names         []string
	Shapes        [][]int
	Pictures      []struct {
		W, H, Tokens int
		At           []int
		Want         [][]float32
	}
}

func readScenes(t *testing.T) (g scenesGolden) {
	t.Helper()
	data, err := os.ReadFile("testdata/scenes.json")
	if err == nil {
		err = json.Unmarshal(data, &g)
	}
	if err != nil {
		t.Fatal(err)
	}
	return g
}

var testMarks = marks{1, 2, 3, 4, 5}

// walk gives the spots of ids, as the reference's checksum has them: all times, then the rows and the columns.
func walk(t *testing.T, ids []int, seen pictures) (sum uint32, last spot) {
	t.Helper()
	var all [3][]string
	last = noSpot
	for _, id := range ids {
		if p, _ := seen.of(id); p != nil && p.vectors == nil {
			p.vectors = make([]float32, p.cols)
		}
		var err error
		if last, err = seen.next(last, id, &config{Vocab: 100, Hidden: 1}); err != nil {
			t.Fatal(err)
		}
		for i := range all {
			all[i] = append(all[i], fmt.Sprint(last[i]))
		}
	}
	return crc32.ChecksumIEEE([]byte(strings.Join(slices.Concat(all[:]...), " "))), last
}

func tokensOf(p *picture) (ids []int) {
	for i := range p.cols {
		ids = append(ids, p.id+i)
	}
	return ids
}

func TestScenes(t *testing.T) {
	golden := readScenes(t)
	if len(golden.Sizes) < 200 || len(golden.Frames) != 3 || len(golden.Nearest) < 100 {
		t.Fatal("too few cases")
	}
	text := []int{7, 7, 7, 7, 7}
	sliced := 0
	for _, x := range golden.Sizes {
		w, h := x[0], x[1]
		p := newScene(make([]uint8, 3*w*h), w, h, mostSlices, testMarks)
		first, last := p.scene.views[0], p.scene.views[len(p.scene.views)-1]
		sum, end := walk(t, slices.Concat(text, tokensOf(p), text[:3]), pictures{p.id: p})
		got := []int{w, h, p.cols, 4 * first.rows, 4 * first.cols, 4 * last.rows, 4 * last.cols, len(p.scene.views), int(end[0]), int(sum)}
		if !slices.Equal(got, x) {
			t.Errorf("got %v, want %v", got, x)
		}
		if first.patches() > mostScene || last.patches() > mostScene {
			t.Errorf("%dx%d has too many patches", w, h)
		}
		sliced += btoi(len(p.scene.views) > 1)
	}
	if sliced < 50 {
		t.Errorf("only %d were sliced", sliced)
	}
	for _, x := range golden.Frames {
		p := newScene(make([]uint8, 3*x[0]*x[1]), x[0], x[1], 1, testMarks)
		next := p.follow()
		if p.id == next.id {
			t.Error("a frame that follows has the same tokens as one that doesn't")
		}
		line := []int{testMarks.line}
		sum, _ := walk(t, slices.Concat(text, tokensOf(p), line, tokensOf(next), line, tokensOf(next), line, text[:1]), pictures{p.id: p, next.id: next})
		if int(sum) != x[2] {
			t.Errorf("frames of %dx%d are elsewhere", x[0], x[1])
		}
	}
	for i, want := range golden.Nearest {
		var all []string
		for j := range 4 * (i + 1) {
			all = append(all, fmt.Sprint(nearest(j, 4*(i+1))))
		}
		if crc32.ChecksumIEEE([]byte(strings.Join(all, " "))) != want {
			t.Errorf("%d patches on a line have other places", 4*(i+1))
		}
	}
}

func TestSceneFill(t *testing.T) {
	p := newScene(make([]uint8, 3*700*500), 700, 500, mostSlices, testMarks)
	n := 0
	for _, x := range p.scene.tokens {
		n += btoi(x.word < 0)
	}
	views := make([]float32, 2*n)
	for i := range views {
		views[i] = float32(1000 + i)
	}
	word := func(id int, x []float32) { x[0], x[1] = float32(id), -float32(id) }
	if err := p.scene.fill(p, views, word); err != nil {
		t.Fatal(err)
	}
	at := 0
	for i, x := range p.scene.tokens {
		want := []float32{float32(x.word), -float32(x.word)}
		if x.word < 0 {
			want, at = views[2*at:][:2], at+1
		}
		if !slices.Equal(p.vectors[2*i:][:2], want) {
			t.Fatalf("token %d has %v, want %v", i, p.vectors[2*i:][:2], want)
		}
	}
	if p.scene.fill(p, views[1:], word) == nil {
		t.Error("took the wrong number of values")
	}
}

// drawing is the picture of tools/omni_eyes_fixtures.py.
func drawing(w, h int) string {
	m := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			copy(m.Pix[m.PixOffset(x, y):], []uint8{uint8(x*3 + y), uint8(x * y / 7), uint8(255 * ((x/20 + y/30) % 2)), 255})
		}
	}
	var file bytes.Buffer
	png.Encode(&file, m)
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(file.Bytes())
}

func TestOmniEyesGPU(t *testing.T) {
	g := openBoard(t, card(t))
	golden := readScenes(t)
	f := formulas{dtype: "F16"}
	for i, name := range golden.Names {
		f.add(i, name, golden.Shapes[i])
	}
	dir := t.TempDir()
	f.write(t, filepath.Join(dir, "model.safetensors"))
	write(t, filepath.Join(dir, "config.json"), []byte(`{"downsample_mode":"16x","mrope_mode":"canvas","vision_config":{"hidden_act":"gelu_pytorch_tanh","hidden_size":144,`+
		`"image_size":980,"insert_layer_id":1,"intermediate_size":208,"layer_norm_eps":1e-6,"num_attention_heads":2,"num_hidden_layers":3,"patch_size":14}}`))
	e, err := loadOmniEyes(dir, g, 48, func(id int, x []float32) { x[0] = float32(id) })
	if err != nil || e == nil {
		t.Fatal(e, err)
	}
	for _, x := range golden.Pictures {
		p, err := omniSenses{sees: true, marks: testMarks}.picture(drawing(x.W, x.H))
		if err != nil {
			t.Fatal(err)
		}
		if err := e.see(p, g.d.Do); err != nil {
			t.Fatal(err)
		}
		got := seenOf(p, 48)
		if len(got) != 48*x.Tokens {
			t.Fatalf("%dx%d: %d values, want %d tokens", x.W, x.H, len(got), x.Tokens)
		}
		worst := 0.0
		for i, at := range x.At {
			for j, want := range x.Want[i] {
				worst = max(worst, math.Abs(float64(got[at*48+4*j]-want)))
			}
		}
		t.Logf("%dx%d: %d tokens, largest difference %.3g", x.W, x.H, x.Tokens, worst)
		if !(worst < 0.01) {
			t.Errorf("%dx%d: the vectors differ by up to %v", x.W, x.H, worst)
		}
	}
}

// seenOf gives the vectors of a scene's tokens that aren't marks.
func seenOf(p *picture, n int) (x []float32) {
	for i, token := range p.scene.tokens {
		if token.word < 0 {
			x = append(x, p.vectors[i*n:][:n]...)
		}
	}
	return x
}

// TestOmniEyesReal compares the real eyes with the reference. GOIN_TEST_OMNI is the checkpoint, and GOIN_TEST_EYES a picture: a .png,
// next to the .f32 that tools/omni_eyes_fixtures.py makes of it.
func TestOmniEyesReal(t *testing.T) {
	path := os.Getenv("GOIN_TEST_EYES")
	if path == "" {
		t.Skip("GOIN_TEST_EYES names no picture")
	}
	const n = 2048
	g := openBoard(t, card(t))
	e, err := loadOmniEyes(os.Getenv("GOIN_TEST_OMNI"), g, n, func(int, []float32) {})
	if err != nil || e == nil {
		t.Fatal(e, err)
	}
	file, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	p, err := omniSenses{sees: true}.picture("data:image/png;base64," + base64.StdEncoding.EncodeToString(file))
	if err != nil {
		t.Fatal(err)
	}
	if err := e.see(p, g.d.Do); err != nil {
		t.Fatal(err)
	}
	got := seenOf(p, n)
	want, err := os.ReadFile(strings.TrimSuffix(path, ".png") + ".f32")
	if err != nil || len(want) != 4*len(got) {
		t.Fatalf("%d bytes for %d values: %v", len(want), len(got), err)
	}
	worst := 1.0
	for i := 0; i < len(got); i += n {
		var ab, aa, bb float64
		for j := range n {
			a, b := float64(got[i+j]), float64(math.Float32frombits(binary.LittleEndian.Uint32(want[4*(i+j):])))
			ab, aa, bb = ab+a*b, aa+a*a, bb+b*b
		}
		worst = min(worst, ab/math.Sqrt(aa*bb))
	}
	t.Logf("%d tokens of %d views: the furthest vector has a cosine of %.7f", len(got)/n, len(p.scene.views), worst)
	if !(worst > 0.999) {
		t.Error("the vectors are too far from the reference's")
	}
}

// TestScenePrompt puts pictures and a video in a chat.
func TestScenePrompt(t *testing.T) {
	k := mustOmniTokenizer(t, omniTextDir)
	senses := omniSenses{sees: true, marks: k.sceneMarks()}
	c := &chat{eyes: senses, Messages: []message{{Role: "user", Content: json.RawMessage(`[{"type":"image_url","image_url":{"url":"` + drawing(700, 500) +
		`"}},{"type":"text","text":"and"},{"type":"image_url","image_url":{"url":"` + drawing(100, 100) + `"}}]`)},
		{Role: "user", Content: json.RawMessage(`[{"type":"video","video":["` + drawing(64, 64) + `","` + drawing(64, 60) + `"],"fps":1},{"type":"text","text":"Well?"}]`)}}}
	ids, _, err := k.omniPrompt(c)
	if err != nil || len(c.pictures) != 4 {
		t.Fatal(len(c.pictures), err)
	}
	// The same with the marks for all that is seen.
	var got []int
	for _, id := range ids {
		if p, at := c.pictures.of(id); p == nil {
			got = append(got, id)
		} else if word := p.scene.tokens[at].word; word >= 0 {
			got = append(got, word)
		}
	}
	slice := sliceOpen + sliceClose
	want := k.markup(nil, imStart+"user\n"+numberOpen+"0"+numberClose+sceneOpen+sceneClose+slice+slice+"\nand\n"+numberOpen+"1"+numberClose+
		sceneOpen+sceneClose+imEnd+"\n"+imStart+"user\n"+sceneOpen+sceneClose+"\n"+sceneOpen+sceneClose+"\nWell?"+imEnd+"\n"+
		imStart+"assistant\n"+thinkOpen+"\n\n"+thinkClose+"\n\n")
	if !slices.Equal(got, want) {
		t.Errorf("got %v\nwant %v", got, want)
	}
	for _, role := range []string{"system", "assistant", "tool"} {
		c.Messages = []message{{Role: role, Content: c.Messages[0].Content}}
		if _, _, err := k.omniPrompt(c); err == nil {
			t.Errorf("took a picture from the %s", role)
		}
	}
}
