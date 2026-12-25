package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"strconv"
	"sync"

	"github.com/alixanderthegreat/goin/cuda"
)

// museVisionConfig is the part of Muse Glimmer 1.5's config.json that sees pictures.
type museVisionConfig struct {
	Tower *struct {
		Hidden     int      `json:"hidden_size"`
		Inner      int      `json:"intermediate_size"`
		Layers     int      `json:"num_hidden_layers"`
		Heads      int      `json:"num_attention_heads"`
		LayerTypes []string `json:"layer_types"`
		Patch      int      `json:"patch_size"`
		Frames     int      `json:"patch_temporal"`
		Merge      int      `json:"merge_size"`
		Rows       int      `json:"pos_emb_height"`
		Cols       int      `json:"pos_emb_width"`
		Act        string   `json:"hidden_act"`
		Eps        float32  `json:"layer_norm_eps"`
		ByRow      bool     `json:"use_ij_pos_encoding"`
		Pool       int      `json:"video_compression_ratio"`
		Rope       struct {
			Theta float64 `json:"rope_theta"`
		} `json:"rope_parameters"`
	} `json:"vision_config"`
	Out    int    `json:"out_hidden_size"`
	Middle int    `json:"projector_hidden_size"`
	Act    string `json:"projector_hidden_act"`
}

const (
	museHeadDim    = 96   // values in a head: the attention kernel's HEAD
	museTokens     = 4096 // the most in a picture
	museFrame      = 256  // and in two frames of a video
	museFrames     = 600  // the most frames
	museWindowType = "window_attention"
)

// The patches of a video are averaged 2x2 before four of them make a token.
var museLens, museFilm = lens{patch: 14, token: 2, raster: true}, lens{patch: 14, token: 4, raster: true}

func (c *museVisionConfig) check() error {
	v := c.Tower
	for _, rule := range []struct {
		ok   bool
		what string
	}{
		{v.Layers > 0 && v.Layers < 1<<10 && len(v.LayerTypes) == v.Layers, "num_hidden_layers or layer_types"},
		{v.Inner > 0 && v.Inner < 1<<16, "intermediate_size"},
		{v.Heads > 0 && v.Heads < 1<<10 && v.Hidden == v.Heads*museHeadDim, "hidden_size that isn't 96 a head"},
		{v.Patch == museLens.patch && v.Frames == 2 && v.Merge == museLens.token, "patch_size, patch_temporal or merge_size"},
		{v.Rows > 0 && v.Rows < 1<<10 && v.Rows == v.Cols, "pos_emb_height or pos_emb_width"},
		{v.ByRow && v.Pool == 4, "use_ij_pos_encoding or video_compression_ratio, which aren't those of Muse Glimmer 1.5"},
		{v.Act == "gelu" && c.Act == "gelu", "hidden_act or projector_hidden_act"},
		{v.Eps > 0 && v.Rope.Theta > 0, "layer_norm_eps or rope_parameters"},
		{c.Out == 4*v.Hidden && c.Middle > 0 && c.Middle <= c.Out, "out_hidden_size or projector_hidden_size"},
	} {
		if !rule.ok {
			return errors.New("unsupported: vision_config: " + rule.what)
		}
	}
	for _, kind := range v.LayerTypes {
		if kind != museWindowType && kind != "full_attention" {
			return fmt.Errorf("unsupported: vision_config: layer type %q", kind)
		}
	}
	return nil
}

// museVision is the weights of the tower. Only a card runs it.
type museVision struct {
	c                   *museVisionConfig
	text                *museConfig
	patch, places       mat
	pre, post           affine
	blocks              []museVisionBlock
	first, second, last mat
}

type museVisionBlock struct {
	window                 bool
	norm1, norm2           affine
	q, k, v, o, up, down   fineMat
	bq, bk, bv, bo, bu, bd mat
}

// fineGroup is how many weights of the tower share a scale in Meta's INT4 checkpoint.
const fineGroup = 32

// fineMat is a matrix of the tower: int4 codes, which are code*scale + low, or int8 ones without a low, or as it is.
type fineMat struct {
	rows, cols         int
	codes, scales, low []byte
	plain              mat
}

func (l *loader) fine(name string, rows, cols int) fineMat {
	m := fineMat{rows: rows, cols: cols}
	part := func(suffix, dtype string, width int) []byte {
		t := l.find(name+suffix, rows, width)
		if t == nil {
			return nil
		}
		if t.dtype != dtype || len(t.data) != rows*width*map[string]int{"U8": 1, "I8": 1, "F16": 2}[dtype] {
			l.fail("%s: %s%s is %d bytes of %s, not %s", t.path, name, suffix, len(t.data), t.dtype, dtype)
			return nil
		}
		return t.data
	}
	coded := l.tensors[name+"_scale"] != nil
	if coded && cols%fineGroup != 0 {
		l.fail("%s: %s: %d columns are not a multiple of %d", l.dir, name, cols, fineGroup)
	}
	switch {
	case !coded:
		m.plain = l.view(name, rows, cols)
		return m
	case l.tensors[name+"_packed"] != nil:
		m.codes, m.low = part("_packed", "U8", cols/2), part("_min", "F16", cols/fineGroup)
	default:
		m.codes = part("", "I8", cols)
	}
	m.scales = part("_scale", "F16", cols/fineGroup)
	return m
}

// row gives a row's weights, which the reference rounds to bf16.
func (m *fineMat) row(i int, x []float32) {
	if m.codes == nil {
		m.plain.row(i, x)
		return
	}
	half := func(b []byte, j int) float32 {
		return fromF16(binary.LittleEndian.Uint16(b[2*(i*m.cols/fineGroup+j/fineGroup):]))
	}
	for j := range x {
		at := i*m.cols + j
		if m.low == nil {
			x[j] = roundBF16(float32(int8(m.codes[at])) * half(m.scales, j))
		} else {
			x[j] = roundBF16(float32(float64(m.codes[at/2]>>(at%2*4)&15)*float64(half(m.scales, j)) + float64(half(m.low, j))))
		}
	}
}

// loadMuseVision gives the tower of the checkpoint in dir, or nil if it has none.
func loadMuseVision(dir string, text *museConfig) (*museVision, error) {
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c := &museVisionConfig{}
	if err := json.Unmarshal(data, c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if c.Tower == nil {
		return nil, nil
	}
	if err := c.check(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	const at = "model.vision_tower."
	n, inner := c.Tower.Hidden, c.Tower.Inner
	norm := func(name string) affine {
		return affine{l.view(name+".weight", 1, n), l.view(name+".bias", 1, n)}
	}
	v := &museVision{c: c, text: text,
		patch:  l.view(at+"patch_embedder.patch_embedding.weight", n, 2*museLens.values()),
		places: l.view(at+"patch_embedder.position_embedding_table.weight", c.Tower.Rows*c.Tower.Cols, n),
		pre:    norm(at + "ln_pre"), post: norm(at + "ln_post"),
		first:  l.view("model.vision_adapter.fc1.weight", c.Middle, c.Out),
		second: l.view("model.vision_adapter.fc2.weight", c.Middle, c.Middle),
		last:   l.view("model.vision_projection.weight", text.Hidden, c.Middle),
	}
	for i := 0; i < c.Tower.Layers && l.err == nil; i++ {
		b := at + "layers." + strconv.Itoa(i) + "."
		y := museVisionBlock{window: c.Tower.LayerTypes[i] == museWindowType, norm1: norm(b + "norm1"), norm2: norm(b + "norm2")}
		for _, x := range []struct {
			w       *fineMat
			b       *mat
			name    string
			out, in int
		}{
			{&y.q, &y.bq, "attn.q_proj", n, n}, {&y.k, &y.bk, "attn.k_proj", n, n}, {&y.v, &y.bv, "attn.v_proj", n, n}, {&y.o, &y.bo, "attn.proj", n, n},
			{&y.up, &y.bu, "mlp.fc1", inner, n}, {&y.down, &y.bd, "mlp.fc2", n, inner},
		} {
			*x.w, *x.b = l.fine(b+x.name+".weight", x.out, x.in), l.view(b+x.name+".bias", 1, x.out)
		}
		v.blocks = append(v.blocks, y)
	}
	return v, l.err
}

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

// museTower is the tower on a card. The weights stay as they are stored there, and a product has its own unpacked to f16 just before.
type museTower struct {
	g    *gpu
	v    *museVision
	most int // patches in a picture

	mu                         sync.Mutex // for one picture at a time
	frames                     [2]towerMat
	pre, post                  towerNorm
	blocks                     []museTowerBlock
	first, second, last        towerMat
	pixels, cos, sin, folds    cuda.Buf
	x, normed, seen, q, k, val cuda.Buf // val follows k, and k q, all f16
	wide, open                 cuda.Buf // wide is in q's place, and open is for the weights of one product
}

type museTowerBlock struct {
	window                 bool
	norm1, norm2           towerNorm
	q, k, val, o, up, down packedMat
}

// packedMat is a matrix as stored, or without codes one in f16.
type packedMat struct {
	towerMat
	codes, scales, low cuda.Buf
}

// newMuseTower puts v on the card, with room for pictures of so many patches.
func newMuseTower(d *cuda.Device, s *cuda.Stream, v *museVision, most int) (*museTower, error) {
	k, err := d.MuseVision()
	if err != nil {
		return nil, fmt.Errorf("pictures: %w", err)
	}
	g, c := &gpu{d: d, s: s, k: k}, v.c.Tower
	t := &museTower{g: g, v: v, most: most}
	halves := func(rows, cols int, row func(i int, x []float32)) cuda.Buf {
		x := make([]float32, rows*cols)
		par(rows, func(i int) { row(i, x[i*cols:][:cols]) })
		return g.halves(x)
	}
	get := func(m *mat) towerMat { return towerMat{out: m.rows, in: m.cols, w: halves(m.rows, m.cols, m.row)} }
	norm := func(p affine) towerNorm { return towerNorm{g.plain(&p.w), g.plain(&p.b)} }
	bytes := func(x []byte) cuda.Buf {
		b := g.alloc((len(x) + 3) / 4)
		if g.err == nil {
			g.err = cuda.Upload(b, x)
		}
		return b
	}
	largest := 0
	fine := func(m *fineMat, bias *mat) packedMat {
		p := packedMat{towerMat: towerMat{out: m.rows, in: m.cols, b: g.plain(bias)}}
		if m.codes == nil {
			p.w = halves(m.rows, m.cols, m.row)
			return p
		}
		p.codes, p.scales = bytes(m.codes), bytes(m.scales)
		if m.low != nil {
			p.low = bytes(m.low)
		}
		largest = max(largest, m.rows*m.cols)
		return p
	}
	each := museLens.values()
	for i := range t.frames {
		t.frames[i] = towerMat{out: c.Hidden, in: each, w: halves(c.Hidden, each, func(j int, x []float32) {
			row := make([]float32, 2*each)
			v.patch.row(j, row)
			copy(x, row[i*each:])
		})}
	}
	t.pre, t.post, t.first, t.second, t.last = norm(v.pre), norm(v.post), get(&v.first), get(&v.second), get(&v.last)
	for i := range v.blocks {
		b := &v.blocks[i]
		t.blocks = append(t.blocks, museTowerBlock{window: b.window, norm1: norm(b.norm1), norm2: norm(b.norm2),
			q: fine(&b.q, &b.bq), k: fine(&b.k, &b.bk), val: fine(&b.v, &b.bv), o: fine(&b.o, &b.bo), up: fine(&b.up, &b.bu), down: fine(&b.down, &b.bd)})
	}
	t.open = g.alloc((largest + 1) / 2)
	t.pixels, t.cos, t.sin = g.alloc(most*each), g.alloc(most*museHeadDim/2), g.alloc(most*museHeadDim/2)
	t.folds = g.alloc(most)
	t.x, t.normed, t.seen = g.alloc(most*c.Hidden), g.alloc(most*c.Hidden), g.alloc(most*c.Hidden)
	half := cuda.Buf(2 * most * c.Hidden)
	t.q = g.alloc(most * max(3*c.Hidden/2, (c.Inner+1)/2, (v.text.Hidden+3)/4))
	t.k, t.val, t.wide = t.q+half, t.q+2*half, t.q
	return t, g.err
}

// see sets a picture's vectors, as tower.see does.
func (t *museTower) see(p *picture, on func(func() error) error) error {
	g, s, c := t.g, t.g.s, t.v.c.Tower
	n, tokens := p.patches(), p.rows*p.cols
	if n > t.most {
		return fmt.Errorf("a picture of %d patches, with room for %d", n, t.most)
	}
	rows, cols := p.rows*p.lens.token, p.cols*p.lens.token
	order, ends := windows(rows, cols, c.Rows)
	places, cos, sin := t.v.place(order, rows, cols)
	frame := func(rgb []uint8) []float32 {
		x, each := p.values(rgb), p.lens.values()
		y := make([]float32, len(x))
		par(n, func(i int) { copy(y[i*each:][:each], x[order[i]*each:]) })
		return y
	}
	frames := [2][]float32{frame(p.rgb)}
	if frames[1] = frames[0]; p.second != nil {
		frames[1] = frame(p.second)
	}
	folds := p.fold(order)
	t.mu.Lock()
	defer t.mu.Unlock()
	err := on(func() error {
		s.Upload(t.x, places)
		s.Upload(t.cos, cos)
		s.Upload(t.sin, sin)
		for i := range frames {
			s.Upload(t.pixels, frames[i])
			g.gemm(&t.frames[i], t.pixels, t.x, n, true)
		}
		g.normalize(&t.pre, t.x, t.x, n, c.Hidden, c.Eps)
		return s.Sync()
	})
	for i := 0; i < len(t.blocks) && err == nil; i++ {
		b := &t.blocks[i]
		to := ends
		if !b.window {
			to = []int{n}
		}
		err = on(func() error { t.block(b, n, to); return s.Sync() })
	}
	if err != nil {
		return err
	}
	vectors := make([]float32, tokens*t.last.out)
	err = on(func() error {
		g.normalize(&t.post, t.x, t.normed, n, c.Hidden, c.Eps)
		if err := cuda.Upload(t.folds, folds); err != nil {
			return err
		}
		values := tokens * t.first.in
		s.Launch(g.k["vision_fold"], cuda.Over(values, 256), t.normed, t.folds, t.x, c.Hidden, len(folds)/(4*tokens), values)
		g.gemm(&t.first, t.x, t.normed, tokens, false)
		g.gelu(t.normed, tokens*t.first.out, 1)
		g.gemm(&t.second, t.normed, t.seen, tokens, false)
		g.gelu(t.seen, tokens*t.second.out, 1)
		g.gemm(&t.last, t.seen, t.wide, tokens, false)
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(vectors, t.wide)
	})
	if err != nil {
		return err
	}
	ones := make([]float32, t.last.out)
	for i := range ones {
		ones[i] = 1
	}
	par(tokens, func(i int) {
		row := vectors[i*len(ones):][:len(ones)]
		rmsNorm(row, row, ones, t.v.text.Eps)
	})
	p.vectors = vectors
	return nil
}

// block runs one layer on n patches. They look at each other in runs, which end at ends. What goes into a product is f16.
func (t *museTower) block(b *museTowerBlock, n int, ends []int) {
	g, c := t.g, t.v.c.Tower
	norm := func(w *towerNorm) {
		g.s.Launch(g.k["tower_norm"], cuda.Grid{X: n, Block: 256}, t.x, w.w, w.b, t.normed, c.Hidden, c.Eps)
	}
	norm(&b.norm1)
	pairs := n * c.Hidden / 2
	for i, w := range []*packedMat{&b.q, &b.k, &b.val} {
		cos, sin := t.cos, t.sin
		if i == 2 { // values don't turn
			cos, sin = 0, 0
		}
		t.mul(w, t.normed, t.seen, n, mulSets)
		g.s.Launch(g.k["tower_heads"], cuda.Over(pairs, 256), t.seen, cos, sin, []cuda.Buf{t.q, t.k, t.val}[i], c.Heads, museHeadDim/2, n)
	}
	const tile = 128 // queries of a block
	from := 0
	for _, end := range ends {
		at := cuda.Buf(2 * from * museHeadDim)
		g.s.Launch(g.k["tower_attend"], cuda.Grid{X: (end - from + tile - 1) / tile, Y: c.Heads, Block: 256},
			t.q+at, t.k+at, t.val+at, t.seen+cuda.Buf(2*from*c.Hidden), c.Heads, n, end-from, float32(1/math.Sqrt(museHeadDim)))
		from = end
	}
	t.mul(&b.o, t.seen, t.x, n, mulAdds)
	norm(&b.norm2)
	t.mul(&b.up, t.normed, t.wide, n, mulGELU)
	t.mul(&b.down, t.wide, t.x, n, mulAdds)
}

// What tower_mul does with a product.
const (
	mulSets = iota
	mulAdds
	mulGELU // and it is f16
)

func (t *museTower) mul(w *packedMat, x, y cuda.Buf, rows, how int) {
	from := w.w
	if w.codes != 0 {
		t.unpack(w)
		from = t.open
	}
	const side = 128
	t.g.s.Launch(t.g.k["tower_mul"], cuda.Grid{X: (w.out + side - 1) / side, Y: (rows + side - 1) / side, Block: 256},
		from, x, w.b, y, w.out, w.in, rows, how)
}

func (t *museTower) unpack(w *packedMat) {
	pairs := w.out * w.in / 2
	t.g.s.Launch(t.g.k["vision_unpack"], cuda.Over(pairs, 256), w.codes, w.scales, w.low, t.open, pairs)
}
