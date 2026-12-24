package main

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"sync"

	"github.com/alixanderthegreat/goin/cuda"
)

// visionConfig is the part of a checkpoint that sees pictures.
type visionConfig struct {
	Depth     int    `json:"depth"`
	Hidden    int    `json:"hidden_size"`
	Inner     int    `json:"intermediate_size"`
	Heads     int    `json:"num_heads"`
	Channels  int    `json:"in_channels"`
	Patch     int    `json:"patch_size"`
	Frames    int    `json:"temporal_patch_size"`
	Merge     int    `json:"spatial_merge_size"`
	Places    int    `json:"num_position_embeddings"`
	Out       int    `json:"out_hidden_size"`
	Act       string `json:"hidden_act"`
	Deepstack []int  `json:"deepstack_visual_indexes"`
	Rope      struct {
		Type  string  `json:"rope_type"`
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`

	side int // of the square of places
}

const visionHead = 72 // values in a head: the attention kernel's

func (v *visionConfig) check(c *config) error {
	if v.Rope.Theta == 0 {
		v.Rope.Theta = 10000
	}
	v.side = int(math.Round(math.Sqrt(float64(v.Places))))
	for _, rule := range []struct {
		ok   bool
		what string
	}{
		{v.Depth > 0 && v.Depth < 1<<10 && v.Inner > 0 && v.Inner < 1<<16, "depth or intermediate_size"},
		{v.Heads > 0 && v.Heads < 1<<10 && v.Hidden == v.Heads*visionHead, "hidden_size that isn't 72 a head"},
		{v.Channels == 3 && v.Patch == patchSide && v.Frames == 2 && v.Merge == tokenSide, "in_channels, patch_size, temporal_patch_size or spatial_merge_size"},
		{v.Places > 0 && v.Places < 1<<20 && v.side*v.side == v.Places, "num_position_embeddings"},
		{v.Out == c.Hidden, "out_hidden_size that isn't the text model's hidden_size"},
		{v.Act == "gelu_pytorch_tanh", "hidden_act " + v.Act},
		{len(v.Deepstack) == 0, "deepstack_visual_indexes"},
		{v.Rope.Theta > 0 && (v.Rope.Type == "" || v.Rope.Type == "axial"), "rope_parameters"},
		{c.Rope.Interleaved && 2*(c.Rope.Section[0]+c.Rope.Section[1]+c.Rope.Section[2]) == c.rotaryDim, "mrope_section"},
		{c.pad >= 0 && c.pad < c.Vocab, "image_token_id"},
		{c.framePad >= 0 && c.framePad < c.Vocab, "video_token_id"},
	} {
		if !rule.ok {
			return errors.New("unsupported: vision_config: " + rule.what)
		}
	}
	return nil
}

// vision is the weights of the tower that sees pictures. Only a card runs it.
type vision struct {
	c                 *visionConfig
	patch, bias       mat
	places            mat
	blocks            []visionBlock
	norm, first, last affine
}

// affine is a layer's weights and what it adds.
type affine struct{ w, b mat }

type visionBlock struct{ norm1, norm2, qkv, proj, up, down affine }

func newVision(l *loader) *vision {
	const at = "model.visual."
	c := l.c.Vision
	n, wide := c.Hidden, c.Hidden*tokenSide*tokenSide
	get := func(name string, out, in int) affine {
		return affine{l.plain(at+name+".weight", out, in), l.plain(at+name+".bias", 1, out)}
	}
	norm := func(name string) affine {
		return affine{l.plain(at+name+".weight", 1, n), l.plain(at+name+".bias", 1, n)}
	}
	v := &vision{c: c,
		patch:  l.plain(at+"patch_embed.proj.weight", n*3*c.Frames*patchSide, patchSide),
		bias:   l.plain(at+"patch_embed.proj.bias", 1, n),
		places: l.plain(at+"pos_embed.weight", c.Places, n),
		norm:   norm("merger.norm"), first: get("merger.linear_fc1", wide, wide), last: get("merger.linear_fc2", c.Out, wide),
	}
	for i := 0; i < c.Depth && l.err == nil; i++ {
		b := "blocks." + strconv.Itoa(i) + "."
		v.blocks = append(v.blocks, visionBlock{norm1: norm(b + "norm1"), norm2: norm(b + "norm2"),
			qkv: get(b+"attn.qkv", 3*n, n), proj: get(b+"attn.proj", n, n),
			up: get(b+"mlp.linear_fc1", c.Inner, n), down: get(b+"mlp.linear_fc2", n, c.Inner)})
	}
	return v
}

// tower is the vision part on a card. Its products run on the tensor cores, with weights and inputs rounded to f16.
type tower struct {
	g    *gpu
	v    *vision
	most int // patches in a picture

	mu                   sync.Mutex // for one picture at a time
	patch, first, last   towerMat
	frames               [2]towerMat // what patch is the sum of: for a video, whose two frames differ
	blocks               []towerBlock
	norm                 towerNorm
	pixels, cos, sin     cuda.Buf
	x, normed, q, k, val cuda.Buf // val follows k, and k q
	seen, wide           cuda.Buf // wide is in q's place, as they are never needed at once
}

type towerMat struct {
	out, in int
	w, b    cuda.Buf
}

type towerNorm struct{ w, b cuda.Buf }

type towerBlock struct {
	norm1, norm2              towerNorm
	q, k, val, proj, up, down towerMat
}

// newTower puts v on the card, with room for a picture of so many pixels.
func (g *gpu) newTower(v *vision, pixels int) (*tower, error) {
	k, err := g.d.Vision()
	if err != nil {
		return nil, fmt.Errorf("pictures: %w", err)
	}
	for name, f := range k {
		g.k[name] = f
	}
	c, n := v.c, v.c.Hidden
	t := &tower{g: g, v: v, most: pixels / (patchSide * patchSide)}
	read := func(m *mat) []float32 {
		x := make([]float32, m.rows*m.cols)
		par(m.rows, func(i int) { m.row(i, x[i*m.cols:][:m.cols]) })
		return x
	}
	weights := func(x []float32, b cuda.Buf, out, in int) towerMat {
		return towerMat{out: out, in: in, w: g.halves(x), b: b}
	}
	get := func(p affine) towerMat { return weights(read(&p.w), g.plain(&p.b), p.w.rows, p.w.cols) }
	norm := func(p affine) towerNorm { return towerNorm{g.plain(&p.w), g.plain(&p.b)} }

	// An image is a film of two equal frames, so the weights for both can be added up.
	all, sum := read(&v.patch), make([]float32, n*patchValues)
	const plane = patchSide * patchSide
	for frame, bias := range [2]cuda.Buf{g.plain(&v.bias), g.floats(make([]float32, n))} {
		one := make([]float32, len(sum))
		for i := range one {
			one[i] = all[(2*(i/plane)+frame)*plane+i%plane]
			sum[i] += one[i]
		}
		t.frames[frame] = weights(one, bias, n, patchValues)
	}
	t.patch = weights(sum, t.frames[0].b, n, patchValues)
	for _, b := range v.blocks {
		y := towerBlock{norm1: norm(b.norm1), norm2: norm(b.norm2), proj: get(b.proj), up: get(b.up), down: get(b.down)}
		all := get(b.qkv)
		for i, part := range []*towerMat{&y.q, &y.k, &y.val} {
			*part = towerMat{out: n, in: n, w: all.w + cuda.Buf(2*i*n*n), b: all.b + cuda.Buf(4*i*n)}
		}
		t.blocks = append(t.blocks, y)
	}
	t.norm, t.first, t.last = norm(v.norm), get(v.first), get(v.last)

	t.pixels, t.cos, t.sin = g.alloc(t.most*patchValues), g.alloc(t.most*visionHead/2), g.alloc(t.most*visionHead/2)
	t.x, t.normed, t.seen = g.alloc(t.most*n), g.alloc(t.most*n), g.alloc(t.most*n)
	t.q = g.alloc(t.most * max(3*n, c.Inner))
	t.k, t.val, t.wide = t.q+cuda.Buf(4*t.most*n), t.q+cuda.Buf(8*t.most*n), t.q
	return t, g.err
}

func (g *gpu) halves(x []float32) cuda.Buf {
	b := g.alloc((len(x) + 1) / 2)
	if g.err == nil {
		y := make([]uint16, len(x))
		const some = 1 << 14
		par((len(x)+some-1)/some, func(i int) {
			for j := i * some; j < min((i+1)*some, len(x)); j++ {
				y[j] = toF16(x[j])
			}
		})
		g.err = cuda.Upload(b, y)
	}
	return b
}

// place gives the patches' place vectors, between the four nearest of the square that the model knows, and the cosines
// and sines of their rotations, by row and by column.
func (v *vision) place(p *picture) (places, cos, sin []float32) {
	n, side, half, each := p.patches(), v.c.side, visionHead/2, visionHead/4
	places, cos, sin = make([]float32, n*v.c.Hidden), make([]float32, n*half), make([]float32, n*half)
	freq := make([]float32, each)
	for i := range freq {
		freq[i] = float32(math.Pow(v.c.Rope.Theta, -float64(2*i)/float64(half)))
	}
	table := make([]float32, v.c.Places*v.c.Hidden)
	par(v.c.Places, func(i int) { v.places.row(i, table[i*v.c.Hidden:][:v.c.Hidden]) })
	between := func(i, n int) (int, float32) {
		x := float32(i) * float32(side-1) / float32(max(n-1, 1))
		return int(x), x - float32(int(x))
	}
	par(n, func(i int) {
		row, col := p.patch(i)
		y, dy := between(row, p.rows*tokenSide)
		x, dx := between(col, p.cols*tokenSide)
		for _, near := range []struct {
			y, x int
			k    float32
		}{{y, x, (1 - dy) * (1 - dx)}, {y, x + 1, (1 - dy) * dx}, {y + 1, x, dy * (1 - dx)}, {y + 1, x + 1, dy * dx}} {
			if near.k != 0 {
				axpy(places[i*v.c.Hidden:][:v.c.Hidden], table[(near.y*side+near.x)*v.c.Hidden:][:v.c.Hidden], near.k)
			}
		}
		for j, f := range freq {
			for part, at := range [2]int{row, col} {
				s, c := math.Sincos(float64(float32(at) * f))
				sin[i*half+part*each+j], cos[i*half+part*each+j] = float32(s), float32(c)
			}
		}
	})
	return places, cos, sin
}

// see sets a picture's vectors. It uses the card only within on, a block at a time, so that a reply under way there goes
// on between them.
func (t *tower) see(p *picture, on func(func() error) error) error {
	s, c, rows, tokens := t.g.s, t.v.c, p.patches(), p.rows*p.cols
	if rows > t.most {
		return fmt.Errorf("a picture of %d patches, with room for %d", rows, t.most)
	}
	places, cos, sin := t.v.place(p)
	values := [][]float32{p.values(p.rgb)}
	layers := []*towerMat{&t.patch}
	if p.second != nil {
		values = append(values, p.values(p.second))
		layers = []*towerMat{&t.frames[0], &t.frames[1]}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	err := on(func() error {
		s.Upload(t.x, places)
		s.Upload(t.cos, cos)
		s.Upload(t.sin, sin)
		for i, w := range layers {
			s.Upload(t.pixels, values[i])
			t.g.gemm(w, t.pixels, t.x, rows, true)
		}
		return s.Sync()
	})
	for i := 0; i < len(t.blocks) && err == nil; i++ {
		err = on(func() error { t.block(&t.blocks[i], rows); return s.Sync() })
	}
	if err != nil {
		return err
	}
	vectors := make([]float32, tokens*c.Out)
	err = on(func() error {
		t.g.normalize(&t.norm, t.x, t.normed, rows, t.v.c.Hidden, 1e-6)
		t.g.gemm(&t.first, t.normed, t.x, tokens, false)
		t.g.gelu(t.x, tokens*t.first.out, 1)
		t.g.gemm(&t.last, t.x, t.seen, tokens, false)
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(vectors, t.seen)
	})
	if err == nil {
		p.vectors = vectors
	}
	return err
}

func (t *tower) block(b *towerBlock, rows int) {
	s, c, n := t.g.s, t.v.c, rows*t.v.c.Hidden/2
	t.g.normalize(&b.norm1, t.x, t.normed, rows, t.v.c.Hidden, 1e-6)
	t.g.gemm(&b.q, t.normed, t.q, rows, false)
	t.g.gemm(&b.k, t.normed, t.k, rows, false)
	t.g.gemm(&b.val, t.normed, t.val, rows, false)
	for _, x := range []cuda.Buf{t.q, t.k} {
		s.Launch(t.g.k["vision_rope"], cuda.Over(n, 256), x, t.cos, t.sin, c.Heads, visionHead/2, n)
	}
	const tile, shared = 128, 2 * (64*(80+8) + 80*(64+8)) // of the kernel's keys and values, padded
	s.Launch(t.g.k["attn_vit_hd72_bm128"], cuda.Grid{X: c.Heads, Y: (rows + tile - 1) / tile, Block: 256, Shared: shared},
		t.q, t.k, t.val, c.Heads, c.Heads, float32(1/math.Sqrt(visionHead)), rows, t.seen)
	t.g.gemm(&b.proj, t.seen, t.x, rows, true)
	t.g.normalize(&b.norm2, t.x, t.normed, rows, t.v.c.Hidden, 1e-6)
	t.g.gemm(&b.up, t.normed, t.wide, rows, false)
	t.g.gelu(t.wide, rows*c.Inner, 0)
	t.g.gemm(&b.down, t.wide, t.x, rows, true)
}

// gemm sets y to w times every row of x, or adds that to y.
func (g *gpu) gemm(w *towerMat, x, y cuda.Buf, rows int, add bool) {
	more := 0
	if add {
		more = 1
	}
	g.s.Launch(g.k["gemm_f16f32_tc80"], cuda.Grid{X: (w.out + 127) / 128, Y: (rows + 127) / 128, Block: 256},
		w.w, x, w.b, w.out, w.in, rows, y, more)
}

// normalize sets y to the layer norm of every row of x.
func (g *gpu) normalize(n *towerNorm, x, y cuda.Buf, rows, cols int, eps float32) {
	g.s.Launch(g.k["vision_norm"], cuda.Grid{X: rows, Block: 256}, x, n.w, n.b, y, cols, eps)
}

// gelu is the exact one if exact is 1, or its tanh approximation.
func (g *gpu) gelu(x cuda.Buf, n, exact int) {
	g.s.Launch(g.k["vision_gelu"], cuda.Over(n, 256), x, n, exact)
}
