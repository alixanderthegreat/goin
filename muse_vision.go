package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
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
