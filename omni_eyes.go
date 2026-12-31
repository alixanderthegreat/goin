package main

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"

	"github.com/alixanderthegreat/goin/cuda"
)

// omniEyes are what MiniCPM-o sees with: a tower that makes one of every four patches a quarter of the way through, and two layers that
// make a token of four of those. They are on a card with other parts, and use its memory and stream.
type omniEyes struct {
	tower
	places    []float32 // the patches' place vectors, omniSide on a side
	merger    int       // the first block after the merger
	mergeNorm layerNorm // of the merger, whose patches look only at the others of their square
	merge     towerBlock
	middle    layerNorm // of what then becomes one patch
	out       layerNorm // of the tower
	last      layerNorm // of what becomes a token
	word      func(id int, x []float32)
}

const omniSide = 70

// openParts reads the tensors of the parts that aren't the language model, and what of config.json is about them.
func openParts(dir string, into any) (*loader, error) {
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(data, into); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	for name, t := range l.tensors {
		if !isPart(name) {
			delete(l.tensors, name)
		} else if size := map[string]int{"BF16": 2, "F16": 2, "F32": 4}[t.dtype]; size == 0 || len(t.data) != t.rows*t.cols*size {
			return nil, fmt.Errorf("%s: %s has an unsupported type, %s, or the wrong size", t.path, name, t.dtype)
		}
	}
	return l, nil
}

// loadOmniEyes puts the eyes of the checkpoint in dir on a card. word gives the vectors of the marks. It gives nil if there are none.
func loadOmniEyes(dir string, on *board, out int, word func(id int, x []float32)) (*omniEyes, error) {
	var file struct {
		Eyes *struct {
			Act    string  `json:"hidden_act"`
			Hidden int     `json:"hidden_size"`
			Inner  int     `json:"intermediate_size"`
			Layers int     `json:"num_hidden_layers"`
			Heads  int     `json:"num_attention_heads"`
			Patch  int     `json:"patch_size"`
			Image  int     `json:"image_size"`
			Eps    float64 `json:"layer_norm_eps"`
			Merge  int     `json:"insert_layer_id"`
		} `json:"vision_config"`
		Mode   string `json:"downsample_mode"`
		Places string `json:"mrope_mode"`
	}
	l, err := openParts(dir, &file)
	if err != nil {
		return nil, err
	}
	c := file.Eyes
	if c == nil || l.tensors["vpm.post_layernorm.weight"] == nil {
		return nil, nil
	}
	if c.Act != "gelu_pytorch_tanh" || c.Heads < 1 || c.Hidden != c.Heads*visionHead || c.Inner < 1 || c.Patch != omniLens.patch || c.Image != omniSide*c.Patch ||
		c.Eps != 1e-6 || c.Merge < 0 || c.Merge >= c.Layers || file.Mode != "16x" || file.Places != "canvas" {
		return nil, fmt.Errorf("%s: unsupported eyes", dir)
	}
	n, inner, most := c.Hidden, c.Inner, mostScene
	e := &omniEyes{merger: c.Merge + 1, word: word}
	e.g, e.most = &board{d: on.d, s: on.s}, most
	e.v = &vision{c: &visionConfig{Hidden: n, Heads: c.Heads, Inner: inner, Out: out}}
	err = on.d.Do(func() (err error) {
		g := e.g
		if g.k, err = g.d.Vision(); err != nil {
			return fmt.Errorf("pictures: %w", err)
		}
		u, wide := whisperLoader{l: l, g: g, n: n}, whisperLoader{l: l, g: g, n: 4 * n}
		attention := func(name string) towerBlock {
			return towerBlock{q: u.matrix(name+".q_proj", n, n, n, true), k: u.matrix(name+".k_proj", n, n, n, true),
				val: u.matrix(name+".v_proj", n, n, n, true), proj: u.matrix(name+".out_proj", n, n, n, true)}
		}
		e.patch = u.matrix("vpm.embeddings.patch_embedding", n, omniLens.values(), c.Patch, true)
		if t := l.find("vpm.embeddings.position_embedding.weight", omniSide*omniSide, n); t != nil {
			e.places = t.floats()
		}
		for i := range c.Layers {
			name := "vpm.encoder.layers." + strconv.Itoa(i)
			b := attention(name + ".self_attn")
			b.norm1, b.norm2 = u.norm(name+".layer_norm1"), u.norm(name+".layer_norm2")
			b.up, b.down = u.matrix(name+".mlp.fc1", inner, n, n, true), u.matrix(name+".mlp.fc2", n, inner, inner, true)
			e.blocks = append(e.blocks, b)
		}
		const merger, last = "vpm.vit_merger.", "resampler.mlp.0."
		e.merge, e.mergeNorm, e.middle = attention(merger+"self_attn"), u.norm(merger+"layer_norm1"), wide.norm(merger+"pre_norm")
		e.merge.up, e.merge.down = u.matrix(merger+"linear_1", 4*inner, 4*n, 4*n, true), u.matrix(merger+"linear_2", n, 4*inner, 4*inner, true)
		e.out, e.last = u.norm("vpm.post_layernorm"), wide.norm(last+"pre_norm")
		e.first, e.tower.last = u.matrix(last+"linear_1", 4*n, 4*n, 4*n, true), u.matrix(last+"linear_2", out, 4*n, 4*n, true)

		e.pixels = g.alloc(most * omniLens.values())
		e.x, e.normed, e.seen = g.alloc(most*n), g.alloc(most*n), g.alloc(most*max(n, out/16+1))
		e.q = g.alloc(most * max(3*n, inner))
		e.k, e.val, e.wide = e.q+cuda.Buf(4*most*n), e.q+cuda.Buf(8*most*n), e.q
		return errors.Join(l.err, g.err)
	})
	if err != nil {
		return nil, err
	}
	return e, nil
}

// nearest gives which of the known places the i-th of n patches is at, by the reference's bucketize.
func nearest(i, n int) int {
	x, k := float32(i)/float32(n), 0
	for k < omniSide-1 && float32(1/float64(omniSide)+float64(k)*(1/float64(omniSide))) <= x {
		k++
	}
	return k
}

// see sets a scene's vectors, a view at a time. on runs a function on the card when it is this sequence's turn: a block at a time, so
// that a reply under way there goes on between them.
func (e *omniEyes) see(p *picture, on func(func() error) error) error {
	if p.scene == nil {
		return errors.New("a picture made for another model")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	var all []float32
	for _, v := range p.scene.views {
		x, err := e.view(v, on)
		if err != nil {
			return err
		}
		all = append(all, x...)
	}
	return p.scene.fill(p, all, e.word)
}

func (e *omniEyes) view(p *picture, on func(func() error) error) ([]float32, error) {
	g, s, n, rows := e.g, e.g.s, e.v.c.Hidden, p.patches()
	if rows > e.most {
		return nil, fmt.Errorf("a picture of %d patches, with room for %d", rows, e.most)
	}
	places, side := make([]float32, rows*n), p.lens.token
	par(rows, func(i int) {
		row, col := p.patch(i)
		copy(places[i*n:][:n], e.places[(nearest(row, p.rows*side)*omniSide+nearest(col, p.cols*side))*n:])
	})
	values := p.values(p.rgb)
	err := on(func() error {
		s.Upload(e.x, places)
		s.Upload(e.pixels, values)
		g.gemm(&e.patch, e.pixels, e.x, rows, true)
		return s.Sync()
	})
	for i := 0; i < len(e.blocks) && err == nil; i++ {
		if i == e.merger {
			err = e.halve(rows, on)
			rows /= 4
		}
		if err == nil {
			err = on(func() error { e.block(&e.blocks[i], rows); return s.Sync() })
		}
	}
	if err == nil && e.merger == len(e.blocks) {
		err = e.halve(rows, on)
		rows /= 4
	}
	if err != nil {
		return nil, err
	}
	vectors := make([]float32, rows/4*e.v.c.Out)
	err = on(func() error {
		g.normalize(&e.out, e.x, e.normed, rows, n, 1e-6)
		g.normalize(&e.last, e.normed, e.x, rows/4, 4*n, 1e-6)
		g.gemm(&e.first, e.x, e.wide, rows/4, false)
		g.gelu(e.wide, rows*n, 1)
		g.gemm(&e.tower.last, e.wide, e.seen, rows/4, false)
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(vectors, e.seen)
	})
	return vectors, err
}

// halve makes one patch of every four, a square.
func (e *omniEyes) halve(rows int, on func(func() error) error) error {
	g, s, n, m := e.g, e.g.s, e.v.c.Hidden, &e.merge
	q, k, v := make([]float32, rows*n), make([]float32, rows*n), make([]float32, rows*n)
	err := on(func() error {
		g.normalize(&e.mergeNorm, e.x, e.normed, rows, n, 1e-6)
		g.gemm(&m.q, e.normed, e.q, rows, false)
		g.gemm(&m.k, e.normed, e.k, rows, false)
		g.gemm(&m.val, e.normed, e.val, rows, false)
		if err := s.Sync(); err != nil {
			return err
		}
		return errors.Join(cuda.Download(q, e.q), cuda.Download(k, e.k), cuda.Download(v, e.val))
	})
	if err != nil {
		return err
	}
	// Four patches that look at each other are too few for the card's kernel.
	seen := make([]float32, rows*n)
	par(rows, func(i int) {
		square := i / 4 * 4
		for h := 0; h < n; h += visionHead {
			var w [4]float64
			sum := 0.0
			for j := range w {
				dot := 0.0
				for d, x := range q[i*n+h:][:visionHead] {
					dot += float64(x * k[(square+j)*n+h+d])
				}
				w[j] = dot / math.Sqrt(visionHead)
			}
			most := max(w[0], w[1], w[2], w[3])
			for j := range w {
				w[j] = math.Exp(w[j] - most)
				sum += w[j]
			}
			for j := range w {
				axpy(seen[i*n+h:][:visionHead], v[(square+j)*n+h:][:visionHead], float32(w[j]/sum))
			}
		}
	})
	x := make([]float32, rows*n)
	err = on(func() error {
		s.Upload(e.seen, seen)
		g.gemm(&m.proj, e.seen, e.x, rows, true)
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(x, e.x)
	})
	if err != nil {
		return err
	}
	mean := make([]float32, rows/4*n)
	par(rows/4, func(i int) {
		for j := range 4 {
			axpy(mean[i*n:][:n], x[(4*i+j)*n:][:n], 0.25)
		}
	})
	return on(func() error {
		g.normalize(&e.middle, e.x, e.normed, rows/4, 4*n, 1e-6)
		g.gemm(&m.up, e.normed, e.wide, rows/4, false)
		g.gelu(e.wide, rows/4*m.up.out, 0)
		s.Upload(e.x, mean)
		g.gemm(&m.down, e.wide, e.x, rows/4, true)
		return s.Sync()
	})
}

// omniSenses make what the model takes in from what a chat has.
type omniSenses struct {
	marks       marks
	sees, hears bool
}

func (e omniSenses) picture(url string) (*picture, error) {
	if !e.sees {
		return nil, errors.New("this server takes no pictures")
	}
	return e.scene(url, mostSlices)
}

func (e omniSenses) scene(url string, most int) (*picture, error) {
	rgb, w, h, err := readImage(url)
	if err != nil {
		return nil, err
	}
	return newScene(rgb, w, h, most, e.marks), nil
}

// video makes a view of every frame. The model isn't told when they are: it is used to one a second.
func (e omniSenses) video(frames []string, rate float64) (*video, error) {
	if !e.sees {
		return nil, errors.New("this server takes no pictures")
	}
	if len(frames) < 1 || len(frames) > mostFrames {
		return nil, fmt.Errorf("%d frames: want 1 to %d", len(frames), mostFrames)
	}
	v := &video{}
	for i, url := range frames {
		p, err := e.scene(url, 1)
		if err != nil {
			return nil, fmt.Errorf("frame %d: %w", i, err)
		}
		if i > 0 {
			p = p.follow()
		}
		v.pairs, v.times = append(v.pairs, p), append(v.times, float64(i)/rate)
	}
	return v, nil
}

// hear takes a WAV file in base64.
func (e omniSenses) hear(data string) (*picture, error) {
	if !e.hears {
		return nil, errors.New("this server takes no sound")
	}
	file, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, err
	}
	samples, err := readWAV(file)
	if err != nil {
		return nil, err
	}
	return newSound(samples)
}
