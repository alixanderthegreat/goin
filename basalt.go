package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
)

// basalt.go: a .basalt file, which holds a model in the form of the Basalt engine, and what goin takes from one.

// basaltPack is a .basalt file. Like a loader, it keeps the first thing that went wrong.
type basaltPack struct {
	path    string
	tensors map[string]*packTensor
	err     error
}

// packTensor is a tensor of a pack. Its shape has the length of a row first.
type packTensor struct {
	Section string `json:"section"`
	Type    int    `json:"type_id"`
	Shape   []int  `json:"shape"`
	Offset  int    `json:"offset"`
	Bytes   int    `json:"bytes"`

	data []byte
}

// The pack's numbers for types.
const (
	packBF16    = 30
	packTrellis = 192 // that of the least rate, and the others follow
)

// openPack reads where the tensors of a pack are. Its section named meta says so in JSON.
func openPack(path string) (*basaltPack, error) {
	data, err := mapFile(path)
	if err != nil {
		return nil, err
	}
	bad := func(err error) (*basaltPack, error) { return nil, fmt.Errorf("%s: %w", path, err) }
	sections, err := packSections(data)
	if err != nil {
		return bad(err)
	}
	var meta struct {
		Arch    string                 `json:"arch"`
		Tensors map[string]*packTensor `json:"tensors"`
		STQ     struct {
			Codebook string `json:"codebook"`
			Order    string `json:"tile_order"`
		} `json:"stq"`
	}
	if err := json.Unmarshal(sections["meta"], &meta); err != nil {
		return bad(fmt.Errorf("meta: %w", err))
	}
	if meta.Arch != "museglimmer" || meta.STQ.Codebook != "pair1-w16-v1" || meta.STQ.Order != "pair_major" {
		return bad(fmt.Errorf("unsupported: %q with codebook %q in order %q", meta.Arch, meta.STQ.Codebook, meta.STQ.Order))
	}
	for name, t := range meta.Tensors {
		if t == nil {
			return bad(fmt.Errorf("damaged: %s is empty", name))
		}
		if t.Section == "" {
			t.Section = "gguf"
		}
		s := sections[t.Section]
		if t.Offset < 0 || t.Bytes < 0 || t.Offset > len(s) || t.Bytes > len(s)-t.Offset {
			return bad(fmt.Errorf("damaged: %s lies outside its section", name))
		}
		t.data = s[t.Offset:][:t.Bytes]
	}
	return &basaltPack{path: path, tensors: meta.Tensors}, nil
}

// packSections takes a pack apart: it is a header of 64 KiB with a table of the sections, and the sections.
func packSections(data []byte) (map[string][]byte, error) {
	const head, entry, header = 64, 128, 64 << 10
	if len(data) < header || string(data[:8]) != "BASALTMF" {
		return nil, errors.New("not a .basalt file")
	}
	version, count := binary.LittleEndian.Uint32(data[8:]), binary.LittleEndian.Uint32(data[12:])
	if size := binary.LittleEndian.Uint64(data[16:]); size != uint64(len(data)) {
		return nil, fmt.Errorf("%d bytes, and its header says %d", len(data), size)
	}
	if version < 2 || version > 3 || data[25] != 0 {
		return nil, fmt.Errorf("unsupported: version %d in %d parts", version, int(data[25])+1)
	}
	if count > (header-head)/entry {
		return nil, fmt.Errorf("damaged: %d sections", count)
	}
	sections := map[string][]byte{}
	for i := range int(count) {
		e := data[head+i*entry:][:entry]
		from, size := binary.LittleEndian.Uint64(e[64:]), binary.LittleEndian.Uint64(e[72:])
		if from > uint64(len(data)) || size > uint64(len(data))-from {
			return nil, fmt.Errorf("damaged: section %d lies outside the file", i)
		}
		sections[string(bytes.TrimRight(e[:64], "\x00"))] = data[from:][:size]
	}
	return sections, nil
}

func (p *basaltPack) fail(format string, args ...any) {
	if p.err == nil {
		p.err = fmt.Errorf("%s: %w", p.path, fmt.Errorf(format, args...))
	}
}

// find gives a tensor of that shape, or nil after an error.
func (p *basaltPack) find(name string, shape ...int) *packTensor {
	if p.err != nil {
		return nil
	}
	t := p.tensors[name]
	if t == nil {
		p.fail("no tensor %s", name)
		return nil
	}
	if !slices.Equal(t.Shape, shape) {
		p.fail("%s has the shape %v, the config calls for %v", name, t.Shape, shape)
		return nil
	}
	return t
}

// weight gives a trellis matrix.
func (p *basaltPack) weight(name string, rows, cols int) mat {
	t := p.find(name+".weight", cols, rows)
	if t == nil {
		return mat{}
	}
	w, err := newTrellis(rows, cols, trellisLeast+2*(t.Type-packTrellis), t.data)
	if err != nil {
		p.fail("%s: %w", name, err)
	}
	return w
}

// vector gives n values, with add added to each.
func (p *basaltPack) vector(name string, n int, add float32) []float32 {
	t := p.find(name+".weight", n)
	if t == nil {
		return nil
	}
	if t.Type != packBF16 || len(t.data) != 2*n {
		p.fail("%s is not in bf16", name)
		return nil
	}
	x := make([]float32, n)
	for i := range x {
		x[i] = bf16(t.data[2*i:]) + add
	}
	return x
}

// takeTrellis replaces the weights and norms of the layers with those of a pack. The vocabulary's stay as they are.
func (m *muse) takeTrellis(path string) error {
	p, err := openPack(path)
	if err != nil {
		return err
	}
	c := m.c
	if heads, shared := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim; heads%trellisBlock != 0 || shared%trellisBlock != 0 {
		return fmt.Errorf("%s: heads of %d and %d values can't be cut from a trellis", path, heads, shared)
	}
	for i := range m.layers {
		m.layers[i].take(p, c, "blk."+strconv.Itoa(i)+".")
	}
	norm := p.vector("output_norm", c.Hidden, 0)
	if p.err == nil {
		m.norm = norm
	}
	return p.err
}

// take replaces what a layer has with the pack's tensors whose names start with at.
func (y *museLayer) take(p *basaltPack, c *museConfig, at string) {
	heads, shared := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	in := p.weight(at+"attn_qgkv", 2*(heads+shared), c.Hidden)
	y.o = p.weight(at+"attn_output", c.Hidden, heads)
	y.open, y.up = p.weight(at+"ffn_gate", c.Inner, c.Hidden), p.weight(at+"ffn_up", c.Inner, c.Hidden)
	y.down = p.weight(at+"ffn_down", c.Hidden, c.Inner)
	y.before, y.after = p.vector(at+"attn_norm", c.Hidden, 1), p.vector(at+"post_attention_norm", c.Hidden, 1)
	y.beforeInner, y.afterDown = p.vector(at+"ffn_norm", c.Hidden, 1), p.vector(at+"post_ffw_norm", c.Hidden, 1)
	if p.err == nil {
		y.q, y.gate = in.part(0, heads), in.part(heads, heads)
		y.k, y.v = in.part(2*heads, shared), in.part(2*heads+shared, shared)
	}
}
