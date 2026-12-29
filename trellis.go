package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"sync"
)

// trellis is a matrix in Basalt's STQ-Trellis form, PAIR1 with a window of 16 bits, of rate/16 bits a weight. It holds not the
// weights w but t, with w = diag(out) * H * t * H * diag(in), where H is the Hadamard transform of every 128 values.
//
// t is in tiles of 16 inputs by 16 outputs, 2*rate bytes each: for every 32 outputs, for every 16 inputs, the tile of the first 16
// outputs and that of the others. A tile is a ring of 128 windows, a step of rate/8 bits apart, and a window stands for two weights
// that lie beside each other in the inputs.
type trellis struct {
	rate    int
	codes   []byte
	in, out []byte // f16, one for each column and each row
	rounds  bool   // whether products round t and what it takes to int8, as on the cards
}

const (
	trellisBlock = 128 // the values that a Hadamard transform mixes
	trellisTile  = 16
	trellisLeast = 24 // the rates, which are even
	trellisMost  = 64
	trellisBase  = 192 // the pack's number for the type of the least rate
)

// trellisCode turns a window into two weights: each is the sum of two f16, which are bits of the window's product with mult.
type trellisCode struct {
	mult   uint32
	turn   int
	first  uint32
	second uint32
	most   float32 // the largest weight
}

// trellisCodes has a code for each rate, and is pair1-w16-v1 of Basalt's stq_pair_cpu.cpp.
var trellisCodes = [...]trellisCode{
	{0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03, 2.734375}, // 24
	{0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03, 2.734375},
	{0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03, 2.728515625},
	{0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03, 2.728515625},
	{0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03, 2.728515625}, // 32
	{0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE, 3.533203125},
	{0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE, 3.533203125},
	{0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE, 3.533203125},
	{0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE, 3.533203125}, // 40
	{0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE, 3.53515625},
	{0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE, 3.53515625},
	{0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE, 3.53515625},
	{0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE, 3.53515625}, // 48
	{0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE, 3.53515625},
	{0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE, 3.53515625},
	{0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE, 3.53515625},
	{0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE, 3.5078125}, // 56
	{0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89, 3.775390625},
	{0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9, 3.71875},
	{0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9, 3.71875},
	{0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9, 3.71875}, // 64
}

func (c trellisCode) pair(window uint32) [2]float32 {
	sum := func(h uint32) float32 {
		s := fromF16(toF16(fromF16(uint16(h)) + fromF16(uint16(h>>16))))
		return fromF16(toF16(s * 4096))
	}
	h := window * c.mult
	return [2]float32{sum(h & c.first), sum(bits.RotateLeft32(h, c.turn) & c.second)}
}

// trellisPairs has what every window stands for, by the rate's place in trellisCodes. A rate's is made when it is first needed.
var trellisPairs [len(trellisCodes)]struct {
	once  sync.Once
	pairs *[1 << 16][2]float32
}

func pairsOf(rate int) *[1 << 16][2]float32 {
	at := (rate - trellisLeast) / 2
	p := &trellisPairs[at]
	p.once.Do(func() {
		p.pairs = new([1 << 16][2]float32)
		for w := range p.pairs {
			p.pairs[w] = trellisCodes[at].pair(uint32(w))
		}
	})
	return p.pairs
}

// newTrellis takes a matrix apart as a pack stores it.
func newTrellis(rows, cols, rate int, data []byte) (mat, error) {
	switch {
	case rate < trellisLeast || rate > trellisMost || rate%2 != 0:
		return mat{}, fmt.Errorf("a trellis of rate %d", rate)
	case rows <= 0 || cols <= 0 || rows%trellisBlock != 0 || cols%trellisBlock != 0:
		return mat{}, fmt.Errorf("a trellis of %dx%d, not in blocks of %d", rows, cols, trellisBlock)
	}
	size := rows * cols / 128 * rate
	if len(data) != size+2*(rows+cols) {
		return mat{}, fmt.Errorf("%d bytes for a trellis of %dx%d at rate %d", len(data), rows, cols, rate)
	}
	return mat{rows: rows, cols: cols, t: &trellis{rate, data[:size], data[size:][:2*cols], data[size+2*cols:], false}}, nil
}

// part is the rows from first on, in whole blocks.
func (t *trellis) part(first, n, cols int) *trellis {
	if first%trellisBlock != 0 || n%trellisBlock != 0 {
		panic("a trellis can only be cut between its blocks")
	}
	row := cols / 128 * t.rate
	return &trellis{t.rate, t.codes[first*row:][:n*row], t.in, t.out[2*first:][:2*n], t.rounds}
}

// tile sets w[i][o] to the weight of input 16*col+i for output 16*band+o.
func (t *trellis) tile(band, col, cols int, w *[trellisTile][trellisTile]float32) {
	size := 2 * t.rate
	data := t.codes[(band/2*(cols/trellisTile)+col)*2*size+band%2*size:][:size]
	words, pairs := t.rate/2, pairsOf(t.rate)
	for j := range 128 {
		end := (j + 1) * t.rate / 8 // the bit after the window, counted from the first word's highest
		at := (end - 1) / 32
		word := uint64(binary.LittleEndian.Uint32(data[4*((at+words-1)%words):]))<<32 | uint64(binary.LittleEndian.Uint32(data[4*at:]))
		p := &pairs[uint16(word>>((at+1)*32-end))]
		i, o := j/4%4*2+j%2*8, j/16+j%4/2*8
		w[i][o], w[i+1][o] = p[0], p[1]
	}
}

// hadamard transforms every 128 values of x.
func hadamard(x []float32) {
	for ; len(x) > 0; x = x[trellisBlock:] {
		for n := 1; n < trellisBlock; n *= 2 {
			for i := 0; i < trellisBlock; i += 2 * n {
				a, b := x[i:][:n], x[i+n:][:n]
				for j, v := range a {
					a[j], b[j] = v+b[j], v-b[j]
				}
			}
		}
		for i := range x[:trellisBlock] {
			x[i] *= 1 / (8 * math.Sqrt2)
		}
	}
}

// turned is what the tiles take of an input: H * diag(in) * x.
func (t *trellis) turned(x []float32) []float32 {
	z := make([]float32, len(x))
	for i, v := range x {
		z[i] = v * fromF16(binary.LittleEndian.Uint16(t.in[2*i:]))
	}
	hadamard(z)
	if t.rounds {
		var most float32
		for i, v := range z {
			z[i] = fromF16(toF16(v)) // which they are in between
			most = max(most, z[i], -z[i])
		}
		if most > 0 {
			steps(z, 127/most)
		}
	}
	return z
}

// steps rounds x to whole steps, of which there are so many to one.
func steps(x []float32, many float32) {
	for i, v := range x {
		x[i] = float32(math.RoundToEven(float64(v*many))) / many
	}
}

// mulBlock sets y to the block's 128 rows of the matrix times the x that z was turned from.
func (t *trellis) mulBlock(block int, z, y []float32) {
	clear(y)
	var w [trellisTile][trellisTile]float32
	for b := range trellisBlock / trellisTile {
		out := (*[trellisTile]float32)(y[b*trellisTile:])
		for col := range len(z) / trellisTile {
			t.tile(block*trellisBlock/trellisTile+b, col, len(z), &w)
			for i := range w {
				if t.rounds {
					steps(w[i][:], fromF16(toF16(4096*31.7/trellisCodes[(t.rate-trellisLeast)/2].most))/1024)
				}
				v := z[col*trellisTile+i]
				for o := range out {
					out[o] += w[i][o] * v
				}
			}
		}
	}
	t.finish(block, y)
}

func (t *trellis) finish(block int, y []float32) {
	hadamard(y)
	for i := range y {
		y[i] *= fromF16(binary.LittleEndian.Uint16(t.out[2*(block*trellisBlock+i):]))
	}
}

// row writes the weights of row i to dst. It has to make 128 rows for that, so it is slow.
func (t *trellis) row(i int, dst []float32) {
	block, at := i/trellisBlock, i%trellisBlock
	clear(dst)
	var w [trellisTile][trellisTile]float32
	for b := range trellisBlock / trellisTile {
		for col := range len(dst) / trellisTile {
			t.tile(block*trellisBlock/trellisTile+b, col, len(dst), &w)
			for k := range w {
				for o, v := range w[k] {
					if bits.OnesCount(uint(at&(b*trellisTile+o)))%2 == 1 {
						v = -v
					}
					dst[col*trellisTile+k] += v
				}
			}
		}
	}
	hadamard(dst)
	k := fromF16(binary.LittleEndian.Uint16(t.out[2*i:])) * float32(1/(8*math.Sqrt2))
	for j := range dst {
		dst[j] *= k * fromF16(binary.LittleEndian.Uint16(t.in[2*j:]))
	}
}

// packTensor is a tensor of a .basalt file. Its shape has the length of a row first.
type packTensor struct {
	Section string `json:"section"`
	Type    int    `json:"type_id"`
	Shape   []int  `json:"shape"`
	Offset  int    `json:"offset"`
	Bytes   int    `json:"bytes"`

	data []byte
}

const packBF16 = 30 // the pack's number for the type

// readPack gives the tensors of a .basalt file, which is a header of 64 KiB with a table of sections, and the sections. The one
// named meta says in JSON where each tensor is.
func readPack(path string) (map[string]*packTensor, error) {
	data, err := mapFile(path)
	if err != nil {
		return nil, err
	}
	bad := func(what string, args ...any) error { return fmt.Errorf("%s: %s", path, fmt.Sprintf(what, args...)) }
	const head, entry, header = 64, 128, 64 << 10
	if len(data) < header || string(data[:8]) != "BASALTMF" {
		return nil, bad("not a .basalt file")
	}
	version, count := binary.LittleEndian.Uint32(data[8:]), binary.LittleEndian.Uint32(data[12:])
	if size := binary.LittleEndian.Uint64(data[16:]); size != uint64(len(data)) {
		return nil, bad("%d bytes, and its header says %d", len(data), size)
	}
	if version < 2 || version > 3 || data[25] != 0 {
		return nil, bad("unsupported: version %d in %d parts", version, int(data[25])+1)
	}
	if count > (header-head)/entry {
		return nil, bad("damaged: %d sections", count)
	}
	sections := map[string][]byte{}
	for i := range int(count) {
		e := data[head+i*entry:][:entry]
		from, size := binary.LittleEndian.Uint64(e[64:]), binary.LittleEndian.Uint64(e[72:])
		if from > uint64(len(data)) || size > uint64(len(data))-from {
			return nil, bad("damaged: section %d lies outside the file", i)
		}
		sections[string(bytes.TrimRight(e[:64], "\x00"))] = data[from:][:size]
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
		return nil, bad("meta: %v", err)
	}
	if meta.Arch != "museglimmer" || meta.STQ.Codebook != "pair1-w16-v1" || meta.STQ.Order != "pair_major" {
		return nil, bad("unsupported: %q with codebook %q in order %q", meta.Arch, meta.STQ.Codebook, meta.STQ.Order)
	}
	for name, t := range meta.Tensors {
		if t == nil {
			return nil, bad("damaged: %s is empty", name)
		}
		if t.Section == "" {
			t.Section = "gguf"
		}
		s := sections[t.Section]
		if t.Offset < 0 || t.Bytes < 0 || t.Offset > len(s) || t.Bytes > len(s)-t.Offset {
			return nil, bad("damaged: %s lies outside its section", name)
		}
		t.data = s[t.Offset:][:t.Bytes]
	}
	return meta.Tensors, nil
}

// takeTrellis replaces the weights and norms of the layers with those of a pack. The vocabulary's stay as they are.
func (m *muse) takeTrellis(path string) error {
	tensors, err := readPack(path)
	if err != nil {
		return err
	}
	c := m.c
	find := func(name string, shape ...int) *packTensor {
		if err != nil {
			return nil
		}
		t := tensors[name]
		if t == nil {
			err = fmt.Errorf("%s: no tensor %s", path, name)
			return nil
		}
		if !slices.Equal(t.Shape, shape) {
			err = fmt.Errorf("%s: %s has the shape %v, the config calls for %v", path, name, t.Shape, shape)
			return nil
		}
		return t
	}
	weight := func(name string, rows, cols int) (w mat) {
		if t := find(name+".weight", cols, rows); t != nil {
			if w, err = newTrellis(rows, cols, trellisLeast+2*(t.Type-trellisBase), t.data); err != nil {
				err = fmt.Errorf("%s: %s: %w", path, name, err)
			}
		}
		return w
	}
	norm := func(name string, add float32) []float32 {
		t := find(name+".weight", c.Hidden)
		if t == nil {
			return nil
		}
		if t.Type != packBF16 || len(t.data) != 2*c.Hidden {
			err = fmt.Errorf("%s: %s is not in bf16", path, name)
			return nil
		}
		x := make([]float32, c.Hidden)
		for i := range x {
			x[i] = bf16(t.data[2*i:]) + add
		}
		return x
	}
	heads, shared := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	if heads%trellisBlock != 0 || shared%trellisBlock != 0 {
		return fmt.Errorf("%s: heads of %d and %d values can't be cut from a trellis", path, heads, shared)
	}
	for i := range m.layers {
		y, at := &m.layers[i], "blk."+strconv.Itoa(i)+"."
		in := weight(at+"attn_qgkv", 2*(heads+shared), c.Hidden)
		y.o = weight(at+"attn_output", c.Hidden, heads)
		y.open, y.up = weight(at+"ffn_gate", c.Inner, c.Hidden), weight(at+"ffn_up", c.Inner, c.Hidden)
		y.down = weight(at+"ffn_down", c.Hidden, c.Inner)
		y.before, y.after = norm(at+"attn_norm", 1), norm(at+"post_attention_norm", 1)
		y.beforeInner, y.afterDown = norm(at+"ffn_norm", 1), norm(at+"post_ffw_norm", 1)
		if err != nil {
			return err
		}
		y.q, y.gate = in.part(0, heads), in.part(heads, heads)
		y.k, y.v = in.part(2*heads, shared), in.part(2*heads+shared, shared)
	}
	if n := norm("output_norm", 0); err == nil {
		m.norm = n
	}
	return err
}
