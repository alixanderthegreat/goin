package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"unsafe"

	"github.com/alixanderthegreat/goin/cuda"
)

// whisperConfig is the shape of a Whisper checkpoint.
type whisperConfig struct {
	ModelType string `json:"model_type"`
	Act       string `json:"activation_function"`
	Scaled    bool   `json:"scale_embedding"`
	Hidden    int    `json:"d_model"`
	Mels      int    `json:"num_mel_bins"`
	Vocab     int    `json:"vocab_size"`
	Frames    int    `json:"max_source_positions"`
	Size      int    `json:"max_target_positions"`
	EncLayers int    `json:"encoder_layers"`
	EncHeads  int    `json:"encoder_attention_heads"`
	EncInner  int    `json:"encoder_ffn_dim"`
	DecLayers int    `json:"decoder_layers"`
	DecHeads  int    `json:"decoder_attention_heads"`
	DecInner  int    `json:"decoder_ffn_dim"`
}

const whisperHead = 64 // values in a head: the encoder's attention kernel's

func (c *whisperConfig) check() error {
	size := func(n, most int) bool { return n > 0 && n <= most }
	for _, rule := range []struct {
		ok   bool
		what string
	}{
		{c.ModelType == "whisper", "model_type " + c.ModelType},
		{c.Act == "gelu", "activation_function " + c.Act},
		{!c.Scaled, "scale_embedding"},
		{c.Mels == 80 || c.Mels == 128, "num_mel_bins"},
		{c.Frames == windowFrames/2, "max_source_positions"},
		{size(c.Size, 1536), "max_target_positions"}, // the decoder's attention kernel has room for so many keys
		{size(c.Vocab, 1<<20), "vocab_size"},
		{size(c.EncLayers, 1<<8) && size(c.DecLayers, 1<<8), "encoder_layers or decoder_layers"},
		{size(c.EncInner, 1<<16) && size(c.DecInner, 1<<16), "encoder_ffn_dim or decoder_ffn_dim"},
		{size(c.EncHeads, 1<<8) && c.DecHeads == c.EncHeads && c.Hidden == c.EncHeads*whisperHead, "d_model that isn't 64 a head"},
	} {
		if !rule.ok {
			return errors.New("unsupported: " + rule.what)
		}
	}
	return nil
}

// whisper is a Whisper model on a card. It holds one window of sound, and the text written for it so far. Its methods
// must be called one at a time.
//
// The weights are f16, as the larger checkpoints have them, and so are the inputs of products of many rows.
type whisper struct {
	c *whisperConfig
	g *board

	words, places *tensor // on the host: a token's vector, and what is added to it for its place

	conv1, conv2     halfMat
	spots            cuda.Buf
	enc              []whisperBlock
	dec              []whisperBlock
	encNorm, decNorm layerNorm
	head             halfMat

	mels, x, normed, wide, seen cuda.Buf // the encoder's, and the decoder's too, which needs less
	q, k, v                     cuda.Buf // v follows k, and k q
	logits                      cuda.Buf
	row                         []float32
}

type whisperAttention struct {
	norm        layerNorm
	q, k, v, o  halfMat
	keys, value cuda.Buf // the decoder's, kept
}

type whisperBlock struct {
	self     whisperAttention
	cross    whisperAttention // the decoder's, to what was heard
	norm     layerNorm
	up, down halfMat
}

// loadWhisper puts a released checkpoint on a card.
func loadWhisper(dir string, card int) (*whisper, error) {
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c := &whisperConfig{}
	if err = json.Unmarshal(data, c); err == nil {
		err = c.check()
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	l, err := openTensors(dir)
	if err != nil {
		return nil, err
	}
	w := &whisper{c: c, g: &board{}, row: make([]float32, c.Vocab)}
	if err := w.g.open(card, (*cuda.Device).Speech, func() error { w.upload(l); return l.err }); err != nil {
		return nil, err
	}
	return w, nil
}

func (w *whisper) close() error { return w.g.d.Close() }

func (w *whisper) upload(l *loader) {
	g, c, n := w.g, w.c, w.c.Hidden
	u := whisperLoader{l: l, g: g, n: n}
	const enc, dec = "model.encoder.", "model.decoder."
	w.encoder(&u, enc)
	for i := 0; i < c.DecLayers && l.err == nil && g.err == nil; i++ {
		name := dec + "layers." + strconv.Itoa(i)
		b := u.block(name, c.DecInner)
		b.cross = u.attention(name + ".encoder_attn")
		b.self.keys, b.self.value = g.alloc(c.Size*n), g.alloc(c.Size*n)
		b.cross.keys, b.cross.value = g.alloc(c.Frames*n), g.alloc(c.Frames*n)
		w.dec = append(w.dec, b)
	}
	w.decNorm = u.norm(dec + "layer_norm")
	w.words, w.places = l.find(dec+"embed_tokens.weight", c.Vocab, n), l.find(dec+"embed_positions.weight", c.Size, n)
	if l.err != nil {
		return
	}
	w.head = halfMat{out: c.Vocab, in: n, w: g.tensor(l, w.words)}
	// The second convolution's input is twice as long as the rest, and goes where the queries and keys will.
	rows := max(c.Frames, c.Size)
	w.mels, w.x, w.normed, w.seen = g.alloc(c.Mels*windowFrames), g.alloc(rows*n), g.alloc(rows*n), g.alloc(rows*n)
	w.wide = g.alloc(max(rows*max(c.EncInner, c.DecInner, 3*n), windowFrames*3*c.Mels))
	w.q = g.alloc(3 * rows * n)
	w.k, w.v = w.q+cuda.Buf(4*rows*n), w.q+cuda.Buf(8*rows*n)
	w.logits = g.alloc(c.Vocab)
}

// encoder loads what hears, whose tensors' names start with enc.
func (w *whisper) encoder(u *whisperLoader, enc string) {
	c, n := w.c, w.c.Hidden
	w.conv1, w.conv2 = u.matrix(enc+"conv1", n, 3*c.Mels, 3, true), u.matrix(enc+"conv2", n, 3*n, 3, true)
	if t := u.l.find(enc+"embed_positions.weight", c.Frames, n); t != nil {
		w.spots = u.g.floats(t.floats())
	}
	for i := 0; i < c.EncLayers && u.l.err == nil && u.g.err == nil; i++ {
		w.enc = append(w.enc, u.block(enc+"layers."+strconv.Itoa(i), c.EncInner))
	}
	w.encNorm = u.norm(enc + "layer_norm")
}

// whisperLoader puts the parts of a Whisper of width n on a card.
type whisperLoader struct {
	l *loader
	g *board
	n int
}

func (u *whisperLoader) vector(name string, n int) cuda.Buf {
	t := u.l.find(name, 1, n)
	if t == nil {
		return 0
	}
	return u.g.floats(t.floats())
}

func (u *whisperLoader) norm(name string) layerNorm {
	return layerNorm{u.vector(name+".weight", u.n), u.vector(name+".bias", u.n)}
}

// matrix has cols for the last dimension as it is stored, which is not all of in for a convolution.
func (u *whisperLoader) matrix(name string, out, in, cols int, biased bool) halfMat {
	m := halfMat{out: out, in: in}
	if t := u.l.find(name+".weight", out*in/cols, cols); t != nil {
		m.w = u.g.tensor(u.l, t)
	}
	if biased {
		m.b = u.vector(name+".bias", out)
	}
	return m
}

func (u *whisperLoader) attention(name string) whisperAttention {
	n := u.n
	return whisperAttention{norm: u.norm(name + "_layer_norm"), q: u.matrix(name+".q_proj", n, n, n, true), k: u.matrix(name+".k_proj", n, n, n, false),
		v: u.matrix(name+".v_proj", n, n, n, true), o: u.matrix(name+".out_proj", n, n, n, true)}
}

func (u *whisperLoader) block(name string, inner int) whisperBlock {
	return whisperBlock{self: u.attention(name + ".self_attn"), norm: u.norm(name + ".final_layer_norm"),
		up: u.matrix(name+".fc1", inner, u.n, u.n, true), down: u.matrix(name+".fc2", u.n, inner, inner, true)}
}

// openTensors reads the tensors of a checkpoint that isn't packed.
func openTensors(dir string) (*loader, error) {
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	for name, t := range l.tensors {
		if size := map[string]int{"BF16": 2, "F16": 2, "F32": 4}[t.dtype]; size == 0 || len(t.data) != t.rows*t.cols*size {
			return nil, fmt.Errorf("%s: %s has an unsupported type, %s, or the wrong size", t.path, name, t.dtype)
		}
	}
	return l, nil
}

// floats gives a tensor's values, which are bf16, f16 or f32.
func (t *tensor) floats() []float32 { return floatsOf(t.rows, t.cols, t.row) }

// row gives a row's values.
func (t *tensor) row(i int, x []float32) {
	switch t.dtype {
	case "BF16":
		for j := range x {
			x[j] = bf16(t.data[2*(i*t.cols+j):])
		}
	case "F16":
		for j := range x {
			x[j] = fromF16(binary.LittleEndian.Uint16(t.data[2*(i*t.cols+j):]))
		}
	default:
		for j := range x {
			x[j] = math.Float32frombits(binary.LittleEndian.Uint32(t.data[4*(i*t.cols+j):]))
		}
	}
}

// tensor puts a tensor on the card as f16.
func (g *board) tensor(l *loader, t *tensor) cuda.Buf {
	if t.dtype != "F16" {
		return g.halves(t.floats())
	}
	b := g.alloc((t.rows*t.cols + 1) / 2)
	if g.err == nil {
		if len(t.data) > 0 && uintptr(unsafe.Pointer(&t.data[0]))%2 != 0 {
			l.fail("%s: a tensor at an odd place", t.path)
			return b
		}
		g.err = cuda.Upload(b, t.data)
	}
	return b
}

// fromF16 widens a half-precision number.
func fromF16(h uint16) float32 {
	sign, exp, frac := uint32(h>>15)<<31, uint32(h>>10&31), uint32(h&1023)
	switch exp {
	case 0:
		x := float32(frac) / (1 << 24)
		if sign != 0 {
			x = -x
		}
		return x
	case 31:
		exp += 112
	}
	return math.Float32frombits(sign | (exp+112)<<23 | frac<<13)
}

// hear takes a window of [mels][frames]. What was read is forgotten.
func (w *whisper) hear(mels []float32) error {
	if len(mels) != w.c.Mels*windowFrames {
		return fmt.Errorf("%d values in a window, not %d", len(mels), w.c.Mels*windowFrames)
	}
	return w.g.d.Do(func() error {
		g, s, c, rows := w.g, w.g.s, w.c, w.c.Frames
		w.convolve(mels, windowFrames)
		for i := range w.enc {
			b := &w.enc[i]
			w.normalize(&b.self.norm, rows)
			g.gemm(&b.self.q, w.normed, w.q, rows, false)
			g.gemm(&b.self.k, w.normed, w.k, rows, false)
			g.gemm(&b.self.v, w.normed, w.v, rows, false)
			s.Launch(g.k["attn_f16_hd64_tc80"], cuda.Grid{X: (rows + 63) / 64, Y: c.EncHeads, Block: 128},
				w.q, w.k, w.v, w.seen, rows, c.EncHeads, float32(math.Log2E/math.Sqrt(whisperHead)), 0)
			g.gemm(&b.self.o, w.seen, w.x, rows, true)
			w.normalize(&b.norm, rows)
			g.gemm(&b.up, w.normed, w.wide, rows, false)
			g.gelu(w.wide, rows*c.EncInner, 1)
			g.gemm(&b.down, w.wide, w.x, rows, true)
		}
		w.normalize(&w.encNorm, rows)
		for i := range w.dec {
			b := &w.dec[i].cross
			g.gemm(&b.k, w.normed, b.keys, rows, false)
			g.gemm(&b.v, w.normed, b.value, rows, false)
		}
		return s.Sync()
	})
}

// convolve makes the first (frames+1)/2 rows of x from [mels][frames].
func (w *whisper) convolve(mels []float32, frames int) {
	w.neighbours(mels, frames)
	w.add(w.spots, (frames+1)/2)
}

// neighbours makes places of frames, which don't know yet where they are.
func (w *whisper) neighbours(mels []float32, frames int) {
	g, s, c, n, rows := w.g, w.g.s, w.c, w.c.Hidden, (frames+1)/2
	// A convolution is a product with every three neighbours in a row. The second takes every other place.
	spread := func(from cuda.Buf, step, channels, nextChannel, nextFrame int) {
		all := (frames + step - 1) / step * channels * 3
		s.Launch(g.k["audio_im2col_k3"], cuda.Over(all, 256), from, w.wide, frames, step, channels, cuda.Buf(nextChannel), cuda.Buf(nextFrame), cuda.Buf(all))
	}
	s.Upload(w.mels, mels)
	spread(w.mels, 1, c.Mels, frames, 1)
	g.gemm(&w.conv1, w.wide, w.q, frames, false)
	g.gelu(w.q, frames*n, 1)
	spread(w.q, 2, n, 1, n)
	g.gemm(&w.conv2, w.wide, w.x, rows, false)
	g.gelu(w.x, rows*n, 1)
}

// read takes tokens that follow the first at of those read before, and gives the logits after the last, in a slice that
// the next read reuses.
func (w *whisper) read(ids []int, at int) ([]float32, error) {
	c, n, rows := w.c, w.c.Hidden, len(ids)
	if rows == 0 || at < 0 || at+rows > c.Size {
		return nil, fmt.Errorf("%d tokens after %d, with room for %d", rows, at, c.Size)
	}
	x, place := make([]float32, rows*n), make([]float32, n)
	for i, id := range ids {
		if id < 0 || id >= c.Vocab {
			return nil, fmt.Errorf("token id %d is outside the vocabulary of %d", id, c.Vocab)
		}
		w.words.row(id, x[i*n:][:n])
		w.places.row(at+i, place)
		axpy(x[i*n:][:n], place, 1)
	}
	err := w.g.d.Do(func() error {
		s := w.g.s
		s.Upload(w.x, x)
		for i := range w.dec {
			b := &w.dec[i]
			w.look(&b.self, rows, at, at)
			w.normalize(&b.cross.norm, rows)
			w.mul(&b.cross.q, w.normed, w.q, rows)
			w.attend(&b.cross, rows, c.Frames, -1)
			w.think(b, rows)
		}
		w.normalize(&w.decNorm, rows)
		w.mul(&w.head, w.normed+cuda.Buf(4*(rows-1)*n), w.logits, 1)
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(w.row, w.logits)
	})
	return w.row, err
}

// look has rows of x that follow the first at look at those and at each other: at all of them if sees is -1, or, if it is at, at
// none that come later.
func (w *whisper) look(a *whisperAttention, rows, at, sees int) {
	old := cuda.Buf(4 * at * w.c.Hidden)
	w.normalize(&a.norm, rows)
	w.mul(&a.q, w.normed, w.q, rows)
	w.mul(&a.k, w.normed, a.keys+old, rows)
	w.mul(&a.v, w.normed, a.value+old, rows)
	w.attend(a, rows, at+rows, sees)
}

// think is the half of a block that takes every row by itself.
func (w *whisper) think(b *whisperBlock, rows int) {
	w.normalize(&b.norm, rows)
	w.mul(&b.up, w.normed, w.wide, rows)
	w.g.gelu(w.wide, rows*b.up.out, 1)
	w.mul(&b.down, w.wide, w.seen, rows)
	w.add(w.seen, rows)
}

// attend adds to every row of x what its query finds among so many keys. The i-th row sees the first at+i+1 of them, or
// all if at is -1.
func (w *whisper) attend(a *whisperAttention, rows, keys, at int) {
	heads := w.c.Hidden / whisperHead
	w.g.s.Launch(w.g.k["whisper_attn"], cuda.Grid{X: heads, Y: rows, Block: 256},
		w.q, a.keys, a.value, w.seen, heads, whisperHead, keys, at, float32(1/math.Sqrt(whisperHead)))
	w.mul(&a.o, w.seen, w.normed, rows)
	w.add(w.normed, rows)
}

// mul sets y to m times every row of x. The tensor cores' kernel is for many rows.
func (w *whisper) mul(m *halfMat, x, y cuda.Buf, rows int) {
	if rows >= 16 {
		w.g.gemm(m, x, y, rows, false)
		return
	}
	w.g.s.Launch(w.g.k["linear_f16_rows"], cuda.Grid{X: (m.out + 7) / 8, Y: rows, Block: 256}, x, m.w, m.b, y, m.out, m.in)
}

func (w *whisper) add(y cuda.Buf, rows int) {
	n := rows * w.c.Hidden
	w.g.s.Launch(w.g.k["speech_add"], cuda.Over(n, 256), w.x, y, n)
}

func (w *whisper) normalize(n *layerNorm, rows int) {
	w.g.normalize(n, w.x, w.normed, rows, w.c.Hidden, 1e-5)
}
