package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/alixanderthegreat/goin/cuda"
)

// muse_make.go: Muse Glimmer's own weights made into trellises, as a .basalt file that takeTrellis reads.
//
// A sample of text goes through the int4 model one layer at a time, and the inputs that a layer's matrices get make their gram matrices.
// trellis_card.go then writes the matrices. Each finished layer is a file, so that a later run goes on where one stopped.

// museMaker is what the layers share.
type museMaker struct {
	c       *museConfig
	source  *loader // the weights as they were trained
	teacher *muse   // the int4 model that gives the inputs
	index   int     // of the card, or less than 0 for none
	rates   [][]int // for each layer, those of its matrices
	dir     string  // where the finished layers go
	states  []float32
	segment int // the tokens of a text
	fit     *fitCard
	grams   map[string]*museGram
	sums    map[string]*gram // the same, without a card
}

// museGram adds up one kind of inputs.
type museGram struct {
	n             int
	sum           cuda.Buf
	halves, whole cuda.Buf // a batch on its side
	held, count   int
	by            float32 // brings the inputs near to 1, for f16
}

// makeMatrix is one of a layer's matrices: its name in a pack, the inputs it gets, and the tensors that it is made of.
type makeMatrix struct {
	name, inputs string
	rows, cols   int
	parts        []string
}

func (c *museConfig) matrices() []makeMatrix {
	heads, shared := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	return []makeMatrix{
		{"attn_qgkv", "in", 2 * (heads + shared), c.Hidden, []string{"self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj", "self_attn.v_proj"}},
		{"attn_output", "out", c.Hidden, heads, []string{"self_attn.o_proj"}},
		{"ffn_gate", "pair", c.Inner, c.Hidden, []string{"mlp.gate_proj"}},
		{"ffn_up", "pair", c.Inner, c.Hidden, []string{"mlp.up_proj"}},
		{"ffn_down", "down", c.Hidden, c.Inner, []string{"mlp.down_proj"}},
	}
}

// museNorms are a pack's names for the norms of a layer, and the checkpoint's.
var museNorms = [][2]string{{"attn_norm", "input_layernorm"}, {"post_attention_norm", "post_attention_layernorm"},
	{"ffn_norm", "pre_feedforward_layernorm"}, {"post_ffw_norm", "post_feedforward_layernorm"}}

func (w *makeMatrix) bytes(rate int) int { return w.rows*w.cols/128*rate + 2*(w.rows+w.cols) }

// makeMuse is the command.
func makeMuse(args []string) error {
	f := flag.NewFlagSet("make", flag.ContinueOnError)
	teacher := f.String("teacher", "", "the directory of Meta's int4 model, whose layers the text goes through")
	text := f.String("text", "", "a directory with *.utf8 files to sample")
	like := f.String("like", "", "a .basalt file, to give each matrix the bits it has there")
	rates := f.String("rates", "", "or a JSON file with five numbers for each layer: sixteenths of a bit for qgkv, output, gate, up and down")
	gpu := f.Int("gpu", 0, "the card, or -1 to do it all on the processor, which takes a day or more")
	segments := f.Int("segments", 160, "how many texts of 2048 tokens")
	limit := f.Duration("for", 0, "start no layer after this long")
	if err := f.Parse(args); err != nil {
		return err
	}
	if f.NArg() != 2 || *teacher == "" || *text == "" || (*like == "") == (*rates == "") {
		return errors.New("usage: goin make -teacher INT4 -text DIR (-like PACK | -rates FILE) [flags] SRC DST.basalt")
	}
	src, dst := f.Arg(0), f.Arg(1)
	if _, err := os.Lstat(dst); err == nil {
		return fmt.Errorf("%s is there already", dst)
	}
	m, err := loadMuse(*teacher)
	if err != nil {
		return err
	}
	k := &museMaker{c: m.c, teacher: m, index: *gpu, segment: 2048, dir: dst + ".parts"}
	if k.source, err = openFiles(src); err != nil {
		return err
	}
	if *like != "" {
		k.rates, err = ratesOf(*like, m.c)
	} else {
		k.rates, err = readRates(*rates, m.c)
	}
	if err != nil {
		return err
	}
	t, err := loadMuseTokenizer(*teacher)
	if err != nil {
		return err
	}
	ids, err := museSample(t, *text, *segments, k.segment)
	if err != nil {
		return err
	}
	if err := k.plan(ids); err != nil {
		return err
	}
	done, err := k.run(ids, *limit)
	if err != nil || !done {
		return err
	}
	return k.join(dst)
}

// ratesOf reads them from a pack.
func ratesOf(path string, c *museConfig) (all [][]int, err error) {
	p, err := openPack(path)
	if err != nil {
		return nil, err
	}
	for i := range c.Layers {
		var some []int
		for _, w := range c.matrices() {
			t := p.find(fmt.Sprintf("blk.%d.%s.weight", i, w.name), w.cols, w.rows)
			if t == nil {
				return nil, p.err
			}
			some = append(some, trellisLeast+2*(t.Type-packTrellis))
		}
		all = append(all, some)
	}
	return all, checkRates(all, c)
}

func readRates(path string, c *museConfig) (all [][]int, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(b, &all); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return all, checkRates(all, c)
}

func checkRates(all [][]int, c *museConfig) error {
	if len(all) != c.Layers {
		return fmt.Errorf("rates for %d layers, and the model has %d", len(all), c.Layers)
	}
	for i, some := range all {
		if len(some) != len(c.matrices()) {
			return fmt.Errorf("layer %d: %d rates, want %d", i, len(some), len(c.matrices()))
		}
		for _, r := range some {
			if r < seekLeast || r > trellisMost || r%2 != 0 {
				return fmt.Errorf("layer %d: rate %d, want an even one from %d to %d", i, r, seekLeast, trellisMost)
			}
		}
	}
	return nil
}

// museSample gives count texts of n tokens from a directory's files: more from the larger ones, but not in proportion, and from all over
// each. Every other one is a chat.
func museSample(t *tokenizer, dir string, count, n int) (ids []int, err error) {
	paths, err := filepath.Glob(filepath.Join(dir, "*.utf8"))
	if err != nil {
		return nil, err
	}
	var texts []string
	var shares []float64
	sum := 0.0
	for _, path := range paths {
		b, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		texts, shares = append(texts, string(b)), append(shares, math.Sqrt(float64(len(b))))
		sum += shares[len(shares)-1]
	}
	var all [][]int
	for i, text := range texts {
		many := max(1, int(float64(count)*shares[i]/sum+1))
		for k := range many {
			at := len(text) / many * k
			piece := strings.ToValidUTF8(text[at:min(len(text), at+12*n)], "")
			some := t.text(nil, piece)
			if k%2 == 1 {
				if some, err = museTalk(t, piece, k); err != nil {
					return nil, err
				}
			}
			if len(some) >= n {
				all = append(all, some[:n])
			}
		}
	}
	rand.New(rand.NewPCG(1, 1)).Shuffle(len(all), func(i, j int) { all[i], all[j] = all[j], all[i] })
	if len(all) < count {
		return nil, fmt.Errorf("%s has %d texts of %d tokens, want %d", dir, len(all), n, count)
	}
	return slices.Concat(all[:count]...), nil
}

// museTalk makes a chat of a text, in turns of several lengths.
func museTalk(t *tokenizer, text string, seed int) ([]int, error) {
	c, r := &chat{}, rand.New(rand.NewPCG(uint64(seed), 2))
	runes := []rune(text)
	for turn := 0; len(runes) > 0; turn++ {
		role, most := "user", 600
		if turn%2 == 1 {
			role, most = "assistant", 3000
		}
		many := min(len(runes), 50+r.IntN(most))
		said, err := json.Marshal(string(runes[:many]))
		if err != nil {
			return nil, err
		}
		c.Messages = append(c.Messages, message{Role: role, Content: said})
		runes = runes[many:]
	}
	ids, _, err := t.musePrompt(c, "2026-01-01")
	return ids, err
}

// plan makes sure that the finished layers, if there are any, are of the same work.
func (k *museMaker) plan(ids []int) error {
	b, err := json.Marshal(map[string]any{"rates": k.rates, "tokens": ids})
	if err != nil {
		return err
	}
	if err := os.MkdirAll(k.dir, 0o777); err != nil {
		return err
	}
	path := filepath.Join(k.dir, "plan.json")
	was, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return os.WriteFile(path, b, 0o666)
	}
	if err == nil && string(was) != string(b) {
		return fmt.Errorf("%s is of other rates or another text", k.dir)
	}
	return err
}

func (k *museMaker) path(layer int) string { return filepath.Join(k.dir, fmt.Sprintf("%03d", layer)) }

func (k *museMaker) finished(layer int) bool {
	_, err := os.Stat(k.path(layer))
	return err == nil
}

// run makes the layers that aren't finished yet, and says whether all are.
func (k *museMaker) run(ids []int, limit time.Duration) (done bool, err error) {
	if k.index < 0 {
		return k.runSlow(ids, limit)
	}
	c, start := k.c, time.Now()
	last := -1
	for i := range c.Layers {
		if !k.finished(i) {
			last = i
		}
	}
	if last < 0 {
		return true, nil
	}
	k.states = make([]float32, len(ids)*c.Hidden)
	par(len(ids), func(i int) {
		row := k.states[i*c.Hidden:][:c.Hidden]
		k.teacher.embed.row(ids[i], row)
		rmsNorm(row, row, k.teacher.ones[:c.Hidden], c.Eps)
	})
	most, cols, rows := 0, 0, 0
	for _, w := range c.matrices() {
		most, cols, rows = max(most, w.rows*w.cols), max(cols, w.cols), max(rows, w.rows)
	}
	if k.fit, err = newFitCard(k.index, most, rows, cols); err != nil {
		return false, err
	}
	defer func() { err = errors.Join(err, k.fit.d.Close()) }()
	if err := k.fit.d.Do(k.gramRoom); err != nil {
		return false, err
	}
	for i := 0; i <= last; i++ {
		if limit > 0 && time.Since(start) > limit && !k.finished(i) {
			fmt.Printf("stopped before layer %d: the same command goes on from there\n", i)
			return false, nil
		}
		begun := time.Now()
		if err := k.feed(i, !k.finished(i)); err != nil {
			return false, fmt.Errorf("layer %d: %w", i, err)
		}
		if k.finished(i) {
			continue
		}
		fed := time.Since(begun)
		said, err := k.layer(i)
		if err != nil {
			return false, fmt.Errorf("layer %d: %w", i, err)
		}
		fmt.Printf("layer %d in %.0f s (%.0f s for the inputs):%s\n", i, time.Since(begun).Seconds(), fed.Seconds(), said)
	}
	return true, nil
}

func (k *museMaker) gramRoom() error {
	k.grams = map[string]*museGram{}
	for _, w := range k.c.matrices() {
		if k.grams[w.inputs] == nil {
			k.grams[w.inputs] = &museGram{n: w.cols, sum: k.fit.alloc(w.cols * w.cols),
				halves: k.fit.alloc(fitBatch * w.cols / 2), whole: k.fit.alloc(fitBatch * w.cols)}
		}
	}
	return k.fit.err
}

// feed takes the states through a layer, and makes the gram matrices of what its matrices get if asked to.
func (k *museMaker) feed(layer int, count bool) (err error) {
	const batch = museRows
	c := k.c
	g, err := newMuseCard(k.teacher, k.index, layer, layer+1, pagesOf(k.segment)*pageTokens, pagesOf(k.segment)*pageTokens, batch, false)
	if err != nil {
		return err
	}
	all := &museCards{parts: []*museCard{g}, rows: batch}
	defer func() { err = errors.Join(err, all.close()) }()
	q, err := all.open()
	if err != nil {
		return err
	}
	q.placeAll()
	var failed error
	if count {
		for _, s := range k.grams {
			s.held, s.count, s.by = 0, 0, 0
		}
		g.watch = func(_ *museCardLayer, inputs string, x cuda.Buf, cols, n int) {
			if failed == nil {
				failed = k.add(g.s, k.grams[inputs], x, n)
			}
		}
	}
	return g.d.Do(func() error {
		if count {
			for _, s := range k.grams {
				g.s.Clear(s.sum, s.n*s.n)
			}
		}
		for at := 0; at < len(k.states)/c.Hidden; at += batch {
			if at%k.segment == 0 {
				if err := q.reset(); err != nil {
					return err
				}
			}
			if err := q.use(0); err != nil {
				return err
			}
			part := k.states[at*c.Hidden:][:batch*c.Hidden]
			q.wrote(0, q.at[0]+batch)
			if err := q.layers(0, batch, 0, part, 0); err != nil {
				return err
			}
			if err := errors.Join(failed, g.s.Sync()); err != nil {
				return err
			}
			q.at[0] += batch
			if err := q.passOn(0, batch, part); err != nil {
				return err
			}
		}
		return nil
	})
}

// add takes n more inputs into a gram matrix.
func (k *museMaker) add(s *cuda.Stream, g *museGram, x cuda.Buf, n int) error {
	if g.by == 0 {
		if err := s.Sync(); err != nil {
			return err
		}
		some := make([]float32, n*g.n)
		if err := cuda.Download(some, x); err != nil {
			return err
		}
		size := math.Sqrt(float64(dot(some, some)) / float64(len(some)))
		if !(size > 0) || math.IsInf(size, 0) {
			return fmt.Errorf("inputs of the size %v", size)
		}
		g.by = float32(1 / size)
	}
	s.Launch(k.fit.k["trellis_turn"], cuda.Grid{X: (g.n + 255) / 256, Y: n, Block: 256}, x, g.n, g.by, g.halves, g.whole, fitBatch, g.held)
	g.count += n
	if g.held += n; g.held == fitBatch {
		k.fit.addTo(s, g.sum, g.halves, g.whole, g.n)
		g.held = 0
	}
	return nil
}

// weights gives a matrix as it was trained.
func (k *museMaker) weights(layer int, w makeMatrix) ([]float32, error) {
	c, x := k.c, make([]float32, 0, w.rows*w.cols)
	for _, name := range w.parts {
		rows := w.rows
		switch name {
		case "self_attn.q_proj", "self_attn.gate_proj":
			rows = c.Heads * c.HeadDim
		case "self_attn.k_proj", "self_attn.v_proj":
			rows = c.KVHeads * c.HeadDim
		}
		m := k.source.view(fmt.Sprintf("model.layers.%d.%s.weight", layer, name), rows, w.cols)
		if k.source.err != nil {
			return nil, k.source.err
		}
		x = append(x, m.floats()...)
	}
	return x, nil
}

// layer makes a layer's matrices, and says how far the products of each are off.
func (k *museMaker) layer(layer int) (said string, err error) {
	f, err := os.Create(k.path(layer) + ".new")
	if err != nil {
		return "", err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	var g *gram
	had := ""
	for i, w := range k.c.matrices() {
		if k.index < 0 {
			g = k.sums[w.inputs]
		} else if w.inputs != had {
			on := k.grams[w.inputs]
			g, had = &gram{n: w.cols, sum: make([]float32, w.cols*w.cols), count: on.count}, w.inputs
			if err := k.fit.d.Do(func() error { return cuda.Download(g.sum, on.sum) }); err != nil {
				return "", err
			}
		}
		x, err := k.weights(layer, w)
		if err != nil {
			return "", err
		}
		fit, err := newTrellisFit(x, w.rows, w.cols, k.rates[layer][i], uint64(layer)<<8|uint64(i))
		if err != nil {
			return "", fmt.Errorf("%s: %w", w.name, err)
		}
		fit.fitScale()
		var data []byte
		var off float64
		if k.index < 0 {
			if err = fit.factor(fit.turned(g)); err == nil {
				data, off = fit.write(0, w.rows/trellisBlock, g)
			}
		} else {
			inner, turned := fit.inners(), fit.turned(g)
			err = k.fit.d.Do(func() (err error) {
				data, off, err = k.fit.write(fit, inner, turned, k.grams[w.inputs].sum, g)
				return err
			})
		}
		if err != nil {
			return "", fmt.Errorf("%s: %w", w.name, err)
		}
		if _, err := f.Write(data); err != nil {
			return "", err
		}
		said += fmt.Sprintf(" %s %.2e", w.name, off)
	}
	if err := errors.Join(f.Sync(), os.Rename(f.Name(), k.path(layer))); err != nil {
		return "", err
	}
	return said, nil
}

// join writes the pack from the finished layers.
func (k *museMaker) join(dst string) (err error) {
	const header, align = 64 << 10, 4096
	c := k.c
	tensors, at := map[string]*packTensor{}, 0
	type piece struct {
		at   int
		data []byte
	}
	var pieces []piece
	put := func(name string, kind int, data []byte, shape ...int) {
		at = (at + align - 1) / align * align
		tensors[name+".weight"] = &packTensor{Section: "weights", Type: kind, Shape: shape, Offset: at, Bytes: len(data)}
		pieces = append(pieces, piece{at, data})
		at += len(data)
	}
	vector := func(name, from string) error {
		t := k.source.tensors[from+".weight"]
		if t == nil || t.dtype != "BF16" || len(t.data) != 2*c.Hidden {
			return fmt.Errorf("%s: no %s of %d values in bf16", k.source.dir, from, c.Hidden)
		}
		put(name, packBF16, t.data, c.Hidden)
		return nil
	}
	for i := range c.Layers {
		data, err := mapFile(k.path(i))
		if err != nil {
			return err
		}
		blk := "blk." + strconv.Itoa(i) + "."
		for j, w := range c.matrices() {
			rate := k.rates[i][j]
			size := w.bytes(rate)
			if len(data) < size {
				return fmt.Errorf("%s is too short", k.path(i))
			}
			put(blk+w.name, packTrellis+(rate-trellisLeast)/2, data[:size], w.cols, w.rows)
			data = data[size:]
		}
		for _, n := range museNorms {
			if err := vector(blk+n[0], fmt.Sprintf("model.layers.%d.%s", i, n[1])); err != nil {
				return err
			}
		}
	}
	if err := vector("output_norm", "model.norm"); err != nil {
		return err
	}
	meta, err := json.Marshal(map[string]any{"arch": "museglimmer", "made_by": "goin", "tensors": tensors,
		"stq": map[string]string{"codebook": "pair1-w16-v1", "tile_order": "pair_major"}})
	if err != nil {
		return err
	}
	body := header + (len(meta)+align-1)/align*align
	head := make([]byte, header)
	copy(head, "BASALTMF")
	binary.LittleEndian.PutUint32(head[8:], 2)
	binary.LittleEndian.PutUint32(head[12:], 2)
	binary.LittleEndian.PutUint64(head[16:], uint64(body+at))
	for i, s := range []struct {
		name     string
		at, size int
	}{{"meta", header, len(meta)}, {"weights", body, at}} {
		e := head[64+128*i:]
		copy(e, s.name)
		binary.LittleEndian.PutUint64(e[64:], uint64(s.at))
		binary.LittleEndian.PutUint64(e[72:], uint64(s.size))
	}
	f, err := os.Create(dst + ".new")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	if _, err := f.Write(append(head, meta...)); err != nil {
		return err
	}
	for _, p := range pieces {
		if _, err := f.WriteAt(p.data, int64(body+p.at)); err != nil {
			return err
		}
	}
	return errors.Join(f.Sync(), os.Rename(f.Name(), dst))
}
