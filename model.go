package main

import (
	"math"
	"os"
	"strconv"
	"syscall"
	"unsafe"
)

// model is the weights, what it remembers of the sequence, and work space. A token's state is c.Streams
// parallel residual streams of c.Hidden values; each block reads a mix of them and adds to all of them.
type model struct {
	c      *config
	embed  mat
	layers []layer
	ple    *ple
	mixer  hyper
	head   mat
	vision *vision // nil if the checkpoint has none
	mtp    *mtp    // the same

	pictures pictures // what the tokens to come may be of
	spot     spot     // the last token's
	cos, sin []float32
	freq     []float32

	x           []float32 // the streams
	normed      *vec      // the streams, normalized
	low         *vec      // the mixer's low-rank step
	inject      []float32
	in          *vec // a block's input
	out         []float32
	logits      []float32
	probs       []float32 // the router's
	order       []int
	prods       []prod
	gates, ups  []*vec // an active expert's, the shared one last
	shares      []float32
	convolved   []float32 // linear attention's q, k, v
	z, a, b     []float32
	recalled    []float32
	linOut      *vec
	q, iq       []float32
	attnOut     *vec
	chosen      []int
	attnWeights []float32
}

type layer struct {
	lin              *linear
	attn             *attention
	attnMix, moeMix  hyper
	router, sharedIn mat
	gate, up, down   []mat // the experts', then the shared one's
}

func load(dir string) (*model, error) {
	l, err := open(dir)
	if err != nil {
		return nil, err
	}
	return newModel(l)
}

func newModel(l *loader) (*model, error) {
	c := l.c
	m := &model{c: c, spot: noSpot}
	m.embed = l.plain("model.embed_tokens.weight", c.Vocab, c.Hidden)
	m.head = l.weight("lm_head.weight", c.Vocab, c.Hidden)
	m.mixer = newHyper(l, "model.hyper_connection_mixer.", "model.norm.", false)
	for i := 0; i < c.Layers && l.err == nil; i++ {
		at := "model.layers." + strconv.Itoa(i) + "."
		y := newLayer(l, at, c.LayerTypes[i])
		if len(c.PLELayers) == 1 && c.PLELayers[0] == i+1 {
			m.ple = newPLE(l, at+"ple.")
		}
		m.layers = append(m.layers, y)
	}
	if l.tensors["mtp.fc_hidden.weight"] != nil {
		m.mtp = newMTP(l)
	}
	if c.Vision != nil && l.tensors["model.visual.patch_embed.proj.weight"] != nil {
		m.vision = newVision(l)
	}
	l.unused()
	if l.err != nil {
		return nil, l.err
	}

	half := c.rotaryDim / 2
	m.cos, m.sin, m.freq = make([]float32, half), make([]float32, half), make([]float32, half)
	for i := range m.freq {
		m.freq[i] = float32(math.Pow(c.Rope.Theta, -float64(2*i)/float64(c.rotaryDim)))
	}
	m.x, m.normed = make([]float32, c.Streams*c.Hidden), newVec(c.Streams*c.Hidden)
	m.low, m.inject = newVec(c.LowRank), make([]float32, c.Streams)
	m.in, m.out = newVec(c.Hidden), make([]float32, c.Hidden)
	m.logits, m.probs, m.order = make([]float32, c.Vocab), make([]float32, c.Experts), make([]int, c.Experts)
	for i := range m.order {
		m.order[i] = i
	}
	for i := range c.Active + 1 {
		n := c.ExpertDim
		if i == c.Active {
			n = c.SharedDim
		}
		m.gates, m.ups = append(m.gates, newVec(n)), append(m.ups, newVec(n))
	}
	m.shares = make([]float32, c.Active+1)
	values := c.LinValueHeads * c.LinValueDim
	m.convolved = make([]float32, 2*c.LinKeyHeads*c.LinKeyDim+values)
	m.z, m.a, m.b = make([]float32, values), make([]float32, c.LinValueHeads), make([]float32, c.LinValueHeads)
	m.recalled, m.linOut = make([]float32, values), newVec(values)
	m.q, m.attnOut = make([]float32, 2*c.Heads*c.HeadDim), newVec(c.Heads*c.HeadDim)
	m.iq = make([]float32, (c.IndexHeads+1)*c.IndexDim)
	return m, nil
}

func newLayer(l *loader, at, kind string) layer {
	c := l.c
	y := layer{attnMix: newHyper(l, at+"attn_hyper_connection.", at+"input_layernorm.", true),
		moeMix: newHyper(l, at+"mlp_hyper_connection.", at+"post_attention_layernorm.", true)}
	if kind == "linear_attention" {
		y.lin = newLinear(l, at+"linear_attn.")
	} else {
		y.attn = newAttention(l, at+"self_attn.")
	}
	y.router = l.plain(at+"mlp.gate.weight", c.Experts, c.Hidden)
	y.sharedIn = l.plain(at+"mlp.shared_expert_gate.weight", 1, c.Hidden)
	y.gate, y.up, y.down = l.experts(at + "mlp.experts.")
	y.gate = append(y.gate, l.weight(at+"mlp.shared_expert.gate_proj.weight", c.SharedDim, c.Hidden))
	y.up = append(y.up, l.weight(at+"mlp.shared_expert.up_proj.weight", c.SharedDim, c.Hidden))
	y.down = append(y.down, l.weight(at+"mlp.shared_expert.down_proj.weight", c.Hidden, c.SharedDim))
	return y
}

// step feeds one token. It gives the next token's logits if asked to, in a slice the next step reuses.
func (m *model) step(id int, want bool) ([]float32, error) {
	c := m.c
	at, err := m.pictures.next(m.spot, id, c)
	if err != nil {
		return nil, err
	}
	m.spot = at
	for i, f := range m.freq {
		s, co := math.Sincos(float64(float32(at[c.axis(i)]) * f)) // the reference's angle is an f32 product
		m.sin[i], m.cos[i] = float32(s), float32(co)
	}
	m.vector(m.pictures, id, m.x[:c.Hidden])
	for s := 1; s < c.Streams; s++ {
		copy(m.x[s*c.Hidden:], m.x[:c.Hidden])
	}
	if m.ple != nil {
		m.ple.lookup([]int{id}, m.ple.found.f)
		m.ple.found.quantize()
	}
	for i := range m.layers {
		y := &m.layers[i]
		if m.ple != nil && c.PLELayers[0] == i+1 {
			m.ple.add(m)
		}
		m.mix(&y.attnMix)
		if y.lin != nil {
			y.lin.step(m)
		} else {
			y.attn.step(m)
		}
		m.addOut()
		m.mix(&y.moeMix)
		m.experts(y)
		m.addOut()
	}
	if !want {
		return nil, nil
	}
	m.mix(&m.mixer)
	m.head.mul(m.in, m.logits)
	return m.logits, nil
}

// hyper mixes the streams into one input, by a learned weight for every value. A plain model has only its scale: that of the norm
// before a block.
type hyper struct {
	scale    []float32
	down, up mat
	inject   *mat // how much of the block's output each stream gets
}

func newHyper(l *loader, at, plain string, inject bool) hyper {
	n := l.c.Streams * l.c.Hidden
	if l.c.plain {
		return hyper{scale: l.vector(plain+"weight", n, 1)}
	}
	h := hyper{
		scale: l.vector(at+"hc_norm.weight", n, 1),
		down:  l.weight(at+"input_mix_weight_down.weight", l.c.LowRank, n),
		up:    l.weight(at+"input_mix_weight_up.weight", n, l.c.LowRank),
	}
	if inject {
		w := l.plain(at+"block_inject_weight.weight", l.c.Streams, n)
		h.inject = &w
	}
	return h
}

// mix sets m.in to h's mix of the streams, and m.inject.
func (m *model) mix(h *hyper) {
	n, streams := m.c.Hidden, m.c.Streams
	if m.c.plain {
		rmsNorm(m.in.f, m.x, h.scale, m.c.Eps)
		m.in.quantize()
		m.inject[0] = 1
		return
	}
	rmsNorms(m.normed.f, m.x, h.scale, n, m.c.Eps)
	m.normed.quantize()
	m.prods = append(m.prods[:0], prod{&h.down, m.normed, m.low.f})
	if h.inject != nil {
		m.prods = append(m.prods, prod{h.inject, m.normed, m.inject})
	}
	mulAll(m.prods...)
	for i := range m.inject {
		m.inject[i] = 2 * sig(m.inject[i]/float32(streams))
	}
	for i := range m.low.f {
		m.low.f[i] /= float32(streams)
	}
	silu(m.low.f)
	m.low.quantize()
	const width = 128
	par((n+width-1)/width, func(i int) {
		var buf [width]float32
		from, to := i*width, min((i+1)*width, n)
		w, sum := buf[:to-from], m.in.f[from:to]
		clear(sum)
		for s := range streams {
			h.up.mulRows(s*n+from, m.low, w)
			sigmoid(w)
			muladd(sum, w, m.normed.f[s*n+from:s*n+to], 1/float32(streams))
		}
	})
	m.in.quantize()
}

// addOut adds the block's output to every stream.
func (m *model) addOut() {
	for s, k := range m.inject {
		axpy(m.x[s*m.c.Hidden:][:m.c.Hidden], m.out, k)
	}
}

// experts sets m.out to the shared expert's output plus the best few others' for m.in.
func (m *model) experts(y *layer) {
	k, shared := m.c.Active, len(y.gate)-1
	m.prods = append(m.prods[:0], prod{&y.router, m.in, m.probs}, prod{&y.sharedIn, m.in, m.shares[k:]},
		prod{&y.gate[shared], m.in, m.gates[k].f}, prod{&y.up[shared], m.in, m.ups[k].f})
	mulAll(m.prods...)
	m.shares[k] = sig(m.shares[k])
	softmax(m.probs)
	var sum float32
	for i := range k {
		best := i
		for j := i + 1; j < len(m.order); j++ {
			if m.probs[m.order[j]] > m.probs[m.order[best]] {
				best = j
			}
		}
		m.order[i], m.order[best] = m.order[best], m.order[i]
		m.shares[i] = m.probs[m.order[i]]
		sum += m.shares[i]
	}
	m.prods = m.prods[:0]
	for i, e := range m.order[:k] {
		if m.c.NormTopK == nil || *m.c.NormTopK { // on unless turned off, as in the reference
			m.shares[i] /= sum
		}
		m.prods = append(m.prods, prod{&y.gate[e], m.in, m.gates[i].f}, prod{&y.up[e], m.in, m.ups[i].f})
	}
	mulAll(m.prods...)
	for i, g := range m.gates {
		silu(g.f)
		mul(g.f, g.f, m.ups[i].f, 1)
		g.quantize()
	}
	const width = 64
	par((len(m.out)+width-1)/width, func(i int) {
		var buf [width]float32
		sum := m.out[i*width : min((i+1)*width, len(m.out))]
		clear(sum)
		for j, g := range m.gates {
			e := shared
			if j < k {
				e = m.order[j]
			}
			y.down[e].mulRows(i*width, g, buf[:len(sum)])
			axpy(sum, buf[:len(sum)], m.shares[j])
		}
	})
}

// linear is the gated delta rule: each head keeps a keys x values matrix, which fades, is corrected toward
// the token's value at its key, and is read at its query.
type linear struct {
	qkv, z, a, b, o mat
	conv            *conv
	rate, bias      []float32
	scale           []float32
	state           []float32
}

func newLinear(l *loader, at string) *linear {
	c := l.c
	keys, values := c.LinKeyHeads*c.LinKeyDim, c.LinValueHeads*c.LinValueDim
	n := &linear{
		qkv:   l.weight(at+"in_proj_qkv.weight", 2*keys+values, c.Hidden),
		z:     l.weight(at+"in_proj_z.weight", values, c.Hidden),
		a:     l.plain(at+"in_proj_a.weight", c.LinValueHeads, c.Hidden),
		b:     l.plain(at+"in_proj_b.weight", c.LinValueHeads, c.Hidden),
		o:     l.weight(at+"out_proj.weight", c.Hidden, values),
		conv:  newConv(l, at+"conv1d.weight", 2*keys+values, c.LinConv, 1),
		rate:  l.vector(at+"A_log", c.LinValueHeads, 0),
		bias:  l.vector(at+"dt_bias", c.LinValueHeads, 0),
		scale: l.vector(at+"norm.weight", c.LinValueDim, 0),
	}
	for i, v := range n.rate {
		n.rate[i] = float32(-math.Exp(float64(v)))
	}
	if l.err == nil {
		n.state = make([]float32, c.LinValueHeads*c.LinKeyDim*c.LinValueDim)
	}
	return n
}

func (n *linear) step(m *model) {
	c := m.c
	kd, vd, keys := c.LinKeyDim, c.LinValueDim, c.LinKeyHeads*c.LinKeyDim
	m.prods = append(m.prods[:0], prod{&n.qkv, m.in, n.conv.next()}, prod{&n.z, m.in, m.z},
		prod{&n.a, m.in, m.a}, prod{&n.b, m.in, m.b})
	mulAll(m.prods...)
	each := c.LinValueHeads / c.LinKeyHeads
	par(c.LinKeyHeads, func(h int) {
		q := n.conv.at(m.convolved, h*kd, kd)
		k := n.conv.at(m.convolved, keys+h*kd, kd)
		unit := func(x []float32) float32 { return float32(1 / math.Sqrt(float64(dot(x, x))+1e-6)) }
		qs, ks := unit(q)/float32(math.Sqrt(float64(kd))), unit(k)
		for i := range q {
			q[i] *= qs
			k[i] *= ks
		}
		for v := h * each; v < (h+1)*each; v++ {
			value := n.conv.at(m.convolved, 2*keys+v*vd, vd)
			recalled, out := m.recalled[v*vd:][:vd], m.linOut.f[v*vd:][:vd]
			state := n.state[v*kd*vd:][:kd*vd]
			rise := math.Log1p(math.Exp(float64(m.a[v] + n.bias[v])))
			keep, beta := float32(math.Exp(float64(n.rate[v])*rise)), sig(m.b[v])
			clear(recalled)
			for i := range kd {
				stateRow(state[i*vd:][:vd], recalled, recalled, keep, 0, k[i])
			}
			for i := range value {
				value[i] = (value[i] - recalled[i]) * beta
			}
			clear(out)
			for i := range kd {
				stateRow(state[i*vd:][:vd], value, out, 1, k[i], q[i])
			}
			gate := m.z[v*vd:][:vd]
			if c.OutputGate == "silu" {
				silu(gate)
			} else {
				sigmoid(gate)
			}
			rmsNorm(out, out, n.scale, c.Eps)
			mul(out, out, gate, 1)
		}
	})
	m.linOut.quantize()
	n.o.mul(m.linOut, m.out)
}

// conv is a causal convolution of every channel with its own weights, then silu. It keeps the last inputs.
type conv struct {
	w    [][]float32 // by age, then channel
	past [][]float32 // a ring
	gap  int
	now  int
}

func newConv(l *loader, name string, channels, size, gap int) *conv {
	m := l.plain(name, channels, size)
	if l.err != nil {
		return nil
	}
	v := &conv{gap: gap, past: make([][]float32, (size-1)*gap+1), w: make([][]float32, size)}
	for i := range v.past {
		v.past[i] = make([]float32, channels)
	}
	for i := range v.w {
		v.w[i] = make([]float32, channels)
	}
	row := make([]float32, size)
	for i := range channels {
		m.row(i, row)
		for j, x := range row {
			v.w[size-1-j][i] = x
		}
	}
	return v
}

// next is where the next input goes.
func (v *conv) next() []float32 {
	v.now = (v.now + 1) % len(v.past)
	return v.past[v.now]
}

// at computes n channels from first on into their place in dst, and gives them.
func (v *conv) at(dst []float32, first, n int) []float32 {
	dst = dst[first:][:n]
	clear(dst)
	for age, w := range v.w {
		x := v.past[(v.now-age*v.gap+len(v.past))%len(v.past)]
		muladd(dst, w[first:][:n], x[first:][:n], 1)
	}
	silu(dst)
	return dst
}

func rmsNorm(dst, x, scale []float32, eps float64) {
	mul(dst, x, scale, float32(1/math.Sqrt(float64(dot(x, x))/float64(len(x))+eps)))
}

// rmsNorms normalizes each n values of x on their own.
func rmsNorms(dst, x, scale []float32, n int, eps float64) {
	for i := 0; i < len(x); i += n {
		rmsNorm(dst[i:i+n], x[i:i+n], scale[i:i+n], eps)
	}
}

// ple adds features of the last few tokens, looked up by hash in a table too large for memory.
type ple struct {
	c              *config
	mul, off, size []int64
	table          []shard
	key, value     mat
	normKey        []float32
	normQuery      []float32
	normConv       []float32
	conv           *conv
	recent         []int // newest first, all end tokens at the start
	found          *vec
	keys, queries  []float32
	values, gated  []float32
}

func newPLE(l *loader, at string) *ple {
	c := l.c
	n, heads := c.Streams*c.Hidden, (c.NGram-1)*c.NGramHeads
	p := &ple{
		c:         c,
		mul:       l.ints(at+"ple_embedding.layer_multipliers", c.NGram),
		off:       l.ints(at+"ple_embedding.ngram_heads_offsets", heads),
		size:      l.ints(at+"ple_embedding.ngram_heads_vocab_sizes", heads),
		table:     l.ngramTable(at+"ple_embedding.ngram_embedding.", c.PLEDim/heads),
		key:       l.weight(at+"key_proj.weight", n, c.PLEDim),
		value:     l.weight(at+"value_proj.weight", c.Hidden, c.PLEDim),
		normKey:   l.vector(at+"norm_key.weight", n, 1),
		normQuery: l.vector(at+"norm_query.weight", n, 1),
		normConv:  l.vector(at+"norm_conv.weight", n, 1),
		conv:      newConv(l, at+"conv1d.weight", n, c.PLEConv, c.NGram),
	}
	if l.err != nil {
		return nil
	}
	rows := int64(0)
	for i := range p.table {
		rows += int64(p.table[i].rows)
		p.table[i].adviseRandom()
	}
	for i, size := range p.size {
		if size <= 0 || p.off[i] < 0 || size > rows || p.off[i] > rows-size {
			l.fail("%s: n-gram head %d lies outside the table's %d rows", l.dir, i, rows)
			return nil
		}
	}
	p.recent = make([]int, c.NGram)
	for i := range p.recent {
		p.recent[i] = c.eos[0]
	}
	p.found, p.keys, p.queries = newVec(c.PLEDim), make([]float32, n), make([]float32, n)
	p.values, p.gated = make([]float32, c.Hidden), make([]float32, n)
	return p
}

// adviseRandom stops the kernel reading ahead: the rows wanted are nowhere near each other.
func (s *shard) adviseRandom() { advise(s.bytes(0, s.rows), syscall.MADV_RANDOM) }

// bytes is n rows as they are in the file.
func (s *shard) bytes(first, n int) []byte {
	if s.bf == nil {
		return unsafe.Slice((*byte)(unsafe.Pointer(&s.f[first*s.cols])), 4*n*s.cols)
	}
	return s.bf[2*first*s.cols:][:2*n*s.cols]
}

// advise tells the system about the pages that a mapped b is in. It is only a hint, so a failure costs nothing.
func advise(b []byte, what int) {
	page := os.Getpagesize()
	before := int(uintptr(unsafe.Pointer(&b[0]))) & (page - 1)
	syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Pointer(&b[0]))-uintptr(before), uintptr(before+len(b)), uintptr(what))
}

// place finds the row for a head of the table and the last of words, which has at least the NGram-1 before it too.
func (p *ple) place(words []int, h int) (*shard, int) {
	last := len(words) - 1
	mix, ended := int64(words[last])*p.mul[0], false
	for age := 1; age < h/p.c.NGramHeads+2; age++ {
		t := words[last-age]
		if ended = ended || t == p.c.eos[0]; ended { // nothing is seen across an end token
			t = p.c.eos[0]
		}
		mix ^= int64(t) * p.mul[age]
	}
	row := int((mix%p.size[h]+p.size[h])%p.size[h] + p.off[h])
	i := 0
	for ; row >= p.table[i].rows; i++ {
		row -= p.table[i].rows
	}
	return &p.table[i], row
}

// after gives the tokens that ids need before them, and ids.
func (p *ple) after(recent, ids []int) []int {
	words := make([]int, 0, len(recent)-1+len(ids))
	for i := len(recent) - 2; i >= 0; i-- {
		words = append(words, recent[i])
	}
	for _, id := range ids {
		words = append(words, p.c.word(id))
	}
	return words
}

// lookup reads the n-gram features of ids, which come next, a row a token. It does so in parallel because each is likely a
// disk read.
func (p *ple) lookup(ids []int, found []float32) {
	n, heads, width := p.c.NGram, len(p.size), p.c.PLEDim/len(p.size)
	words := p.after(p.recent, ids)
	read := func(i, h int) {
		s, row := p.place(words[:n+i], h)
		s.row(row, found[i*p.c.PLEDim+h*width:][:width])
	}
	if len(ids) < heads {
		par(len(ids)*heads, func(k int) { read(k/heads, k%heads) })
	} else {
		par(len(ids), func(i int) {
			for h := range heads {
				read(i, h)
			}
		})
	}
	for i := range p.recent {
		p.recent[i] = words[len(words)-1-i]
	}
}

// expect has the system begin to read from the disk what lookup will want for the tokens of words from the one at first on.
func (p *ple) expect(words []int, first int, enough func() bool) {
	for i := first; i < len(words) && !enough(); i++ {
		for h := range p.size {
			s, row := p.place(words[:i+1], h)
			advise(s.bytes(row, 1), syscall.MADV_WILLNEED)
		}
	}
}

func (p *ple) add(m *model) {
	n, eps := p.c.Hidden, p.c.Eps
	mulAll(prod{&p.key, p.found, p.keys}, prod{&p.value, p.found, p.values})
	rmsNorms(p.keys, p.keys, p.normKey, n, eps)
	rmsNorms(p.queries, m.x, p.normQuery, n, eps)
	for i := 0; i < len(m.x); i += n {
		g := float64(dot(p.keys[i:i+n], p.queries[i:i+n])) / math.Sqrt(float64(n))
		if g != 0 {
			g = math.Copysign(math.Sqrt(max(math.Abs(g), 1e-6)), g)
		}
		clear(p.gated[i : i+n])
		axpy(p.gated[i:i+n], p.values, sig(float32(g)))
	}
	axpy(m.x, p.gated, 1)
	rmsNorms(p.conv.next(), p.gated, p.normConv, n, eps)
	axpy(m.x, p.conv.at(p.gated, 0, len(m.x)), 1)
}
