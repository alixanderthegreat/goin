package main

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/alixanderthegreat/goin/cuda"
)

const (
	soundBands   = 80
	soundAhead   = 3    // the tokens that a token's sound depends on after it
	soundRecent  = 100  // the frames, two for a token, that a voice remembers beside its sample
	soundMost    = 60   // the frames of a piece
	voiceLongest = 1500 // and of a voice's sample: 30 s
	soundSteps   = 10   // from noise to a spectrum
	soundGuide   = 0.7  // how far to go from what it would be without the words
)

// sounder makes sound of sound tokens, as MiniCPM-o's token2wav does: a flow makes a spectrum of them in a few steps, in a voice it has a
// sample of, and a vocoder makes that heard. tools/sound_pack.py makes its file. It is on a card with other parts, and uses its memory and
// stream.
type sounder struct {
	g     *board
	mu    sync.Mutex // for one turn at a time
	n     int        // values in a row
	inner int
	vocoder

	tokens []float32 // the vector of every sound token, on the host
	voices map[string]*soundVoice
	voice  *soundVoice // whose sample it has read, or nil
	most   int         // the frames of the longest sample
	noise  []float32

	embeds       [2]soundEmbed // for the tokens, and for the frames they become
	ahead, after halfMat       // the convolutions that look at the next tokens
	grow         halfMat       // two frames of a token
	layers       [2][]soundLayer
	out          layerNorm
	toMels       halfMat

	in, final halfMat
	blocks    []soundBlock
	times     []float32 // the steps' lengths
	shifts    cuda.Buf  // by step, nine rows for every block and two for the end
	kv        cuda.Buf  // by step, block, keys or values, and with or without the words
	past      cuda.Buf  // the convolutions' last rows, by step, block, convolution, and with or without the words
	voicePast cuda.Buf  // and those after the sample
	early     [3]cuda.Buf
	earlyPast [3]cuda.Buf
	start     [2]places // where the sample's keys are: of tokens, and of frames

	x, normed, q, k, v, seen, wide, at cuda.Buf
	rows                               int
}

// soundVoice is a voice to speak with, as its sample gives it.
type soundVoice struct {
	tokens    []int     // the sample's sound tokens, and the first of them again to look at
	mels      []float32 // its spectrum
	frames    int       // of that
	speaker   []float32 // what the voice adds to a frame
	recording []float32 // the sample itself, or nil
}

const defaultVoice = "default"

type soundEmbed struct {
	w    halfMat
	norm layerNorm
}

type soundLayer struct {
	norm1, norm2 layerNorm
	q, k, v, o   halfMat
	u, w, far    cuda.Buf // the biases, and what every distance gives
	up, down     halfMat
	keys, values cuda.Buf
}

type soundBlock struct {
	q, k, v, o, up, down halfMat
	qNorm, kNorm, norm   layerNorm
	conv                 [2]halfMat
}

// places are the rows of a buffer that hold what a sequence remembers, in its order.
type places struct {
	rows []int
	room int
}

// take gives n free rows to what comes next.
func (p *places) take(n int) ([]int, error) {
	used := make([]bool, p.room)
	for _, i := range p.rows {
		used[i] = true
	}
	var free []int
	for i := 0; i < p.room && len(free) < n; i++ {
		if !used[i] {
			free = append(free, i)
		}
	}
	if len(free) < n {
		return nil, fmt.Errorf("no room for %d more rows beside %d", n, len(p.rows))
	}
	p.rows = append(append([]int(nil), p.rows...), free...)
	return free, nil
}

// trim forgets what is neither among the first nor the last.
func (p *places) trim(first, last int) {
	if n := len(p.rows); n > first+last {
		p.rows = append(append([]int(nil), p.rows[:first]...), p.rows[n-last:]...)
	}
}

const soundPart = "flow."

// loadSounder puts the sound model of dir on a card. It gives nil if there is none. The voice in dir is the default one, and every file in the
// folder voices is another, by its name.
func loadSounder(dir, voices string, on *board, steps int) (*sounder, error) {
	paths, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil || len(paths) == 0 {
		return nil, err
	}
	l, err := openTensors(dir)
	if err != nil {
		return nil, err
	}
	words := l.tensors[soundPart+"input_embedding.weight"]
	ffn := l.tensors[soundPart+"encoder.encoders.0.feed_forward.w_1.weight"]
	if words == nil || ffn == nil || words.cols%whisperHead != 0 {
		return nil, fmt.Errorf("%s: not a sound model", dir)
	}
	s := &sounder{g: &board{d: on.d, s: on.s}, n: words.cols, inner: ffn.rows, tokens: words.floats(), voices: map[string]*soundVoice{}}
	if err := s.addVoice(l, l.tensors, defaultVoice); err != nil {
		return nil, fmt.Errorf("%s: %w", dir, err)
	}
	others, err := filepath.Glob(filepath.Join(voices, "*.safetensors"))
	if err != nil {
		return nil, err
	}
	for _, path := range others {
		name, tensors := strings.TrimSuffix(filepath.Base(path), ".safetensors"), map[string]*tensor{}
		if err := readTensors(path, tensors); err != nil {
			return nil, err
		}
		if s.voices[name] != nil {
			return nil, fmt.Errorf("%s: the voice %s is the sound model's own", path, name)
		}
		if err := s.addVoice(l, tensors, name); err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
	}
	err = on.d.Do(func() (err error) {
		if s.g.k, err = s.g.d.Sound(); err != nil {
			return fmt.Errorf("sound: %w", err)
		}
		s.upload(l, steps)
		s.vocoder.upload(l, s.g)
		return errors.Join(l.err, s.g.err)
	})
	if err != nil {
		return nil, err
	}
	return s, s.listen(s.voices[defaultVoice], s.g.d.Do)
}

// addVoice takes a voice of a file's tensors. l has the sound model.
func (s *sounder) addVoice(l *loader, tensors map[string]*tensor, name string) error {
	mels, spoken, speaker := tensors["voice.mels"], tensors["voice.tokens"], tensors["voice.speaker"]
	for _, t := range []*tensor{mels, spoken, speaker} {
		if t == nil || t.dtype != "F32" || len(t.data) != 4*t.rows*t.cols {
			return errors.New("it has no voice")
		}
	}
	if mels.cols != soundBands || spoken.cols < soundAhead || mels.rows != 2*spoken.cols || speaker.rows*speaker.cols != 192 {
		return errors.New("its voice has another form")
	}
	if mels.rows > voiceLongest {
		return fmt.Errorf("its voice has a sample of %d seconds, and %d are the most", mels.rows/50, voiceLongest/50)
	}
	v := &soundVoice{frames: mels.rows, mels: mels.floats()}
	for _, x := range spoken.floats() {
		if x < 0 || int(x) >= len(s.tokens)/s.n {
			return fmt.Errorf("a voice with sound token %v", x)
		}
		v.tokens = append(v.tokens, int(x))
	}
	v.tokens = append(v.tokens, v.tokens[:soundAhead]...)
	x := speaker.floats()
	toUnit(x)
	v.speaker = s.times1(l, "spk_embed_affine_layer", soundBands, x)
	if t := tensors["voice.samples"]; t != nil {
		v.recording = t.floats()
	}
	s.voices[name], s.most = v, max(s.most, v.frames)
	return l.err
}

func (s *sounder) upload(l *loader, steps int) {
	g, n := s.g, s.n
	room := s.most + soundRecent + soundMost
	s.rows = 2 * max(s.most, soundMost)
	u := whisperLoader{l: l, g: g, n: n}
	full := func(name string, out, in int) halfMat { return u.matrix(soundPart+name, out, in, in, true) }
	conv := func(name string, k int) halfMat { return u.matrix(soundPart+name, n, n*k, k, true) }

	for i, name := range []string{"encoder.embed.out.", "encoder.up_embed.out."} {
		s.embeds[i] = soundEmbed{full(name+"0", n, n), u.norm(soundPart + name + "1")}
	}
	s.ahead, s.after = conv("encoder.pre_lookahead_layer.conv1", soundAhead+1), conv("encoder.pre_lookahead_layer.conv2", 3)
	s.grow = conv("encoder.up_layer.conv", 5)
	for i, name := range []string{"encoder.encoders.", "encoder.up_encoders."} {
		room := room / (2 - i)
		s.start[i].room = room
		far := g.floats(distances(room, n))
		for j := 0; l.tensors[soundPart+name+strconv.Itoa(j)+".norm_ff.bias"] != nil; j++ {
			at := name + strconv.Itoa(j) + "."
			a := at + "self_attn."
			y := soundLayer{norm1: u.norm(soundPart + at + "norm_mha"), norm2: u.norm(soundPart + at + "norm_ff"),
				q: full(a+"linear_q", n, n), k: full(a+"linear_k", n, n), v: full(a+"linear_v", n, n), o: full(a+"linear_out", n, n),
				up: full(at+"feed_forward.w_1", s.inner, n), down: full(at+"feed_forward.w_2", n, s.inner),
				keys: g.alloc(room * n), values: g.alloc(room * n), far: g.alloc(2 * room * n)}
			for _, b := range []struct {
				to   *cuda.Buf
				name string
			}{{&y.u, "pos_bias_u"}, {&y.w, "pos_bias_v"}} {
				if t := l.find(soundPart+a+b.name, n/whisperHead, whisperHead); t != nil {
					*b.to = g.floats(t.floats())
				}
			}
			if place := u.matrix(soundPart+a+"linear_pos", n, n, n, false); l.err == nil && g.err == nil {
				g.gemm(&place, far, y.far, 2*room-1, false)
				g.err = g.s.Sync()
			}
			s.layers[i] = append(s.layers[i], y)
		}
	}
	s.out, s.toMels = u.norm(soundPart+"encoder.after_norm"), full("encoder_proj", soundBands, n)

	const flow = "decoder.estimator."
	s.in, s.final = full(flow+"in_proj", n, 4*soundBands), full(flow+"final_layer.linear", soundBands, n)
	head := whisperLoader{l: l, g: g, n: whisperHead}
	for j := 0; l.tensors[soundPart+flow+"blocks."+strconv.Itoa(j)+".mlp.fc1.bias"] != nil; j++ {
		at := flow + "blocks." + strconv.Itoa(j) + "."
		s.blocks = append(s.blocks, soundBlock{q: full(at+"attn.to_q", n, n), k: full(at+"attn.to_k", n, n), v: full(at+"attn.to_v", n, n), o: full(at+"attn.proj", n, n),
			up: full(at+"mlp.fc1", s.inner, n), down: full(at+"mlp.fc2", n, s.inner), qNorm: head.norm(soundPart + at + "attn.q_norm"), kNorm: head.norm(soundPart + at + "attn.k_norm"),
			norm: u.norm(soundPart + at + "conv.block.3"), conv: [2]halfMat{conv(at+"conv.block.1", 3), conv(at+"conv.block.6", 3)}})
	}
	s.schedule(l, flow, steps)

	random := rand.New(rand.NewPCG(1, 2))
	s.noise = make([]float32, room*soundBands)
	for i := range s.noise {
		s.noise[i] = float32(random.NormFloat64())
	}
	s.kv = g.alloc(steps * len(s.blocks) * 4 * room * n)
	pasts := steps * len(s.blocks) * 2 * 2 * 2 * n
	s.past, s.voicePast = g.alloc(pasts), g.alloc(pasts)
	for i := range s.early {
		s.early[i], s.earlyPast[i] = g.alloc(2*n), g.alloc(2*n)
	}
	s.x, s.normed, s.q, s.k, s.v, s.seen = g.alloc(s.rows*n), g.alloc(s.rows*n), g.alloc(s.rows*n), g.alloc(s.rows*n), g.alloc(s.rows*n), g.alloc(s.rows*n)
	s.wide, s.at = g.alloc(s.rows*max(s.inner, 5*n)), g.alloc(2*room)
}

// toUnit gives x a length of one.
func toUnit(x []float32) {
	sum := 0.0
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	by := float32(1 / max(math.Sqrt(sum), 1e-12))
	for i := range x {
		x[i] *= by
	}
}

// times1 gives a layer's product with one vector, on the host.
func (s *sounder) times1(l *loader, name string, out int, x []float32) []float32 {
	w, b := l.find(soundPart+name+".weight", out, len(x)), l.find(soundPart+name+".bias", 1, out)
	if w == nil || b == nil {
		return make([]float32, out)
	}
	y, all := b.floats(), w.floats()
	par(out, func(i int) { y[i] += dot(all[i*len(x):][:len(x)], x) })
	return y
}

// distances gives the vector of every distance between two of so many rows, from -(rows - 1) on.
func distances(rows, n int) []float32 {
	x := make([]float32, 2*rows*n)
	for i := range 2*rows - 1 {
		for j := 0; j < n; j += 2 {
			sin, cos := math.Sincos(float64(i-rows+1) * math.Exp(float64(j)*-(math.Log(10000)/float64(n))))
			x[i*n+j], x[i*n+j+1] = float32(sin), float32(cos)
		}
	}
	return x
}

// schedule gives the steps' lengths, and what each does to the layers.
func (s *sounder) schedule(l *loader, flow string, steps int) {
	span := func(i int) float32 { return float32(1 - math.Cos(float64(i)/float64(steps)*math.Pi/2)) }
	n, t := s.n, float32(0)
	silu := func(x []float32) {
		for i, v := range x {
			x[i] = v * float32(1/(1+math.Exp(-float64(v))))
		}
	}
	var all []float32
	for step := range steps {
		by := span(step+1) - t
		s.times = append(s.times, by)
		x := make([]float32, 256)
		for i := range 128 {
			sin, cos := math.Sincos(float64(t) * 1000 * math.Exp(-math.Log(10000)*float64(i)/128))
			x[i], x[128+i] = float32(cos), float32(sin)
		}
		x = s.times1(l, flow+"t_embedder.mlp.0", n, x)
		silu(x)
		x = s.times1(l, flow+"t_embedder.mlp.2", n, x)
		silu(x)
		for j := range s.blocks {
			all = append(all, s.times1(l, flow+"blocks."+strconv.Itoa(j)+".adaLN_modulation.1", 9*n, x)...)
			for _, row := range []int{1, 4, 7} { // the scales, which are on top of one
				for i := range n {
					all[len(all)-9*n+row*n+i]++
				}
			}
		}
		all = append(all, s.times1(l, flow+"final_layer.adaLN_modulation.1", 2*n, x)...)
		for i := range n {
			all[len(all)-n+i]++
		}
		t += by
	}
	s.shifts = s.g.floats(all)
}

// mul sets y to m times every row of x.
func (s *sounder) mul(m *halfMat, x, y cuda.Buf, rows int) { soundMul(s.g, m, x, y, rows) }

func soundMul(g *board, m *halfMat, x, y cuda.Buf, rows int) {
	if rows >= 16 {
		g.gemm(m, x, y, rows, false)
		return
	}
	g.s.Launch(g.k["linear_f16_rows"], cuda.Grid{X: (m.out + 7) / 8, Y: rows, Block: 256}, x, m.w, m.b, y, m.out, m.in)
}

func (s *sounder) sum(x, y cuda.Buf, n int) {
	s.g.s.Launch(s.g.k["sound_mix"], cuda.Over(n, 256), x, y, float32(1), float32(1), cuda.Buf(n))
}

func (s *sounder) act(x cuda.Buf, kind int, leak float32, n int) {
	s.g.s.Launch(s.g.k["sound_act"], cuda.Over(n, 256), x, kind, leak, n)
}

// rowsOf are what sound_rows makes: the places that a convolution looks at.
type rowsOf struct{ rows, out, parts, c, k, dilation, stride, up, lag int }

func (g *board) spread(r rowsOf, x, past, y cuda.Buf) {
	n := r.parts * r.out * r.c * r.k
	g.s.Launch(g.k["sound_rows"], cuda.Over(n, 256), x, past, y, r.rows, r.out, r.c, r.k, max(r.dilation, 1), max(r.stride, 1), max(r.up, 1), r.lag, cuda.Buf(n))
}

func (s *sounder) keep(x, past cuda.Buf, rows, parts int) {
	n := parts * 2 * s.n
	s.g.s.Launch(s.g.k["sound_last"], cuda.Over(n, 256), x, past, rows, 2, s.n, n)
}

// tell uploads places, first the new ones and then all of them, and gives where they are.
func (s *sounder) tell(fresh []int, p *places) (to, all cuda.Buf) {
	x := make([]float32, 0, len(fresh)+len(p.rows))
	for _, from := range [][]int{fresh, p.rows} {
		for _, i := range from {
			x = append(x, math.Float32frombits(uint32(i)))
		}
	}
	s.g.s.Upload(s.at, x)
	return s.at, s.at + cuda.Buf(4*len(fresh))
}

func (s *sounder) put(x, y, to cuda.Buf, rows, parts, room int) {
	n := rows * parts * s.n
	s.g.s.Launch(s.g.k["sound_put"], cuda.Over(n, 256), x, y, to, rows, room, s.n, n)
}

// voiced is where a turn is: what its flow and its vocoder remember.
type voiced struct {
	known [2]places // of tokens, and of frames
	fed   bool      // it has begun
	uttered
}

// listen reads a voice's sample, which every turn starts after. There is room for one at a time.
func (s *sounder) listen(v *soundVoice, on func(func() error) error) error {
	t := &voiced{}
	for i := range t.known {
		t.known[i].room = s.start[i].room
	}
	s.voice = v
	pasts := len(s.times) * len(s.blocks) * 2 * 2 * 2 * s.n
	err := on(func() error {
		s.g.s.Clear(s.past, pasts)
		for _, b := range s.early {
			s.g.s.Clear(b, 2*s.n)
		}
		return s.g.s.Sync()
	})
	if err != nil {
		return err
	}
	if _, err := s.spectrum(t, v.tokens, v.mels, false, on); err != nil {
		return err
	}
	s.start = t.known
	return on(func() error {
		s.g.s.Copy(s.voicePast, s.past, pasts)
		for i, b := range s.early {
			s.g.s.Copy(s.earlyPast[i], b, 2*s.n)
		}
		return s.g.s.Sync()
	})
}

// begin starts a turn in a voice. The sounder has room for one at a time: hold its lock.
func (s *sounder) begin(name string, on func(func() error) error) (*voiced, error) {
	v := s.voices[name]
	if v == nil {
		return nil, fmt.Errorf("there is no voice %q", name)
	}
	if v != s.voice {
		if err := s.listen(v, on); err != nil {
			s.voice = nil // it may have read a part
			return nil, err
		}
	}
	return &voiced{known: s.start}, on(func() error {
		s.g.s.Copy(s.past, s.voicePast, len(s.times)*len(s.blocks)*2*2*2*s.n)
		for i, b := range s.early {
			s.g.s.Copy(b, s.earlyPast[i], 2*s.n)
		}
		return s.g.s.Err()
	})
}

// spectrum gives the frames of a turn's next tokens. The last soundAhead of them are only looked at, unless the turn ends with them.
func (s *sounder) spectrum(t *voiced, tokens []int, mels []float32, last bool, on func(func() error) error) ([]float32, error) {
	rows := len(tokens)
	if !last {
		rows -= soundAhead
	}
	frames := 2 * rows
	if rows < 1 || len(tokens) > s.rows || mels == nil && frames > soundMost {
		return nil, fmt.Errorf("%d sound tokens at once", len(tokens))
	}
	t.known[0].trim(s.voice.frames/2, soundRecent/2)
	t.known[1].trim(s.voice.frames, soundRecent)
	before := len(t.known[1].rows)
	mu, err := s.encode(t, tokens, rows, on)
	if err != nil {
		return nil, err
	}

	x := append([]float32(nil), s.noise[before*soundBands:][:frames*soundBands]...)
	in := make([]float32, 2*frames*4*soundBands) // the second half without the words
	for i := range frames {
		row := in[i*4*soundBands:]
		copy(row[soundBands:], mu[i*soundBands:][:soundBands])
		copy(row[2*soundBands:], s.voice.speaker)
		if mels != nil {
			copy(row[3*soundBands:], mels[i*soundBands:][:soundBands])
		}
	}
	way := make([]float32, 2*frames*soundBands)
	fresh := t.known[1].rows[before:]
	for step, by := range s.times {
		for i := range 2 * frames {
			copy(in[i*4*soundBands:], x[i%frames*soundBands:][:soundBands])
		}
		if err := on(func() error { return s.step(t, step, fresh, in, way) }); err != nil {
			return nil, err
		}
		for i := range x {
			x[i] += by * ((1+soundGuide)*way[i] - soundGuide*way[len(x)+i])
		}
	}
	return x, nil
}

// encode gives the first idea of the frames.
func (s *sounder) encode(t *voiced, tokens []int, rows int, on func(func() error) error) ([]float32, error) {
	n := s.n
	x := make([]float32, len(tokens)*n)
	for i, id := range tokens {
		if id < 0 || (id+1)*n > len(s.tokens) {
			return nil, fmt.Errorf("no sound token %d", id)
		}
		copy(x[i*n:], s.tokens[id*n:][:n])
	}
	mu := make([]float32, 2*rows*soundBands)
	return mu, on(func() error {
		g := s.g
		g.s.Upload(s.x, x)
		s.embed(0, len(tokens))
		g.spread(rowsOf{rows: len(tokens), out: rows, parts: 1, c: n, k: soundAhead + 1}, s.x, 0, s.wide)
		s.mul(&s.ahead, s.wide, s.normed, rows)
		s.act(s.normed, 0, 0.01, rows*n)
		g.spread(rowsOf{rows: rows, out: rows, parts: 1, c: n, k: 3, lag: 2}, s.normed, s.early[0], s.wide)
		if rows > 1 {
			s.keep(s.normed, s.early[0], rows, 1)
		}
		s.mul(&s.after, s.wide, s.seen, rows)
		s.sum(s.x, s.seen, rows*n)
		if err := s.remember(t, 0, rows); err != nil {
			return err
		}
		g.spread(rowsOf{rows: rows, out: 2 * rows, parts: 1, c: n, k: 5, up: 2, lag: 4}, s.x, s.early[1], s.wide)
		if rows > 1 {
			s.keep(s.x, s.early[1], rows, 1)
		}
		s.mul(&s.grow, s.wide, s.x, 2*rows)
		s.embed(1, 2*rows)
		if err := s.remember(t, 1, 2*rows); err != nil {
			return err
		}
		g.normalize(&s.out, s.x, s.normed, 2*rows, n, 1e-5)
		s.mul(&s.toMels, s.normed, s.seen, 2*rows)
		if err := g.s.Sync(); err != nil {
			return err
		}
		return cuda.Download(mu, s.seen)
	})
}

// embed replaces the rows of x.
func (s *sounder) embed(i, rows int) {
	s.mul(&s.embeds[i].w, s.x, s.normed, rows)
	s.g.normalize(&s.embeds[i].norm, s.normed, s.seen, rows, s.n, 1e-5)
	by := float32(math.Sqrt(float64(s.n)))
	s.g.s.Launch(s.g.k["sound_mix"], cuda.Over(rows*s.n, 256), s.x, s.seen, float32(0), by, cuda.Buf(rows*s.n))
}

// remember runs the layers over the rows of x, the next of their sequence.
func (s *sounder) remember(t *voiced, i, rows int) error {
	g, n, p := s.g, s.n, &t.known[i]
	before, heads := len(p.rows), n/whisperHead
	fresh, err := p.take(rows)
	if err != nil {
		return err
	}
	to, all := s.tell(fresh, p)
	for j := range s.layers[i] {
		l := &s.layers[i][j]
		g.normalize(&l.norm1, s.x, s.normed, rows, n, 1e-12)
		s.mul(&l.q, s.normed, s.q, rows)
		s.mul(&l.k, s.normed, s.k, rows)
		s.mul(&l.v, s.normed, s.v, rows)
		s.put(s.k, l.keys, to, rows, 1, p.room)
		s.put(s.v, l.values, to, rows, 1, p.room)
		g.s.Launch(g.k["sound_attend"], cuda.Grid{X: heads, Y: rows, Block: 256}, s.q, l.keys, l.values, s.seen, all, heads, len(p.rows), l.u, l.w, l.far, p.room-1, before)
		s.mul(&l.o, s.seen, s.normed, rows)
		s.sum(s.x, s.normed, rows*n)
		g.normalize(&l.norm2, s.x, s.normed, rows, n, 1e-12)
		s.mul(&l.up, s.normed, s.wide, rows)
		s.act(s.wide, 2, 0, rows*s.inner)
		s.mul(&l.down, s.wide, s.seen, rows)
		s.sum(s.x, s.seen, rows*n)
	}
	return g.s.Err()
}

// step gives which way a spectrum goes from in, with the words and without.
func (s *sounder) step(t *voiced, step int, fresh []int, in, way []float32) error {
	g, n, p := s.g, s.n, &t.known[1]
	frames, heads, room := len(fresh), s.n/whisperHead, p.room
	rows, keys := 2*frames, len(p.rows)
	if rows > s.rows || keys > 1536 {
		return fmt.Errorf("%d frames beside %d", frames, keys-frames)
	}
	to, all := s.tell(fresh, p)
	g.s.Upload(s.normed, in)
	s.mul(&s.in, s.normed, s.x, rows)
	shifts := s.shifts + cuda.Buf(4*step*(9*len(s.blocks)+2)*n)
	row := func(i int) cuda.Buf { return shifts + cuda.Buf(4*i*n) }
	gate := func(y cuda.Buf, share int) {
		g.s.Launch(g.k["sound_gate"], cuda.Over(rows*n, 256), s.x, y, row(share), n, rows*n)
	}
	for j := range s.blocks {
		b := &s.blocks[j]
		g.normalize(&layerNorm{row(1), row(0)}, s.x, s.normed, rows, n, 1e-6)
		s.mul(&b.q, s.normed, s.seen, rows)
		g.normalize(&b.qNorm, s.seen, s.q, rows*heads, whisperHead, 1e-5)
		s.mul(&b.k, s.normed, s.seen, rows)
		g.normalize(&b.kNorm, s.seen, s.k, rows*heads, whisperHead, 1e-5)
		s.mul(&b.v, s.normed, s.v, rows)
		k := s.kv + cuda.Buf(4*(step*len(s.blocks)+j)*4*room*n)
		v := k + cuda.Buf(4*2*room*n)
		s.put(s.k, k, to, frames, 2, room)
		s.put(s.v, v, to, frames, 2, room)
		for part := range 2 {
			from, mine := cuda.Buf(4*part*frames*n), cuda.Buf(4*part*room*n)
			g.s.Launch(g.k["sound_attend"], cuda.Grid{X: heads, Y: frames, Block: 256}, s.q+from, k+mine, v+mine, s.seen+from, all, heads, keys,
				cuda.Buf(0), cuda.Buf(0), cuda.Buf(0), 0, 0)
		}
		s.mul(&b.o, s.seen, s.normed, rows)
		gate(s.normed, 2)

		g.normalize(&layerNorm{row(7), row(6)}, s.x, s.normed, rows, n, 1e-6)
		for i := range b.conv {
			past := s.past + cuda.Buf(4*((step*len(s.blocks)+j)*2+i)*2*2*n)
			g.spread(rowsOf{rows: frames, out: frames, parts: 2, c: n, k: 3, lag: 2}, s.normed, past, s.wide)
			s.keep(s.normed, past, frames, 2)
			s.mul(&b.conv[i], s.wide, s.seen, rows)
			if i == 0 {
				g.normalize(&b.norm, s.seen, s.normed, rows, n, 1e-5)
				s.act(s.normed, 1, 0, rows*n)
			}
		}
		gate(s.seen, 8)

		g.normalize(&layerNorm{row(4), row(3)}, s.x, s.normed, rows, n, 1e-6)
		s.mul(&b.up, s.normed, s.wide, rows)
		g.gelu(s.wide, rows*s.inner, 0)
		s.mul(&b.down, s.wide, s.seen, rows)
		gate(s.seen, 5)
		shifts += cuda.Buf(4 * 9 * n)
	}
	g.normalize(&layerNorm{row(1), row(0)}, s.x, s.normed, rows, n, 1e-6)
	s.mul(&s.final, s.normed, s.seen, rows)
	if err := g.s.Sync(); err != nil {
		return err
	}
	return cuda.Download(way, s.seen)
}
