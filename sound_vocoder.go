package main

import (
	"math"
	"math/rand/v2"
	"strconv"

	"github.com/alixanderthegreat/goin/cuda"
)

const (
	voiceRate   = 24000
	soundHop    = 480 // the samples of a frame
	soundHumms  = 9   // the voice's pitch and its harmonics
	pitchBack   = 8   // the frames that a frame's pitch depends on
	pitchAhead  = 3
	soundBack   = 31 // and those that its sound does
	soundFuture = 5
	waveSize    = 16 // of the Fourier transforms, a quarter of it apart
	waveBins    = waveSize/2 + 1
)

// vocoder makes sound of a spectrum: from its pitch it hums, and convolutions shape the hum.
type vocoder struct {
	pitch     []pitchLayer
	pitchLast pitchLayer
	hums      []float32 // how loud each harmonic is, and what to add
	hiss      []float32 // the noise in the hum, a row for a sample

	pre, post halfMat
	stages    []soundStage
	a, b, c   cuda.Buf // rows of values
	total     cuda.Buf
	formed    cuda.Buf
	looks     cuda.Buf
}

// pitchLayer is on the host, in double precision, as an error in the pitch adds up.
type pitchLayer struct {
	w, b       []float64
	in, k, out int
}

type soundStage struct {
	up, kernel, width int
	grow, down        halfMat
	downKernel        int
	stride            int
	hum               soundShape
	shapes            []soundShape
}

// soundShape is a few convolutions with ever wider gaps, each added to what it was made of.
type soundShape struct {
	kernel    int
	wide, one [3]halfMat
	snakes    [2][3]cuda.Buf
}

// uttered is where a turn's sound is.
type uttered struct {
	mels   []float32 // all of its frames
	hum    []float32 // and the hum of those whose pitch is known
	phases [soundHumms]float64
	made   int // frames that are sound
}

func (v *vocoder) upload(l *loader, g *board) {
	const part = "vocoder."
	u := whisperLoader{l: l, g: g}
	conv := func(name string, out, in, k int) halfMat { return u.matrix(part+name, out, in*k, k, true) }
	host := func(name string, out, in, k int) pitchLayer {
		w, b := l.find(part+name+".weight", out*in*k/max(k, in*btoi(k == 1)), max(k, in*btoi(k == 1))), l.find(part+name+".bias", 1, out)
		if w == nil || b == nil {
			return pitchLayer{}
		}
		p := pitchLayer{in: in, k: k, out: out}
		for _, x := range w.floats() {
			p.w = append(p.w, float64(x))
		}
		for _, x := range b.floats() {
			p.b = append(p.b, float64(x))
		}
		return p
	}
	const wide = 512
	v.pitch = []pitchLayer{host("f0_predictor.condnet.0", wide, soundBands, pitchAhead+1)}
	for i := 2; i <= pitchBack; i += 2 {
		v.pitch = append(v.pitch, host("f0_predictor.condnet."+strconv.Itoa(i), wide, wide, 3))
	}
	v.pitchLast = host("f0_predictor.classifier", 1, wide, 1)
	if w, b := l.find(part+"m_source.l_linear.weight", 1, soundHumms), l.find(part+"m_source.l_linear.bias", 1, 1); w != nil && b != nil {
		v.hums = append(w.floats(), b.floats()...)
	}
	random := rand.New(rand.NewPCG(3, 4))
	v.hiss = make([]float32, 10*voiceRate*soundHumms)
	for i := range v.hiss {
		v.hiss[i] = random.Float32()
	}

	v.pre = conv("conv_pre", wide, soundBands, 5)
	shape := func(name string, c, k int) (s soundShape) {
		s.kernel = k
		for i := range 3 {
			s.wide[i], s.one[i] = conv(name+".convs1."+strconv.Itoa(i), c, c, k), conv(name+".convs2."+strconv.Itoa(i), c, c, k)
			s.snakes[0][i], s.snakes[1][i] = u.vector(part+name+".activations1."+strconv.Itoa(i)+".alpha", c), u.vector(part+name+".activations2."+strconv.Itoa(i)+".alpha", c)
		}
		return s
	}
	c := wide
	for i, x := range []soundStage{{up: 8, kernel: 16, stride: 15, downKernel: 30}, {up: 5, kernel: 11, stride: 3, downKernel: 6}, {up: 3, kernel: 7, stride: 1, downKernel: 1}} {
		at := strconv.Itoa(i)
		x.width = c / 2
		x.grow, x.down = conv("ups."+at, c/2, c, x.kernel), conv("source_downs."+at, c/2, 2*waveBins, x.downKernel)
		c /= 2
		x.hum = shape("source_resblocks."+at, c, []int{7, 7, 11}[i])
		for j, k := range []int{3, 7, 11} {
			x.shapes = append(x.shapes, shape("resblocks."+strconv.Itoa(3*i+j), c, k))
		}
		v.stages = append(v.stages, x)
	}
	v.post = conv("conv_post", 2*waveBins, c, 7)
	const most = soundBack + soundFuture + soundMost
	values := (120*most + 1) * c
	v.a, v.b, v.c, v.total, v.formed = g.alloc(values), g.alloc(values), g.alloc(values), g.alloc(values), g.alloc(values)
	v.looks = g.alloc(max(40*most*wide/2*11, values*11, 8*most*wide*16, 120*most*2*c*7))
}

// pitches gives how high the voice is in every frame from the first of mels on, in Hz. Without the frames that follow, the last ones
// are only looked at.
func (v *vocoder) pitches(mels []float32, last bool) []float32 {
	rows := len(mels) / soundBands
	x := make([]float64, len(mels))
	for i, m := range mels {
		x[i] = float64(m)
	}
	out := rows
	if !last {
		out -= pitchAhead
	}
	for i := range v.pitch {
		p, lag := &v.pitch[i], 2
		if i == 0 {
			lag = 0
		}
		y := make([]float64, out*p.out)
		par(out, func(t int) {
			for o := range p.out {
				sum := p.b[o]
				w := p.w[o*p.in*p.k:][:p.in*p.k]
				for j := range p.k {
					at := t + j - lag
					if at < 0 || (at+1)*p.in > len(x) {
						continue
					}
					for c, m := range x[at*p.in:][:p.in] {
						sum += m * w[c*p.k+j]
					}
				}
				if sum < 0 { // ELU
					sum = math.Expm1(sum)
				}
				y[t*p.out+o] = sum
			}
		})
		x = y
	}
	f := make([]float32, out)
	for t := range f {
		sum := v.pitchLast.b[0]
		for i, w := range v.pitchLast.w {
			sum += w * x[t*len(v.pitchLast.w)+i]
		}
		f[t] = float32(math.Abs(sum))
	}
	return f
}

// hum adds the hum of frames with these pitches.
func (v *vocoder) humOf(h *uttered, pitches []float32) {
	const loud, rough, least = 0.1, 0.003, 10
	at := len(h.hum)
	h.hum = append(h.hum, make([]float32, len(pitches)*soundHop)...)
	var waves [soundHumms]float32
	for _, f := range pitches {
		amp, hiss := float32(0), float32(loud)/3
		if f > least {
			amp, hiss = loud, rough
		}
		for i := range waves {
			turns := float64(float32(math.Mod(float64(f*float32(i+1)/voiceRate), 1)))
			h.phases[i] = math.Mod(h.phases[i]+turns*soundHop, 1)
			waves[i] = float32(math.Sin(h.phases[i]*2*math.Pi)) * amp
		}
		for range soundHop {
			from := at * soundHumms % len(v.hiss)
			sum := v.hums[soundHumms]
			for i, w := range waves {
				sum += (w + hiss*v.hiss[from+i]) * v.hums[i]
			}
			h.hum[at] = float32(math.Tanh(float64(sum)))
			at++
		}
	}
}

// hear gives the sound of a turn's next frames, as far as those after them are known.
func (s *sounder) hear(t *voiced, mels []float32, last bool, on func(func() error) error) ([]float32, error) {
	v, h := &s.vocoder, &t.uttered
	h.mels = append(h.mels, mels...)
	rows, known := len(h.mels)/soundBands, len(h.hum)/soundHop
	until := rows
	if !last {
		until -= pitchAhead
	}
	if until > known {
		from := max(0, known-pitchBack)
		v.humOf(h, v.pitches(h.mels[from*soundBands:], last)[known-from:])
	}
	known = len(h.hum) / soundHop
	var all []float32
	for {
		until := min(known, h.made+soundMost+soundFuture)
		end := last && until == known
		make := until - h.made
		if !end {
			make -= soundFuture
		}
		if make <= 0 {
			return all, nil
		}
		from := max(0, h.made-soundBack)
		x, err := s.shape(h.mels[from*soundBands:until*soundBands], h.hum[from*soundHop:until*soundHop], end, on)
		if err != nil {
			return nil, err
		}
		all = append(all, x[(h.made-from)*soundHop:]...)
		h.made += make
	}
}

// shape gives the sound of frames and their hum. Unless they are the last, those of the end are only looked at.
func (s *sounder) shape(mels, hum []float32, last bool, on func(func() error) error) ([]float32, error) {
	g, v := s.g, &s.vocoder
	rows := len(mels) / soundBands
	out := rows
	if !last {
		out -= soundFuture - 1
	}
	waves := spectra(hum)[:(120*out+1)*2*waveBins]
	raw := make([]float32, len(waves))
	err := on(func() error {
		mul := func(m *halfMat, r rowsOf, x, y cuda.Buf) {
			r.parts = 1
			g.spread(r, x, 0, v.looks)
			soundMul(g, m, v.looks, y, r.out)
		}
		mix := func(x, y cuda.Buf, a, b float32, n int) {
			g.s.Launch(g.k["sound_mix"], cuda.Over(n, 256), x, y, a, b, cuda.Buf(n))
		}
		leak := func(x cuda.Buf, by float32, n int) {
			g.s.Launch(g.k["sound_act"], cuda.Over(n, 256), x, 0, by, n)
		}
		// form runs a shape over x, by way of c.
		form := func(f *soundShape, x cuda.Buf, rows, width int) {
			for i, gap := range []int{1, 3, 5} {
				from := x
				for j, m := range []*halfMat{&f.wide[i], &f.one[i]} {
					if j == 1 {
						gap = 1
					}
					g.s.Launch(g.k["sound_snake"], cuda.Over(rows*width, 256), from, v.c, f.snakes[j][i], width, rows*width)
					g.spread(rowsOf{rows: rows, out: rows, parts: 1, c: width, k: f.kernel, dilation: gap, lag: (f.kernel - 1) * gap}, v.c, 0, v.looks)
					from = v.formed
					soundMul(g, m, v.looks, from, rows)
				}
				mix(x, from, 1, 1, rows*width)
			}
		}
		g.s.Upload(v.b, mels)
		mul(&v.pre, rowsOf{rows: rows, out: out, c: soundBands, k: 5}, v.b, v.a)
		rows, width := out, v.pre.out
		for i := range v.stages {
			x := &v.stages[i]
			leak(v.a, 0.1, rows*width)
			to, all := v.b, x.up*rows
			if i == len(v.stages)-1 {
				to += cuda.Buf(4 * x.width) // the first row will be the second one's mirror image
				all++
			}
			mul(&x.grow, rowsOf{rows: rows, out: x.up * rows, c: width, k: x.kernel, up: x.up, lag: x.kernel - 1}, v.a, to)
			if to != v.b {
				g.s.Copy(v.b, v.b+cuda.Buf(4*2*x.width), x.width)
			}
			rows, width = all, x.width
			g.s.Upload(v.c, waves)
			mul(&x.down, rowsOf{rows: 120*out + 1, out: rows, c: 2 * waveBins, k: x.downKernel, stride: x.stride, lag: x.stride - 1}, v.c, v.a)
			form(&x.hum, v.a, rows, width)
			mix(v.b, v.a, 1, 1, rows*width)
			for j := range x.shapes {
				g.s.Copy(v.a, v.b, rows*width)
				form(&x.shapes[j], v.a, rows, width)
				mix(v.total, v.a, float32(btoi(j > 0)), 1/float32(len(x.shapes)), rows*width)
			}
			g.s.Copy(v.a, v.total, rows*width)
		}
		leak(v.a, 0.01, rows*width)
		mul(&v.post, rowsOf{rows: rows, out: rows, c: width, k: 7, lag: 6}, v.a, v.b)
		if err := g.s.Sync(); err != nil {
			return err
		}
		return cuda.Download(raw, v.b)
	})
	if err != nil {
		return nil, err
	}
	x := soundOf(raw)
	if !last {
		x = x[:len(x)-soundHop]
	}
	return x, nil
}

var (
	waveWindow [waveSize]float64
	waveTurns  [waveBins][waveSize][2]float64
)

func init() {
	for i := range waveWindow {
		waveWindow[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/waveSize)
	}
	for k := range waveTurns {
		for i := range waveTurns[k] {
			sin, cos := math.Sincos(2 * math.Pi * float64(k*i%waveSize) / waveSize)
			waveTurns[k][i] = [2]float64{cos, sin}
		}
	}
}

// spectra gives the short Fourier transform of x, the real parts of a row before its imaginary ones. x goes on as its mirror image.
func spectra(x []float32) []float32 {
	const step = waveSize / 4
	rows := len(x)/step + 1
	y := make([]float32, rows*2*waveBins)
	par(rows, func(t int) {
		var part [waveSize]float64
		for i := range part {
			at := t*step + i - waveSize/2
			if at < 0 {
				at = -at
			}
			if at >= len(x) {
				at = 2*len(x) - 2 - at
			}
			part[i] = float64(x[at]) * waveWindow[i]
		}
		for k := range waveTurns {
			re, im := 0.0, 0.0
			for i, turn := range waveTurns[k] {
				re += part[i] * turn[0]
				im -= part[i] * turn[1]
			}
			y[t*2*waveBins+k], y[t*2*waveBins+waveBins+k] = float32(re), float32(im)
		}
	})
	return y
}

// soundOf turns the last layer's rows, how loud every bin is and its phase, into sound.
func soundOf(raw []float32) []float32 {
	const step = waveSize / 4
	rows := len(raw) / (2 * waveBins)
	parts := make([][waveSize]float64, rows)
	par(rows, func(t int) {
		row := raw[t*2*waveBins:]
		for k := range waveBins {
			loud := min(math.Exp(float64(row[k])), 100)
			im, re := math.Sincos(math.Sin(float64(row[waveBins+k])))
			re, im = re*loud, im*loud
			by := 2.0
			if k == 0 || k == waveBins-1 {
				by, im = 1, 0
			}
			for i, turn := range waveTurns[k] {
				parts[t][i] += by / waveSize * (re*turn[0] - im*turn[1]) * waveWindow[i]
			}
		}
	})
	x := make([]float32, (rows-1)*step)
	for at := range x {
		sum, weight := 0.0, 0.0
		i := at + waveSize/2
		for t := max(0, (i-waveSize)/step); t <= min(rows-1, i/step); t++ {
			if j := i - t*step; j >= 0 && j < waveSize {
				sum += parts[t][j]
				weight += waveWindow[j] * waveWindow[j]
			}
		}
		x[at] = float32(max(-0.99, min(0.99, sum/weight)))
	}
	return x
}
