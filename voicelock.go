package main

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strconv"
)

// A voice lock lets one person's voice through and turns everybody else down, on the processor. It is VoxLock: one network learns the voice
// from three seconds of it, and another makes a mask for the sound's spectrum, eight milliseconds at a time, in bands of pitch. In each
// band one LSTM remembers what came before, and between the bands another passes on what they found.
const (
	lockWave   = 512 // samples in a frame
	lockHop    = 128 // from one to the next
	lockBins   = lockWave/2 + 1
	lockSample = 3 * soundRate // of the voice
	lockWithin = 30 * soundRate
	lockGain   = -0.5 // the network gives the voice at about -2 times its size
	lockMels   = 80
	lockHeads  = 2
	lockParts  = 8 // of the channels in a block of the first network
	lockTiny   = 1.1920929e-07
)

// lockBands are the bins in every band.
var lockBands = func() (all []int) {
	for _, x := range [][2]int{{15, 3}, {10, 6}, {5, 16}, {1, 64}, {1, 8}} {
		for range x[0] {
			all = append(all, x[1])
		}
	}
	return all
}()

// lockMat is a matrix and what is added to its product.
type lockMat struct {
	in, out int
	w, b    []float32
}

func (m *lockMat) mul(y, x []float32) {
	for i := range y[:m.out] {
		y[i] = dot(m.w[i*m.in:][:m.in], x[:m.in]) + m.b[i]
	}
}

// mulAll does so many products: of rows of x that are xStep apart, to rows of y that are yStep apart. That is much faster than one by one,
// which would fetch the weights every time.
func (m *lockMat) mulAll(y []float32, yStep int, x []float32, xStep, count int) {
	even := m.in &^ 7
	if even == 0 || count < 2 {
		for j := range count {
			m.mul(y[j*yStep:], x[j*xStep:])
		}
		return
	}
	var sums [12]float32
	for i := 0; i < m.out; i += 4 {
		first := max(0, min(i, m.out-4)) // the last rows again rather than fewer
		if m.out < 4 {
			for r := range m.out {
				for j := range count {
					y[j*yStep+r] = dot(m.w[r*m.in:][:m.in], x[j*xStep:][:m.in]) + m.b[r]
				}
			}
			return
		}
		for j := 0; j < count; j += 3 {
			from := max(0, min(j, count-3)) // the same
			if count < 3 {
				for r := first; r < first+4; r++ {
					for c := j; c < count; c++ {
						y[c*yStep+r] = dot(m.w[r*m.in:][:m.in], x[c*xStep:][:m.in]) + m.b[r]
					}
				}
				continue
			}
			dot4x3(&m.w[first*m.in], m.in, &x[from*xStep], xStep, even, &sums)
			b := m.b[first:][:4]
			for c := range 3 {
				to := y[(from+c)*yStep+first:][:4]
				to[0], to[1], to[2], to[3] = sums[c]+b[0], sums[3+c]+b[1], sums[6+c]+b[2], sums[9+c]+b[3]
				for k := even; k < m.in; k++ {
					v := x[(from+c)*xStep+k]
					for r := range to {
						to[r] += m.w[(first+r)*m.in+k] * v
					}
				}
			}
		}
	}
}

// lockNorm scales a vector, or a matrix's columns, by its own mean and spread.
type lockNorm struct{ w, b []float32 }

func (n *lockNorm) apply(y, x []float32, eps float64) {
	each := len(n.w)
	sum, off := 0.0, 0.0
	for _, v := range x {
		sum += float64(v)
	}
	mean := sum / float64(len(x))
	for _, v := range x {
		off += (float64(v) - mean) * (float64(v) - mean)
	}
	by, m := float32(1/math.Sqrt(off/float64(len(x))+eps)), float32(mean)
	for at := 0; at < len(x); at += each {
		for i := range each {
			y[at+i] = (x[at+i]-m)*by*n.w[i] + n.b[i]
		}
	}
}

// lockLSTM has the weights for its input and its last output side by side.
type lockLSTM struct {
	lockMat
	hidden int
}

// step takes a row of in for each of count bands or frames: its input and, after it, its last output, which it replaces. gates is room.
func (l *lockLSTM) step(in, gates, c []float32, count int) {
	n := l.hidden
	l.mulAll(gates, 4*n, in, l.in, count)
	for j := range count {
		g, c := gates[j*4*n:][:4*n], c[j*n:][:n]
		fresh := g[2*n:][:n]
		for i := range fresh {
			fresh[i] *= 2
		}
		sigmoid(g)
		for i := range c {
			c[i] = g[n+i]*c[i] + g[i]*(2*fresh[i]-1)
		}
		copy(fresh, c)
		tanh(fresh)
		mul(in[(j+1)*l.in-n:][:n], g[3*n:], fresh, 1)
	}
}

func tanh(x []float32) {
	for i := range x {
		x[i] *= 2
	}
	sigmoid(x)
	for i := range x {
		x[i] = 2*x[i] - 1
	}
}

// lockLayer is a turn over the frames and one over the bands.
type lockLayer struct {
	norm, across   lockNorm
	time, up, down lockLSTM
	proj, join     lockMat
}

type voiceLock struct {
	n                   int // values for a band
	hidden              int
	split               []lockMat // of every band
	splitNorm, maskNorm []lockNorm
	query, fuse         lockMat
	layers              []lockLayer
	mask1, mask2, mask3 []lockMat
	first               lockConv
	blocks              []lockBlock
	tell                []lockMat // the voice's keys and values, for every band
	window              [lockWave]float32
	turns               [lockBins][2][lockWave]float32 // cosine and minus sine
	soundOf             [2][lockWave][]float32         // of the spectrum's parts, windowed
	mels                [][]float32
}

// lockConv is a convolution over time, then a rectifier and a batch norm.
type lockConv struct {
	lockMat
	span, apart int // frames that one is made of, and how far those are from each other
	by, plus    []float32
}

type lockBlock struct {
	in, out lockConv
	parts   [lockParts - 1]lockConv
	squeeze [2]lockMat
}

// loadVoiceLock reads VoxLock's model.safetensors. It gives nil if the folder has none.
func loadVoiceLock(dir string) (*voiceLock, error) {
	if paths, err := filepath.Glob(filepath.Join(dir, "*.safetensors")); err != nil || len(paths) == 0 {
		return nil, err
	}
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	const sep, voice = "sep_model.", "spk_ft.context."
	one := l.tensors[sep+"band_masker.mask.0.0.weight"]
	if one == nil {
		return nil, fmt.Errorf("%s: not a voice lock", dir)
	}
	v := &voiceLock{n: max(one.rows, one.cols)}
	n := v.n
	flat := func(name string, size int) []float32 {
		t := l.tensors[name]
		if t == nil || t.dtype != "F32" || t.rows*t.cols != size || len(t.data) != 4*size {
			l.fail("%s: %s isn't there, or not as large as it must be", dir, name)
			return make([]float32, size)
		}
		return t.floats()
	}
	mat := func(name string, in, out int) lockMat {
		return lockMat{in, out, flat(name+".weight", in*out), flat(name+".bias", out)}
	}
	norm := func(name string, n int) lockNorm { return lockNorm{flat(name+".weight", n), flat(name+".bias", n)} }
	if t := l.tensors[sep+"separator.separation.0.band_rnn.proj.weight"]; t != nil {
		v.hidden = t.cols
	}
	lstm := func(name, way string) lockLSTM {
		h, in := v.hidden, n+v.hidden
		m := lockLSTM{lockMat{in, 4 * h, make([]float32, in*4*h), flat(name+".bias_ih_l0"+way, 4*h)}, h}
		a, b := flat(name+".weight_ih_l0"+way, 4*h*n), flat(name+".weight_hh_l0"+way, 4*h*h)
		for i := range 4 * h {
			copy(m.w[i*in:], a[i*n:][:n])
			copy(m.w[i*in+n:], b[i*h:][:h])
		}
		for i, x := range flat(name+".bias_hh_l0"+way, 4*h) {
			m.b[i] += x
		}
		return m
	}
	for i, wide := range lockBands {
		at := strconv.Itoa(i) + "."
		v.splitNorm = append(v.splitNorm, norm(sep+"subband_norm.BN."+at+"0", 3*wide))
		v.split = append(v.split, mat(sep+"subband_norm.BN."+at+"1", 3*wide, n))
		mask := sep + "band_masker.mask." + at
		v.maskNorm = append(v.maskNorm, norm(mask+"0", n))
		v.mask1, v.mask2 = append(v.mask1, mat(mask+"1", n, 4*n)), append(v.mask2, mat(mask+"3", 4*n, 4*n))
		v.mask3 = append(v.mask3, mat(mask+"5", 4*n, 4*wide))
	}
	for i := 0; l.tensors[sep+"separator.separation."+strconv.Itoa(i)+".band_rnn.norm.weight"] != nil; i++ {
		name := sep + "separator.separation." + strconv.Itoa(i) + "."
		v.layers = append(v.layers, lockLayer{
			norm: norm(name+"band_rnn.norm", n), across: norm(name+"band_comm.norm", n),
			time: lstm(name+"band_rnn.rnn", ""), up: lstm(name+"band_comm.rnn", ""), down: lstm(name+"band_comm.rnn", "_reverse"),
			proj: mat(name+"band_rnn.proj", v.hidden, n), join: mat(name+"band_comm.proj", 2*v.hidden, n)})
	}

	// The voice's network.
	conv := func(name, bn string, in, out, span, apart int) lockConv {
		c := lockConv{lockMat: mat(name, in*span, out), span: span, apart: apart, by: make([]float32, out), plus: make([]float32, out)}
		w, b := flat(bn+".weight", out), flat(bn+".bias", out)
		mean, spread := flat(bn+".running_mean", out), flat(bn+".running_var", out)
		for i := range out {
			c.by[i] = w[i] / float32(math.Sqrt(float64(spread[i])+1e-5))
			c.plus[i] = b[i] - mean[i]*c.by[i]
		}
		return c
	}
	const model = voice + "encoder.spk_model."
	wide := 0
	if t := l.tensors[model+"layer1.conv.bias"]; t != nil {
		wide = t.rows * t.cols
	}
	v.first = conv(model+"layer1.conv", model+"layer1.bn", lockMels, wide, 5, 1)
	for i := range 3 {
		name := model + "layer" + strconv.Itoa(i+2) + ".se_res2block."
		b := lockBlock{in: conv(name+"0.conv", name+"0.bn", wide, wide, 1, 1), out: conv(name+"2.conv", name+"2.bn", wide, wide, 1, 1)}
		for j := range b.parts {
			at := strconv.Itoa(j)
			b.parts[j] = conv(name+"1.convs."+at, name+"1.bns."+at, wide/lockParts, wide/lockParts, 3, i+2)
		}
		if t := l.tensors[name+"3.linear1.weight"]; t != nil {
			b.squeeze = [2]lockMat{mat(name+"3.linear1", wide, t.rows), mat(name+"3.linear2", t.rows, wide)}
		}
		v.blocks = append(v.blocks, b)
	}

	// The attention of the sound to the voice: its queries, and what is made of the answer, are for the sound; the rest is for the voice.
	const fuse = voice + "attenFuse."
	in, plus := flat(fuse+"multihead_attn.in_proj_weight", 3*n*n), flat(fuse+"multihead_attn.in_proj_bias", 3*n)
	v.query = lockMat{n, n, in[:n*n], plus[:n]}
	keys := lockMat{n, 2 * n, in[n*n:], plus[n:]}
	out, last := mat(fuse+"multihead_attn.out_proj", n, n), mat(voice+"fusionLayer.fc.linear", n, n)
	v.fuse = joined(&last, &out)
	for i := range lockBands {
		m := mat(fuse+"Linear."+strconv.Itoa(i), wide, n)
		v.tell = append(v.tell, joined(&keys, &m))
	}
	if l.err != nil || len(v.layers) == 0 || v.hidden == 0 || wide == 0 || n%(8*lockHeads) != 0 {
		return nil, errors.Join(l.err, fmt.Errorf("%s: not a voice lock", dir))
	}
	v.tables()
	return v, nil
}

// joined is one matrix that does what b and then a do.
func joined(a, b *lockMat) lockMat {
	m := lockMat{b.in, a.out, make([]float32, b.in*a.out), make([]float32, a.out)}
	for i := range a.out {
		row := a.w[i*a.in:][:a.in]
		for j, k := range row {
			axpy(m.w[i*b.in:][:b.in], b.w[j*b.in:][:b.in], k)
		}
		m.b[i] = a.b[i] + dot(row, b.b)
	}
	return m
}

func (v *voiceLock) tables() {
	for i := range v.window {
		v.window[i] = float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/lockWave))
	}
	for i := range lockWave {
		v.soundOf[0][i], v.soundOf[1][i] = make([]float32, lockBins), make([]float32, lockBins)
	}
	for k := range lockBins {
		by := 2.0 / lockWave
		if k == 0 || k == lockBins-1 {
			by /= 2
		}
		for i := range lockWave {
			sin, cos := math.Sincos(2 * math.Pi * float64(k*i%lockWave) / lockWave)
			v.turns[k][0][i], v.turns[k][1][i] = float32(cos), float32(-sin)
			v.soundOf[0][i][k] = float32(by*cos) * v.window[i]
			if k > 0 && k < lockBins-1 {
				v.soundOf[1][i][k] = float32(-by*sin) * v.window[i]
			}
		}
	}
	// Kaldi's bands: even on the mel scale, from 20 Hz on, each a triangle there.
	mel := func(f float64) float64 { return 1127 * math.Log(1+f/700) }
	low, each := mel(20), (mel(soundRate/2)-mel(20))/(lockMels+1)
	for m := range lockMels {
		row := make([]float32, lockBins)
		for k := range lockBins - 1 {
			at := (mel(float64(k)*soundRate/lockWave) - low) / each
			row[k] = float32(max(0, min(at-float64(m), float64(m)+2-at)))
		}
		v.mels = append(v.mels, row)
	}
}

// parts gives a frame's spectrum, the real and the imaginary part of every bin.
func (v *voiceLock) parts(x []float32, re, im []float32) {
	for k := range lockBins {
		re[k], im[k] = dot(v.turns[k][0][:len(x)], x), dot(v.turns[k][1][:len(x)], x)
	}
}

// sizesOf gives a spectrum's sizes, and those as a vector of length 1.
func sizesOf(re, im, size, one []float32) {
	sum := 0.0
	for k := range size {
		p := float64(re[k])*float64(re[k]) + float64(im[k])*float64(im[k])
		size[k] = float32(math.Sqrt(p))
		sum += p
	}
	by := float32(1 / max(math.Sqrt(sum), 1e-12))
	for k := range size {
		one[k] = size[k] * by
	}
}

// lockedVoice is a voice as the second network knows it.
type lockedVoice struct {
	frames    []float32   // its spectra, a row for a bin
	each      int         // values in such a row
	keys      [][]float32 // of every band and head, a row for a frame
	values    [][]float32 // the same, a row for a value
	keyFrames int
}

// loudest gives the three loudest seconds of a sample's first thirty.
func loudest(x []float32) []float32 {
	const step = 160
	x = x[:min(len(x), lockWithin)]
	if len(x) <= lockSample {
		return x
	}
	sum := make([]float64, len(x)/step+1)
	for i := range len(sum) - 1 {
		sum[i+1] = sum[i] + float64(dot(x[i*step:][:step], x[i*step:][:step]))
	}
	best, most := 0, -1.0
	for i := range len(sum) - lockSample/step {
		if e := sum[i+lockSample/step] - sum[i]; e > most {
			best, most = i, e
		}
	}
	return x[best*step:][:lockSample]
}

// learn takes at least three seconds of a voice.
func (v *voiceLock) learn(sample []float32) (*lockedVoice, error) {
	if len(sample) < lockSample {
		return nil, fmt.Errorf("the voice's sample has %.1f seconds, and it takes at least 3", float64(len(sample))/soundRate)
	}
	sample = loudest(sample)
	k := &lockedVoice{each: len(sample)/lockHop + 1}
	k.frames = make([]float32, lockBins*k.each)
	around := mirrored(sample)
	par(k.each, func(t int) {
		x, re, im, size, one := make([]float32, lockWave), make([]float32, lockBins), make([]float32, lockBins), make([]float32, lockBins), make([]float32, lockBins)
		mul(x, around[t*lockHop:], v.window[:], 1)
		v.parts(x, re, im)
		sizesOf(re, im, size, one)
		for b := range one {
			k.frames[b*k.each+t] = one[b]
		}
	})
	x, frames := v.fbank(sample)
	x = v.first.run(x, frames)
	for i := range v.blocks {
		x = v.blocks[i].run(x, frames)
	}
	wide, head := v.first.out, v.n/lockHeads
	k.keyFrames = frames
	k.keys, k.values = make([][]float32, len(lockBands)*lockHeads), make([][]float32, len(lockBands)*lockHeads)
	par(len(lockBands), func(b int) {
		row := make([]float32, 2*v.n)
		for h := range lockHeads {
			k.keys[b*lockHeads+h], k.values[b*lockHeads+h] = make([]float32, frames*head), make([]float32, head*frames)
		}
		for t := range frames {
			v.tell[b].mul(row, x[t*wide:][:wide])
			for h := range lockHeads {
				copy(k.keys[b*lockHeads+h][t*head:], row[h*head:][:head])
				for i, y := range row[v.n+h*head:][:head] {
					k.values[b*lockHeads+h][i*frames+t] = y
				}
			}
		}
	})
	return k, nil
}

// mirrored puts half a frame of a sound's mirror image at both its ends.
func mirrored(x []float32) []float32 {
	const half = lockWave / 2
	y := make([]float32, len(x)+lockWave)
	copy(y[half:], x)
	for i := range half {
		y[half-1-i], y[half+len(x)+i] = x[1+i], x[len(x)-2-i]
	}
	return y
}

// fbank gives how loud the mels are, a row for a frame, as Kaldi does. The mean of each is taken off.
func (v *voiceLock) fbank(x []float32) (y []float32, frames int) {
	const span, hop = 400, 160
	frames = (len(x)-span)/hop + 1
	y = make([]float32, frames*lockMels)
	par(frames, func(t int) {
		part, re, im := make([]float32, span), make([]float32, lockBins), make([]float32, lockBins)
		mean := 0.0
		for _, s := range x[t*hop:][:span] {
			mean += float64(s) * 32768 / span
		}
		last := x[t*hop]*32768 - float32(mean)
		for i, s := range x[t*hop:][:span] {
			s = s*32768 - float32(mean)
			part[i] = (s - 0.97*last) * float32(0.54-0.46*math.Cos(2*math.Pi*float64(i)/(span-1)))
			last = s
		}
		v.parts(part, re, im)
		for k := range re {
			re[k] = re[k]*re[k] + im[k]*im[k]
		}
		for m, row := range v.mels {
			y[t*lockMels+m] = float32(math.Log(max(float64(dot(row, re)), lockTiny)))
		}
	})
	for m := range lockMels {
		mean := 0.0
		for t := range frames {
			mean += float64(y[t*lockMels+m]) / float64(frames)
		}
		for t := range frames {
			y[t*lockMels+m] -= float32(mean)
		}
	}
	return y, frames
}

// run takes and gives a row for a frame.
func (c *lockConv) run(x []float32, frames int) []float32 {
	in := c.in / c.span
	y := make([]float32, frames*c.out)
	par(frames, func(t int) {
		near := make([]float32, c.in) // as the weights are: the frames of a channel together
		for s := range c.span {
			if from := t + (s-c.span/2)*c.apart; from >= 0 && from < frames {
				for i, v := range x[from*in:][:in] {
					near[i*c.span+s] = v
				}
			}
		}
		row := y[t*c.out:][:c.out]
		c.mul(row, near)
		for i := range row {
			row[i] = max(row[i], 0)*c.by[i] + c.plus[i]
		}
	})
	return y
}

func (b *lockBlock) run(x []float32, frames int) []float32 {
	y := b.in.run(x, frames)
	wide := b.in.out
	each := wide / lockParts
	part := make([]float32, frames*each)
	for j := range b.parts {
		for t := range frames {
			axpy(part[t*each:][:each], y[t*wide+j*each:][:each], 1)
		}
		part = b.parts[j].run(part, frames)
		for t := range frames {
			copy(y[t*wide+j*each:][:each], part[t*each:])
		}
	}
	y = b.out.run(y, frames)
	mean, small := make([]float32, wide), make([]float32, b.squeeze[0].out)
	for t := range frames {
		axpy(mean, y[t*wide:][:wide], 1/float32(frames))
	}
	b.squeeze[0].mul(small, mean)
	for i := range small {
		small[i] = max(small[i], 0)
	}
	b.squeeze[1].mul(mean, small)
	sigmoid(mean)
	for t := range frames {
		muladd(x[t*wide:][:wide], y[t*wide:][:wide], mean, 1)
	}
	return x
}
