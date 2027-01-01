package main

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strconv"
)

// loadVoiceLock reads VoxLock's model.safetensors. It gives nil if the folder has none.
func loadVoiceLock(dir string) (*voiceLock, error) {
	if paths, err := filepath.Glob(filepath.Join(dir, "*.safetensors")); err != nil || len(paths) == 0 {
		return nil, err
	}
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	one := l.tensors[lockSep+"band_masker.mask.0.0.weight"]
	if one == nil {
		return nil, fmt.Errorf("%s: not a voice lock", dir)
	}
	f := &lockFile{l, dir}
	v := &voiceLock{n: max(one.rows, one.cols)}
	if t := l.tensors[lockSep+"separator.separation.0.band_rnn.proj.weight"]; t != nil {
		v.hidden = t.cols
	}
	f.masker(v)
	wide := f.speaker(v)
	f.attention(v, wide)
	if l.err != nil || len(v.layers) == 0 || v.hidden == 0 || wide == 0 || v.n%(8*lockHeads) != 0 {
		return nil, errors.Join(l.err, fmt.Errorf("%s: not a voice lock", dir))
	}
	v.tables()
	return v, nil
}

// Where the file has the two networks.
const (
	lockSep   = "sep_model."
	lockVoice = "spk_ft.context."
)

// lockFile is the open file. What isn't there, or has another size, comes back as zeros, and l.err says so.
type lockFile struct {
	l   *loader
	dir string
}

// masker reads the network that makes the mask.
func (f *lockFile) masker(v *voiceLock) {
	n := v.n
	for i, wide := range lockBands {
		at := strconv.Itoa(i) + "."
		v.splitNorm = append(v.splitNorm, f.norm(lockSep+"subband_norm.BN."+at+"0", 3*wide))
		v.split = append(v.split, f.mat(lockSep+"subband_norm.BN."+at+"1", 3*wide, n))
		mask := lockSep + "band_masker.mask." + at
		v.maskNorm = append(v.maskNorm, f.norm(mask+"0", n))
		v.mask1, v.mask2 = append(v.mask1, f.mat(mask+"1", n, 4*n)), append(v.mask2, f.mat(mask+"3", 4*n, 4*n))
		v.mask3 = append(v.mask3, f.mat(mask+"5", 4*n, 4*wide))
	}
	for i := 0; f.l.tensors[lockSep+"separator.separation."+strconv.Itoa(i)+".band_rnn.norm.weight"] != nil; i++ {
		name := lockSep + "separator.separation." + strconv.Itoa(i) + "."
		v.layers = append(v.layers, lockLayer{
			norm: f.norm(name+"band_rnn.norm", n), across: f.norm(name+"band_comm.norm", n),
			time: f.lstm(v, name+"band_rnn.rnn", ""), up: f.lstm(v, name+"band_comm.rnn", ""), down: f.lstm(v, name+"band_comm.rnn", "_reverse"),
			proj: f.mat(name+"band_rnn.proj", v.hidden, n), join: f.mat(name+"band_comm.proj", 2*v.hidden, n)})
	}
}

// speaker reads the network that learns the voice. It gives the number of its channels, or 0 if it isn't there.
func (f *lockFile) speaker(v *voiceLock) (wide int) {
	const model = lockVoice + "encoder.spk_model."
	if t := f.l.tensors[model+"layer1.conv.bias"]; t != nil {
		wide = t.rows * t.cols
	}
	v.first = f.conv(model+"layer1.conv", model+"layer1.bn", lockMels, wide, 5, 1)
	for i := range 3 {
		name := model + "layer" + strconv.Itoa(i+2) + ".se_res2block."
		b := lockBlock{in: f.conv(name+"0.conv", name+"0.bn", wide, wide, 1, 1), out: f.conv(name+"2.conv", name+"2.bn", wide, wide, 1, 1)}
		for j := range b.parts {
			at := strconv.Itoa(j)
			b.parts[j] = f.conv(name+"1.convs."+at, name+"1.bns."+at, wide/lockParts, wide/lockParts, 3, i+2)
		}
		if t := f.l.tensors[name+"3.linear1.weight"]; t != nil {
			b.squeeze = [2]lockMat{f.mat(name+"3.linear1", wide, t.rows), f.mat(name+"3.linear2", t.rows, wide)}
		}
		v.blocks = append(v.blocks, b)
	}
	return wide
}

// attention reads how the sound attends to the voice: its queries, and what is made of the answer, are for the sound; the rest is for the
// voice.
func (f *lockFile) attention(v *voiceLock, wide int) {
	n := v.n
	const fuse = lockVoice + "attenFuse."
	in, plus := f.flat(fuse+"multihead_attn.in_proj_weight", 3*n*n), f.flat(fuse+"multihead_attn.in_proj_bias", 3*n)
	v.query = lockMat{n, n, in[:n*n], plus[:n]}
	keys := lockMat{n, 2 * n, in[n*n:], plus[n:]}
	out, last := f.mat(fuse+"multihead_attn.out_proj", n, n), f.mat(lockVoice+"fusionLayer.fc.linear", n, n)
	v.fuse = joined(&last, &out)
	for i := range lockBands {
		m := f.mat(fuse+"Linear."+strconv.Itoa(i), wide, n)
		v.tell = append(v.tell, joined(&keys, &m))
	}
}

func (f *lockFile) flat(name string, size int) []float32 {
	t := f.l.tensors[name]
	if t == nil || t.dtype != "F32" || t.rows*t.cols != size || len(t.data) != 4*size {
		f.l.fail("%s: %s isn't there, or not as large as it must be", f.dir, name)
		return make([]float32, size)
	}
	return t.floats()
}

func (f *lockFile) mat(name string, in, out int) lockMat {
	return lockMat{in, out, f.flat(name+".weight", in*out), f.flat(name+".bias", out)}
}

func (f *lockFile) norm(name string, n int) lockNorm {
	return lockNorm{f.flat(name+".weight", n), f.flat(name+".bias", n)}
}

// lstm puts the weights for the input and for the last output side by side, and adds up the two biases. way is the end of their names.
func (f *lockFile) lstm(v *voiceLock, name, way string) lockLSTM {
	n, h, in := v.n, v.hidden, v.n+v.hidden
	m := lockLSTM{lockMat{in, 4 * h, make([]float32, in*4*h), f.flat(name+".bias_ih_l0"+way, 4*h)}, h}
	a, b := f.flat(name+".weight_ih_l0"+way, 4*h*n), f.flat(name+".weight_hh_l0"+way, 4*h*h)
	for i := range 4 * h {
		copy(m.w[i*in:], a[i*n:][:n])
		copy(m.w[i*in+n:], b[i*h:][:h])
	}
	for i, x := range f.flat(name+".bias_hh_l0"+way, 4*h) {
		m.b[i] += x
	}
	return m
}

// conv reads a convolution and the batch norm bn, as one factor and one sum for every channel.
func (f *lockFile) conv(name, bn string, in, out, span, apart int) lockConv {
	c := lockConv{lockMat: f.mat(name, in*span, out), span: span, apart: apart, by: make([]float32, out), plus: make([]float32, out)}
	w, b := f.flat(bn+".weight", out), f.flat(bn+".bias", out)
	mean, spread := f.flat(bn+".running_mean", out), f.flat(bn+".running_var", out)
	for i := range out {
		c.by[i] = w[i] / float32(math.Sqrt(float64(spread[i])+1e-5))
		c.plus[i] = b[i] - mean[i]*c.by[i]
	}
	return c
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
