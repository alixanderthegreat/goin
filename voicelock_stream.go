package main

import "math"

// lockStream is a sound under way that only one voice comes through.
type lockStream struct {
	v     *voiceLock
	voice *lockedVoice
	h, c  [][]float32 // of every layer, for all bands

	head     []float32 // the first samples, until their mirror image is known
	waiting  []float32 // samples that no frame has used up
	sum, by  []float32 // the frames so far, and their windows
	dropping int
}

func (v *voiceLock) stream(voice *lockedVoice) *lockStream {
	s := &lockStream{v: v, voice: voice, sum: make([]float32, lockWave), by: make([]float32, lockWave)}
	for range v.layers {
		s.h, s.c = append(s.h, make([]float32, len(lockBands)*v.hidden)), append(s.c, make([]float32, len(lockBands)*v.hidden))
	}
	return s
}

// add takes any number of samples, and gives those that are done, about 24 ms behind.
func (s *lockStream) add(x []float32) (y []float32) {
	if s.waiting == nil {
		const half = lockWave / 2
		if s.head = append(s.head, x...); len(s.head) <= half {
			return nil
		}
		s.waiting = make([]float32, half, half+len(s.head))
		for i := range half {
			s.waiting[half-1-i] = s.head[1+i]
		}
		x, s.head, s.dropping = s.head, nil, half
	}
	s.waiting = append(s.waiting, x...)
	if len(s.waiting) < lockWave {
		return nil
	}
	frames := (len(s.waiting)-lockWave)/lockHop + 1
	parts := s.v.run(s, s.waiting, frames)
	for t := range frames {
		axpy(s.sum, parts[t*lockWave:][:lockWave], 1)
		muladd(s.by, s.v.window[:], s.v.window[:], 1)
		for i, v := range s.sum[:lockHop] {
			if s.by[i] > 1e-11 {
				v /= s.by[i]
			}
			y = append(y, v*lockGain)
		}
		clear(s.sum[copy(s.sum, s.sum[lockHop:]):])
		clear(s.by[copy(s.by, s.by[lockHop:]):])
	}
	s.waiting = append(make([]float32, 0, lockWave+len(x)), s.waiting[frames*lockHop:]...)
	gone := min(s.dropping, len(y))
	s.dropping -= gone
	return y[gone:]
}

// run gives the sound of every frame, windowed.
func (v *voiceLock) run(s *lockStream, sound []float32, frames int) []float32 {
	n, bands := v.n, len(lockBands)
	re, im, seen := make([]float32, frames*lockBins), make([]float32, frames*lockBins), make([]float32, frames*lockBins)
	x := make([]float32, frames*bands*n) // for a frame, a row for a band
	par(frames, func(t int) {
		re, im, seen := re[t*lockBins:][:lockBins], im[t*lockBins:][:lockBins], seen[t*lockBins:][:lockBins]
		part, size := make([]float32, lockWave), make([]float32, lockBins)
		mul(part, sound[t*lockHop:], v.window[:], 1)
		v.parts(part, re, im)
		sizesOf(re, im, size, seen)
		s.voice.like(size, seen)
	})
	v.divide(x, re, im, seen, frames, s.voice)
	for i := range v.layers {
		l := &v.layers[i]
		inGroups(bands, func(first, count int) {
			h, c := s.h[i][first*v.hidden:], s.c[i][first*v.hidden:]
			wide := l.time.in
			in, gates, more := make([]float32, count*wide), make([]float32, count*4*v.hidden), make([]float32, count*n)
			for j := range count {
				copy(in[j*wide+n:][:v.hidden], h[j*v.hidden:])
			}
			for t := range frames {
				rows := x[(t*bands+first)*n:]
				for j := range count {
					l.norm.apply(in[j*wide:][:n], rows[j*n:][:n], 1e-5)
				}
				l.time.step(in, gates, c, count)
				l.proj.mulAll(more, n, in[n:], wide, count)
				axpy(rows[:count*n], more, 1)
			}
			for j := range count {
				copy(h[j*v.hidden:][:v.hidden], in[j*wide+n:])
			}
		})
		l.between(x, n, frames)
	}
	v.masked(x, re, im, frames)
	y := make([]float32, frames*lockWave)
	par(frames, func(t int) {
		re, im := re[t*lockBins:][:lockBins], im[t*lockBins:][:lockBins]
		for i := range lockWave {
			y[t*lockWave+i] = dot(v.soundOf[0][i], re) + dot(v.soundOf[1][i], im)
		}
	})
	return y
}

// like sets one, the sizes of a spectrum as a unit vector, to how much of them is as in the voice's frames that are like it.
func (k *lockedVoice) like(size, one []float32) {
	near := make([]float32, k.each)
	for b, x := range one {
		axpy(near, k.frames[b*k.each:][:k.each], x)
	}
	softmax(near)
	sum := 0.0
	for b := range one {
		one[b] = dot(k.frames[b*k.each:][:k.each], near)
		sum += float64(one[b]) * float64(one[b])
	}
	by := float32(1 / max(math.Sqrt(sum), 1e-12))
	for b := range one {
		one[b] *= by
	}
	along := dot(size, one)
	for b := range one {
		one[b] *= along
	}
}

// inGroups runs f for parts of n things, each as many as are worth doing together.
func inGroups(n int, f func(first, count int)) {
	const group = 6
	par((n+group-1)/group, func(i int) { f(i*group, min(group, n-i*group)) })
}

// divide makes a row for every band of a frame, and tells it of the voice.
func (v *voiceLock) divide(x, re, im, seen []float32, frames int, voice *lockedVoice) {
	n, head, step := v.n, v.n/lockHeads, len(lockBands)*v.n
	scale := float32(1 / math.Sqrt(float64(head)))
	par(len(lockBands), func(b int) {
		wide, at := lockBands[b], 0
		for _, w := range lockBands[:b] {
			at += w
		}
		part := make([]float32, frames*3*wide)
		for t := range frames {
			row := part[t*3*wide:][:3*wide]
			for i, from := range [][]float32{re, im, seen} {
				copy(row[i*wide:][:wide], from[t*lockBins+at:])
			}
			v.splitNorm[b].apply(row, row, lockTiny)
		}
		v.split[b].mulAll(x[b*n:], step, part, 3*wide, frames)
		q, got, near := make([]float32, frames*n), make([]float32, frames*n), make([]float32, frames*voice.keyFrames)
		v.query.mulAll(q, n, x[b*n:], step, frames)
		none := make([]float32, max(head, voice.keyFrames))
		for h := range lockHeads {
			keys := lockMat{head, voice.keyFrames, voice.keys[b*lockHeads+h], none}
			values := lockMat{voice.keyFrames, head, voice.values[b*lockHeads+h], none}
			keys.mulAll(near, voice.keyFrames, q[h*head:], n, frames)
			for t := range frames {
				row := near[t*voice.keyFrames:][:voice.keyFrames]
				for i := range row {
					row[i] *= scale
				}
				softmax(row)
			}
			values.mulAll(got[h*head:], n, near, voice.keyFrames, frames)
		}
		v.fuse.mulAll(q, n, got, n, frames)
		for t := range frames {
			row := x[t*step+b*n:][:n]
			mul(row, row, q[t*n:], 1)
		}
	})
}

// between passes on what a frame's bands know, up and down.
func (l *lockLayer) between(x []float32, n, frames int) {
	hidden, wide, bands := l.up.hidden, l.up.in, len(x)/n/frames
	all, both := make([]float32, len(x)), make([]float32, frames*bands*2*hidden)
	for t := range frames {
		l.across.apply(all[t*bands*n:][:bands*n], x[t*bands*n:][:bands*n], 1e-5)
	}
	inGroups(frames, func(first, count int) {
		for way, m := range [2]*lockLSTM{&l.up, &l.down} {
			in, gates, c := make([]float32, count*wide), make([]float32, count*4*hidden), make([]float32, count*hidden)
			for i := range bands {
				b := i
				if way == 1 {
					b = bands - 1 - i
				}
				for t := range count {
					copy(in[t*wide:][:n], all[((first+t)*bands+b)*n:])
				}
				m.step(in, gates, c, count)
				for t := range count {
					copy(both[(((first+t)*bands+b)*2+way)*hidden:][:hidden], in[t*wide+n:])
				}
			}
		}
		rows := all[first*bands*n:][:count*bands*n]
		l.join.mulAll(rows, n, both[first*bands*2*hidden:], 2*hidden, count*bands)
		axpy(x[first*bands*n:][:len(rows)], rows, 1)
	})
}

// masked leaves of the spectra what is the voice's.
func (v *voiceLock) masked(x, re, im []float32, frames int) {
	n := v.n
	par(len(lockBands), func(i int) {
		wide, at := lockBands[i], 0
		for _, w := range lockBands[:i] {
			at += w
		}
		a, b, m := make([]float32, frames*4*n), make([]float32, frames*4*n), make([]float32, frames*4*wide)
		for t := range frames {
			v.maskNorm[i].apply(b[t*n:][:n], x[(t*len(lockBands)+i)*n:][:n], lockTiny)
		}
		v.mask1[i].mulAll(a, 4*n, b, n, frames)
		tanh(a)
		v.mask2[i].mulAll(b, 4*n, a, 4*n, frames)
		tanh(b)
		v.mask3[i].mulAll(m, 4*wide, b, 4*n, frames)
		for t := range frames {
			m, re, im := m[t*4*wide:][:4*wide], re[t*lockBins+at:], im[t*lockBins+at:]
			sigmoid(m[2*wide:])
			for k := range wide {
				r, j := m[k]*m[2*wide+k], m[wide+k]*m[3*wide+k]
				re[k], im[k] = re[k]*r-im[k]*j, re[k]*j+im[k]*r
			}
		}
	})
}
