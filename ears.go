package main

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/alixanderthegreat/goin/cuda"
)

const (
	earsChunk = 50 // places that hear each other and all before them, a second of sound
	earsPool  = 5  // places in a token
	// mostSound is how much a request's sound may be, in samples: less than has tokens of its own.
	mostSound = 20 * 60 * soundRate
)

// ears are what MiniCPM-o hears with: a Whisper's encoder that never listens ahead of the second it is in, and two layers that make
// its places the model's tokens, ten to a second. They are on a card with other parts, and use its memory and stream.
type ears struct {
	whisper
	mu     sync.Mutex
	first  halfMat // then what is below 0 goes, and five places become one
	second halfMat
}

// partNames start the names of the tensors that aren't the language model's.
var partNames = []string{"apm.", "audio_projection_layer.", "vpm.", "resampler.", "tts."}

func isPart(name string) bool {
	return slices.ContainsFunc(partNames, func(s string) bool { return strings.HasPrefix(name, s) })
}

// loadEars puts the ears of the checkpoint in dir on a card. It gives nil if it has none.
func loadEars(dir string, on *board, out int) (*ears, error) {
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var file struct {
		Ears  *whisperConfig `json:"audio_config"`
		Pool  int            `json:"audio_pool_step"`
		Chunk float64        `json:"audio_chunk_length"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	l, err := openFiles(dir)
	if err != nil {
		return nil, err
	}
	c := file.Ears
	if c == nil || l.tensors["apm.conv1.weight"] == nil {
		return nil, nil
	}
	if c.ModelType != "whisper" || c.Act != "gelu" || c.Scaled || c.Mels != 80 || c.Frames != windowFrames/2 || c.EncLayers < 1 || c.EncHeads < 1 ||
		c.Hidden != c.EncHeads*whisperHead || c.EncInner < 1 || file.Pool != earsPool || file.Chunk != 1 {
		return nil, fmt.Errorf("%s: unsupported ears", path)
	}
	for name, t := range l.tensors {
		if !isPart(name) {
			delete(l.tensors, name)
		} else if size := map[string]int{"BF16": 2, "F16": 2, "F32": 4}[t.dtype]; size == 0 || len(t.data) != t.rows*t.cols*size {
			return nil, fmt.Errorf("%s: %s has an unsupported type, %s, or the wrong size", t.path, name, t.dtype)
		}
	}
	e := &ears{whisper: whisper{c: c, g: &board{d: on.d, s: on.s}}}
	err = on.d.Do(func() (err error) {
		g := e.g
		if g.k, err = g.d.Speech(); err != nil {
			return fmt.Errorf("sound: %w", err)
		}
		u, n, rows := whisperLoader{l: l, g: g, n: c.Hidden}, c.Hidden, c.Frames
		e.encoder(&u, "apm.")
		e.first, e.second = u.matrix("audio_projection_layer.linear1", out, n, n, true), u.matrix("audio_projection_layer.linear2", out, out, out, true)
		for i := range e.enc {
			a := &e.enc[i].self
			a.keys, a.value = g.alloc(rows*n), g.alloc(rows*n)
		}
		e.mels, e.x, e.normed, e.seen = g.alloc(c.Mels*windowFrames), g.alloc(rows*n), g.alloc(rows*n), g.alloc(earsChunk*n)
		e.wide = g.alloc(max(rows*3*n, windowFrames*3*c.Mels, earsChunk*c.EncInner, rows*out))
		e.q = g.alloc(windowFrames * n)
		return errors.Join(l.err, g.err)
	})
	if err != nil {
		return nil, err
	}
	return e, nil
}

// newSound makes a sound of samples that a prompt can have, as a picture of one row.
func newSound(samples []float32) (*picture, error) {
	if len(samples) > mostSound {
		return nil, fmt.Errorf("%d seconds are too many: at most %d", len(samples)/soundRate, mostSound/soundRate)
	}
	tokens := 0
	for from := 0; from < len(samples); from += windowSound {
		tokens += soundPlaces(min(len(samples)-from, windowSound)) / earsPool
	}
	if tokens == 0 {
		return nil, errors.New("it is too short to hear")
	}
	p := &picture{rows: 1, cols: tokens, sound: samples}
	p.id = idOf(firstPicture, func(w io.Writer) {
		fmt.Fprintln(w, "sound", len(samples))
		binary.Write(w, binary.LittleEndian, samples)
	})
	return p, nil
}

// omniSenses make what the model takes in from what a chat has.
type omniSenses struct{}

func (omniSenses) picture(string) (*picture, error) {
	return nil, errors.New("this server takes no pictures")
}
func (omniSenses) video([]string, float64) (*video, error) {
	return nil, errors.New("this server takes no pictures")
}

// hear takes a WAV file in base64.
func (omniSenses) hear(data string) (*picture, error) {
	file, err := base64.StdEncoding.DecodeString(data)
	if err != nil {
		return nil, err
	}
	samples, err := readWAV(file)
	if err != nil {
		return nil, err
	}
	return newSound(samples)
}

// soundFrames is how many frames so many samples have, and soundPlaces how many places the encoder makes of them.
func soundFrames(samples int) int { return (samples + melHop - 1) / melHop }
func soundPlaces(samples int) int { return (soundFrames(samples) + 1) / 2 }

// hear gives a sound's tokens their vectors, half a minute at a time: the model knows no longer sounds. on runs a function on the card
// when it is this sequence's turn.
func (e *ears) hear(p *picture, on func(func() error) error) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	vectors := make([]float32, 0, p.cols*e.second.out)
	for from := 0; from < len(p.sound); from += windowSound {
		sound := p.sound[from:min(from+windowSound, len(p.sound))]
		all, whole := melsOf(sound, e.c.Mels)
		frames := soundFrames(len(sound))
		mels := make([]float32, e.c.Mels*frames)
		for m := range e.c.Mels {
			copy(mels[m*frames:][:frames], all[m*whole:])
		}
		some, err := e.window(mels, frames, on)
		if err != nil {
			return err
		}
		vectors = append(vectors, some...)
	}
	if len(vectors) != p.cols*e.second.out {
		return fmt.Errorf("a sound of %d tokens gave %d values", p.cols, len(vectors))
	}
	p.vectors = vectors
	return nil
}

func (e *ears) window(mels []float32, frames int, on func(func() error) error) ([]float32, error) {
	g, s, n, out, rows, x := e.g, e.g.s, e.c.Hidden, e.first.out, (frames+1)/2, e.x
	defer func() { e.x = x }()
	if err := on(func() error { e.convolve(mels, frames); return s.Sync() }); err != nil {
		return nil, err
	}
	for at := 0; at < rows; at += earsChunk {
		some := min(earsChunk, rows-at)
		e.x = x + cuda.Buf(4*at*n)
		err := on(func() error {
			for i := range e.enc {
				b := &e.enc[i]
				e.look(&b.self, some, at, -1)
				e.think(b, some)
			}
			return s.Sync()
		})
		if err != nil {
			return nil, err
		}
	}
	e.x = x
	tokens := rows / earsPool
	if tokens == 0 {
		return nil, nil
	}
	places, y := make([]float32, rows*out), make([]float32, tokens*out)
	err := on(func() error {
		e.normalize(&e.encNorm, rows)
		g.gemm(&e.first, e.normed, e.wide, rows, false)
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(places, e.wide)
	})
	if err != nil {
		return nil, err
	}
	// The mean of five products with the second layer is the product with the mean.
	par(tokens, func(t int) {
		for i := range earsPool {
			for j, v := range places[(t*earsPool+i)*out:][:out] {
				y[t*out+j] += max(v, 0) / earsPool
			}
		}
	})
	err = on(func() error {
		s.Upload(e.wide, y)
		g.gemm(&e.second, e.wide, e.normed, tokens, false)
		if err := s.Sync(); err != nil {
			return err
		}
		return cuda.Download(y, e.normed)
	})
	return y, err
}
