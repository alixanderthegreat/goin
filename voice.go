package main

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

const (
	voiceWords  = 10 // that the voice reads at once, as it was taught
	voiceFewest = 75 // the sounds it may make of them at least,
	voiceEach   = 30 // or for each
)

// voice says what the model answers: the talker makes sound tokens of its words, and the sounder makes them heard. It says one reply at
// a time.
type voice struct {
	mu      sync.Mutex
	on      func(func() error) error // runs a function on the voice's card when it is free
	talker  *talker
	config  *talkerConfig
	sounder *sounder
	turn    *turnSaid
	samples map[string]*picture // a recording of each voice, for the model to hear, if it has one
	live    bool                // it may speak in a live conversation
	lock    *voiceLock          // keeps a live conversation to one voice, or nil
}

// loadVoice puts the voice of the checkpoint in dir on a card, or gives nil if it has none. It speaks as the sound model in the folder
// voice does, or as one of those in voices. A sound is made of noise in steps.
func loadVoice(dir string, g *gpu, steps int) (*voice, error) {
	t, c, err := loadTalker(dir, &g.board)
	if err != nil || t == nil {
		return nil, err
	}
	v := &voice{talker: t, config: c, samples: map[string]*picture{}}
	if v.sounder, err = loadSounder(filepath.Join(dir, "voice"), filepath.Join(dir, "voices"), &g.board, steps); err != nil || v.sounder == nil {
		return nil, err
	}
	if n := len(v.sounder.tokens) / v.sounder.n; n != c.Sounds-1 {
		return nil, errors.New("the talker's sound tokens aren't the sound model's")
	}
	v.on = func(f func() error) error {
		g.line.lock(0)
		defer g.line.unlock()
		return g.d.Do(f)
	}
	for name, x := range v.sounder.voices {
		if x.recording != nil {
			if v.samples[name], err = newSound(x.recording); err != nil {
				return nil, fmt.Errorf("the voice %s: %w", name, err)
			}
		}
	}
	v.turn, err = t.open(nil)
	return v, err
}

// names are the voices it has, the default one first.
func (v *voice) names() []string {
	names := []string{defaultVoice}
	if v != nil && v.sounder != nil {
		others := slices.DeleteFunc(slices.Sorted(maps.Keys(v.sounder.voices)), func(x string) bool { return x == defaultVoice })
		names = append(names, others...)
	}
	return names
}

// named gives the voice that a client asks for.
func (v *voice) named(field, name string) (string, error) {
	if name == "" {
		return defaultVoice, nil
	}
	if names := v.names(); !slices.Contains(names, name) {
		return "", badRequest("%s: there is no voice %q, but %s", field, name, strings.Join(names, ", "))
	}
	return name, nil
}

// word is a token of a reply with what the model made of it.
type word struct {
	id    int
	state []float32
}

// mouth says one reply, as its words come.
type mouth struct {
	v     *voice
	name  string // of the voice
	out   func(sound []float32) error
	words chan word
	done  chan error

	said   []int // the sounds so far
	first  time.Time
	length time.Duration
}

// say starts a reply. What it sounds like goes to out in pieces, from another goroutine.
func (v *voice) say(ctx context.Context, name string, out func(sound []float32) error) *mouth {
	m := &mouth{v: v, name: name, out: out, words: make(chan word, 1<<16), done: make(chan error, 1)}
	go func() { m.done <- m.speak(ctx) }()
	return m
}

// add gives it the next word, and end what is left to say. end waits until all of it is said.
func (m *mouth) add(id int, state []float32) { m.words <- word{id, slices.Clone(state)} }

func (m *mouth) end() error {
	close(m.words)
	return <-m.done
}

func (m *mouth) speak(ctx context.Context) error {
	v := m.v
	v.mu.Lock()
	defer v.mu.Unlock()
	on := func(f func() error) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		return v.on(f)
	}
	v.turn.at, v.turn.random = 0, rand.New(rand.NewPCG(rand.Uint64(), 0))
	heard, err := v.sounder.begin(m.name, on)
	if err != nil {
		return err
	}
	for open := true; open; {
		var ids []int
		var states []float32
		for len(ids) < voiceWords && open {
			var w word
			select {
			case w, open = <-m.words:
			case <-ctx.Done():
				return ctx.Err()
			}
			if open {
				ids, states = append(ids, w.id), append(states, w.state...)
			}
		}
		if len(ids) == 0 && len(m.said) == 0 {
			return nil // there was nothing to say
		}
		marks := []int{v.config.Start}
		if !open {
			marks = []int{v.config.End, v.config.Start}
		}
		x, err := v.talker.read(ids, states, marks, on)
		if err != nil {
			return err
		}
		err = v.talker.utter(v.turn, x, m.said, max(voiceFewest, voiceEach*len(ids)), on, func(id int) error {
			m.said = append(m.said, id)
			if len(m.said)%talkUnit != soundAhead || len(m.said) < talkUnit {
				return nil
			}
			return m.sound(heard, m.said[len(m.said)-talkUnit-soundAhead:], false, on)
		})
		if err != nil {
			return err
		}
	}
	made := max(0, len(m.said)-soundAhead) / talkUnit * talkUnit
	if made == len(m.said) {
		return nil
	}
	return m.sound(heard, m.said[made:], true, on)
}

func (m *mouth) sound(t *voiced, tokens []int, last bool, on func(func() error) error) error {
	mels, err := m.v.sounder.spectrum(t, tokens, nil, last, on)
	if err != nil {
		return err
	}
	x, err := m.v.sounder.hear(t, mels, last, on)
	if err != nil || len(x) == 0 {
		return err
	}
	if m.first.IsZero() {
		m.first = time.Now()
	}
	m.length += time.Duration(len(x)) * time.Second / voiceRate
	return m.out(x)
}

// utter reads the vectors x and says what follows, until the voice ends the piece, or most sounds. before are those it said already.
func (t *talker) utter(k *turnSaid, x []float32, before []int, most int, on func(func() error) error, each func(id int) error) error {
	n := t.c.Hidden
	if k.at+len(x)/n+most > talkRoom { // it goes on without what it said long ago
		k.at = 0
	}
	said := slices.Clone(before)
	s := sampler{temperature: 0.8, topP: 0.85, topK: 25, random: k.random}
	for range most {
		t.mu.Lock()
		err := on(func() error { return t.step(k, x) })
		row := slices.Clone(t.row)
		t.mu.Unlock()
		if err != nil {
			return err
		}
		k.at += len(x) / n
		if len(said) == 0 {
			s.topK, s.topP = 0, 1
		} else {
			s.topK, s.topP = 25, 0.85
			repeated(row, said, 1.05)
		}
		id := s.pick(row, nil)
		if id < 0 || id == t.size-1 {
			return nil
		}
		said = append(said, id)
		if err := each(id); err != nil {
			return err
		}
		x = t.sounds[id*n:][:n]
	}
	return nil
}

// shorts gives samples as 16 bits.
func shorts(x []float32) []byte {
	data := make([]byte, 0, 2*len(x))
	for _, v := range x {
		data = binary.LittleEndian.AppendUint16(data, uint16(int16(math.Round(float64(max(-1, min(1, v)))*32767))))
	}
	return data
}

// wavFile gives samples of 16 bits as a file.
func wavFile(data []byte, rate int) []byte {
	h := binary.LittleEndian
	x := h.AppendUint32([]byte("RIFF"), uint32(36+len(data)))
	x = h.AppendUint32(append(x, "WAVEfmt "...), 16)
	x = h.AppendUint16(h.AppendUint16(x, 1), 1) // whole numbers, one channel
	x = h.AppendUint32(h.AppendUint32(x, uint32(rate)), uint32(2*rate))
	x = h.AppendUint16(h.AppendUint16(x, 2), 16)
	return append(h.AppendUint32(append(x, "data"...), uint32(len(data))), data...)
}

// spokenAudio is what a request says of the sound of its answer, as OpenAI has it.
type spokenAudio struct {
	Voice  string `json:"voice"`
	Format string `json:"format"`
}

// readVoice tells whether the answer is to be spoken, and refuses what goin can't do of it.
func (q *order) readVoice(v *voice) error {
	q.spoken = slices.Contains(q.Modalities, "audio")
	for _, x := range q.Modalities {
		if x != "text" && x != "audio" {
			return badRequest("modalities: only text and audio are supported, not %q", x)
		}
	}
	if !q.spoken {
		return nil
	}
	if q.Audio == nil {
		q.Audio = &spokenAudio{}
	}
	if q.Audio.Format == "" {
		q.Audio.Format = map[bool]string{true: "pcm16", false: "wav"}[q.Stream]
	}
	switch {
	case v == nil:
		return badRequest("modalities: this server has no voice")
	case q.Grammar != "":
		return badRequest("a grammar and a spoken answer aren't supported together")
	case omniThinks(&q.chat):
		return badRequest("reasoning and a spoken answer aren't supported together")
	case q.Audio.Format != "pcm16" && (q.Audio.Format != "wav" || q.Stream):
		return badRequest("audio: format %q isn't supported; it is pcm16, or wav for an answer in one piece", q.Audio.Format)
	}
	name, err := v.named("audio.voice", q.Audio.Voice)
	q.Audio.Voice = name
	return err
}

// spokenAnswer is the sound of an answer: in the stream as it comes, or in one piece.
type spokenAnswer struct {
	mouth *mouth
	id    string
	all   []byte
}

func (s *server) speak(ctx context.Context, q *order, a *answer, out *stream) *spokenAnswer {
	p := &spokenAnswer{id: "audio-" + a.id}
	p.mouth = s.voice.say(ctx, q.Audio.Voice, func(x []float32) error {
		data := shorts(x)
		if out == nil {
			p.all = append(p.all, data...)
			return nil
		}
		out.chunk(map[string]any{"audio": map[string]any{"id": p.id, "data": base64.StdEncoding.EncodeToString(data)}}, nil)
		return nil
	})
	return p
}

func (p *spokenAnswer) message(format, said string) any {
	data := p.all
	if format == "wav" {
		data = wavFile(data, voiceRate)
	}
	return map[string]any{"id": p.id, "data": base64.StdEncoding.EncodeToString(data), "transcript": said, "expires_at": time.Now().Unix()}
}
