package main

import (
	"encoding/base64"
	"encoding/json"
)

// keeper keeps a live conversation to one voice, beside the model's work.
type keeper struct {
	in  chan []float32
	out chan letIn
	end chan struct{}
}

func newKeeper(o *onlyVoice, from int) *keeper {
	f := &keeper{in: make(chan []float32, liveBehind), out: make(chan letIn, liveBehind), end: make(chan struct{})}
	go func() {
		for {
			select {
			case <-f.end:
				return
			case x := <-f.in:
				for _, h := range o.add(x) {
					h.ms += from * 1000 / soundRate
					select {
					case f.out <- h:
					case <-f.end:
						return
					}
				}
			}
		}
	}()
	return f
}

func (f *keeper) stop() {
	if f != nil {
		close(f.end)
	}
}

func (f *keeper) pieces() <-chan letIn {
	if f == nil {
		return nil
	}
	return f.out
}

// keepTo reads whose voice is to be heard: {"sample": "..."}, at least three seconds of it as the session's sound is, or null for everybody's.
// The sample is kept nowhere.
func (t *liveTalk) keepTo(raw json.RawMessage, rate int) (*keeper, error) {
	if string(raw) == "null" {
		return nil, nil
	}
	const name = "audio.input.speaker"
	if t.s.voice.lock == nil {
		return nil, badRequest(name + ": this server can't keep to one voice")
	}
	var x struct {
		Sample string `json:"sample"`
	}
	if err := json.Unmarshal(raw, &x); err != nil || x.Sample == "" {
		return nil, badRequest(name + `: want {"sample": "..."} or null`)
	}
	data, err := base64.StdEncoding.DecodeString(x.Sample)
	if err != nil || len(data)%2 != 0 {
		return nil, badRequest(name + ".sample: it isn't pcm16 in base64")
	}
	sample := samplesOf(data)
	if rate == voiceRate {
		sample = (&thinner{}).add(sample)
	}
	voice, err := t.s.voice.lock.learn((&lowCut{}).add(sample))
	if err != nil {
		return nil, badRequest(name+".sample: %v", err)
	}
	return newKeeper(newOnlyVoice(t.s.voice.lock, voice), t.heard), nil
}
