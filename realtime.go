package main

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"
)

const (
	liveLongest = time.Hour
	liveBehind  = 64 // messages that may wait
)

// liveSession is what a client says of a session, as OpenAI has it.
type liveSession struct {
	Instructions *string           `json:"instructions"`
	Modalities   []string          `json:"output_modalities"`
	Tools        []json.RawMessage `json:"tools"`
	Audio        struct {
		Input struct {
			Format  liveFormat      `json:"format"`
			Speaker json.RawMessage `json:"speaker"` // ours: whose voice is the only one that is heard, or null
		} `json:"input"`
		Output struct {
			Format liveFormat `json:"format"`
			Voice  string     `json:"voice"`
		} `json:"output"`
	} `json:"audio"`
}

type liveFormat struct {
	Type string `json:"type"`
	Rate int    `json:"rate"`
}

// liveEvent is what a client may send.
type liveEvent struct {
	Type    string      `json:"type"`
	Session liveSession `json:"session"`
	Audio   string      `json:"audio"`
	Item    struct {
		Type    string `json:"type"`
		Call    string `json:"call_id"`
		Output  string `json:"output"`
		Content []struct {
			Type   string `json:"type"`
			Text   string `json:"text"`
			Image  string `json:"image_url"`
			Detail string `json:"detail"`
		} `json:"content"`
	} `json:"item"`
}

// liveTalk is a live conversation with a client.
type liveTalk struct {
	s     *server
	w     *socket
	id    string
	l     *live
	leave func() // when nothing can be sent any more

	begun   bool
	rate    int // of the sound that comes in
	thin    thinner
	waiting []float32
	frame   *liveFrame
	news    []liveNews
	hush    bool
	asked   []string // the calls without an answer
	only    *keeper  // if only one voice is heard
	heard   int      // samples that came

	speaking string // the name of what that voice says
	written  bool   // it answers in text

	reply, item string // the turn's names
	said        strings.Builder
	turns       int
}

// realtime is a conversation over a WebSocket, with the events of OpenAI's live sessions. The model hears all the time, and decides itself when to speak.
func (s *server) realtime(w http.ResponseWriter, r *http.Request) {
	begin := time.Now()
	if model := r.URL.Query().Get("model"); model != "" && model != s.name && !slices.Contains(s.also, model) {
		writeError(w, &apiError{http.StatusNotFound, fmt.Sprintf("the model %q isn't here", model)})
		return
	}
	// A page of any site may open a WebSocket to a server that its visitor can reach.
	if from := r.Header.Get("Origin"); from != "" {
		if u, err := url.Parse(from); err != nil || u.Host != r.Host {
			writeError(w, &apiError{http.StatusForbidden, "this page isn't of this server"})
			return
		}
	}
	if !s.live.TryLock() {
		writeError(w, &apiError{http.StatusTooManyRequests, "another live conversation is under way"})
		return
	}
	defer s.live.Unlock()
	marks, err := s.t.liveMarks()
	if err != nil {
		writeError(w, &apiError{http.StatusNotImplemented, err.Error()})
		return
	}
	c, err := upgrade(w, r, "realtime")
	if err != nil {
		writeError(w, s.known(r.Context(), err))
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), liveLongest)
	defer cancel()
	t := &liveTalk{s: s, w: c, id: "sess_" + strings.ToLower(rand.Text()), rate: voiceRate, leave: cancel}
	t.l = &live{t: s.t, m: marks, out: t, voice: &liveVoice{v: s.voice, name: defaultVoice}, sample: s.voice.samples[defaultVoice]}
	units, err := t.run(ctx)
	code, why := uint16(1000), ""
	switch {
	case errors.Is(err, errClosed) || errors.Is(err, context.Canceled):
	case errors.Is(err, context.DeadlineExceeded):
		why = "an hour is the most"
	case err != nil:
		known := s.known(ctx, err)
		t.fail(known)
		code, why = 1011, known.text
	}
	c.close(code, why)
	s.log.Printf("live: GET /v1/realtime model=%s seconds=%d turns=%d calls=%d spoken=%dms slowest=%dms total=%dms id=%s", s.name, units, t.turns, t.l.calls,
		t.l.voice.length.Milliseconds(), t.l.slow.Milliseconds(), time.Since(begin).Milliseconds(), t.id)
}

func (t *liveTalk) run(ctx context.Context) (units int, err error) {
	events, gone := make(chan liveEvent, liveBehind), make(chan error, 1)
	go func() { gone <- t.listen(ctx, events) }()
	defer t.w.c.Close()
	defer func() { t.only.stop() }()

	t.l.seen = pictures{}
	t.l.ids = t.l.prefix()
	k, err := t.s.talks.take(ctx, t.l.ids)
	if err != nil {
		return 0, err
	}
	defer t.s.talks.give(k)
	defer k.show(nil)
	drafts := k.drafts
	k.drafts = 0
	defer func() { k.drafts = drafts }()
	e, ok := k.e.(liveEars)
	if !ok {
		return 0, errors.New("the engine can't hear a live sound")
	}
	e.mind(true)
	defer e.mind(false)
	t.l.k = k
	defer t.l.stop()

	t.send(map[string]any{"type": "session.created", "session": t.session()})
	for {
		select {
		case <-ctx.Done():
			return units, ctx.Err()
		case err := <-gone:
			return units, err
		case h := <-t.only.pieces():
			t.passed(h)
		case x := <-events:
			if err := t.take(ctx, x); err != nil {
				var known *apiError
				if !errors.As(err, &known) {
					return units, err
				}
				t.fail(known)
			}
		}
		for len(t.waiting) >= liveSecond {
			if !t.begun {
				t.begun = true
				t.l.frame = t.frame
				if err := t.l.start(ctx); err != nil {
					return units, err
				}
			}
			second := slices.Clone(t.waiting[:liveSecond])
			t.waiting = append(t.waiting[:0], t.waiting[liveSecond:]...)
			frame, news, hush := t.frame, t.news, t.hush
			t.frame, t.news, t.hush = nil, nil, false
			if err := t.l.next(ctx, second, frame, news, hush); err != nil {
				return units, err
			}
			units++
		}
	}
}

// listen passes on what the client sends.
func (t *liveTalk) listen(ctx context.Context, events chan<- liveEvent) error {
	for {
		kind, data, err := t.w.receive()
		if err != nil {
			if ctx.Err() == nil && !errors.Is(err, errClosed) {
				err = errors.Join(errClosed, err)
			}
			return err
		}
		var x liveEvent
		if kind != wsText || json.Unmarshal(data, &x) != nil {
			t.fail(badRequest("a message that isn't an event").(*apiError))
			continue
		}
		select {
		case events <- x:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// take does what an event asks for.
func (t *liveTalk) take(ctx context.Context, x liveEvent) error {
	switch x.Type {
	case "session.update":
		if err := t.update(&x.Session); err != nil {
			return err
		}
		if t.begun {
			if err := t.l.anew(ctx, 0); err != nil {
				return err
			}
		}
		t.send(map[string]any{"type": "session.updated", "session": t.session()})
	case "input_audio_buffer.append":
		data, err := base64.StdEncoding.DecodeString(x.Audio)
		if err != nil || len(data)%2 != 0 {
			return badRequest("audio: it isn't pcm16 in base64")
		}
		samples := samplesOf(data)
		if t.rate == voiceRate {
			samples = t.thin.add(samples)
		}
		t.heard += len(samples)
		if t.only == nil {
			t.waiting = append(t.waiting, samples...)
			break
		}
		for sent := false; !sent; {
			select {
			case t.only.in <- samples:
				sent = true
			case h := <-t.only.out:
				t.passed(h)
			case <-ctx.Done():
				return ctx.Err()
			}
		}
	case "input_audio_buffer.clear":
		t.waiting = nil
	case "response.cancel":
		t.hush = true
	case "conversation.item.create":
		return t.add(&x)
	case "input_audio_buffer.commit", "response.create": // the model does these when it wants to
	default:
		return badRequest("the event %q isn't supported", x.Type)
	}
	return nil
}

// samplesOf reads pcm16.
func samplesOf(data []byte) []float32 {
	x := make([]float32, len(data)/2)
	for i := range x {
		x[i] = float32(int16(binary.LittleEndian.Uint16(data[2*i:]))) / 32768
	}
	return x
}

// add takes what is no sound: what a call gave, a picture, or words.
func (t *liveTalk) add(x *liveEvent) error {
	switch x.Item.Type {
	case "function_call_output":
		at := slices.Index(t.asked, x.Item.Call)
		if at < 0 {
			return badRequest("there is no call %q without an answer", x.Item.Call)
		}
		t.asked = slices.Delete(t.asked, at, at+1)
		t.news = append(t.news, liveNews{x.Item.Call, x.Item.Output})
	case "message":
		for _, c := range x.Item.Content {
			switch c.Type {
			case "input_text":
				t.news = append(t.news, liveNews{text: c.Text})
			case "input_image":
				e, ok := t.s.eyes.(omniSenses)
				if !ok || !e.sees {
					return badRequest("this server takes no pictures")
				}
				if c.Detail != "" && !slices.Contains([]string{"auto", "low", "high"}, c.Detail) {
					return badRequest("detail: it is auto, low or high, and not %q", c.Detail)
				}
				rgb, w, h, err := readImage(c.Image)
				if err != nil {
					return badRequest("image_url: %v", err)
				}
				t.frame = newLiveFrame(rgb, w, h, c.Detail, e.marks)
			default:
				return badRequest("content of type %q isn't supported", c.Type)
			}
		}
	default:
		return badRequest("an item of type %q isn't supported", x.Item.Type)
	}
	return nil
}

// update changes the session, all of it or nothing.
func (t *liveTalk) update(x *liveSession) error {
	rate := t.rate
	if f := x.Audio.Input.Format; f.Type != "" || f.Rate != 0 {
		if rate = f.Rate; f.Type != "audio/pcm" || rate != voiceRate && rate != soundRate {
			return badRequest("audio.input.format: only audio/pcm of %d or %d samples a second is supported", voiceRate, soundRate)
		}
	}
	if f := x.Audio.Output.Format; (f.Type != "" || f.Rate != 0) && (f.Type != "audio/pcm" || f.Rate != voiceRate && f.Rate != 0) {
		return badRequest("audio.output.format: only audio/pcm of %d samples a second is supported", voiceRate)
	}
	name := x.Audio.Output.Voice
	if name != "" {
		if _, err := t.s.voice.named("audio.output.voice", name); err != nil {
			return err
		}
	}
	written := t.written
	switch {
	case len(x.Modalities) == 1 && x.Modalities[0] == "text":
		written = true
	case len(x.Modalities) == 1 && x.Modalities[0] == "audio":
		written = false
	case len(x.Modalities) != 0:
		return badRequest("output_modalities: it is [\"audio\"] or [\"text\"]")
	}
	if written != t.written && t.begun {
		return badRequest("output_modalities can't change in a conversation")
	}
	only, keep := t.only, true
	if raw := x.Audio.Input.Speaker; raw != nil {
		var err error
		if only, err = t.keepTo(raw, rate); err != nil {
			return err
		}
		keep = false
	}
	tools := t.l.tools
	if x.Tools != nil {
		tools = nil
		for i, raw := range x.Tools {
			f, err := readLiveTool(raw)
			if err != nil {
				if !keep {
					only.stop()
				}
				return badRequest("tools: tool %d: %v", i, err)
			}
			tools = append(tools, f)
		}
	}
	if !keep {
		t.only.stop()
		t.only = only
	}
	if name != "" && name != t.l.voice.name { // from the next reply on: one that it is saying keeps its voice
		if err := t.l.wait(); err != nil {
			return err
		}
		t.l.voice.name, t.l.sample = name, t.s.voice.samples[name]
	}
	t.rate, t.written, t.l.tools = rate, written, tools
	if x.Instructions != nil {
		t.l.who = *x.Instructions
	}
	return nil
}

func (t *liveTalk) session() any {
	tools := []json.RawMessage{}
	for _, x := range t.l.tools {
		tools = append(tools, json.RawMessage(x.raw))
	}
	input := map[string]any{"format": liveFormat{"audio/pcm", t.rate}}
	if t.s.voice.lock != nil {
		input["speaker"] = nil
		if t.only != nil {
			input["speaker"] = map[string]any{"set": true}
		}
	}
	return map[string]any{"type": "realtime", "id": t.id, "object": "realtime.session", "model": t.s.name, "instructions": t.l.who, "tools": tools,
		"output_modalities": []string{map[bool]string{false: "audio", true: "text"}[t.written]},
		"audio": map[string]any{
			"input":  input,
			"output": map[string]any{"format": liveFormat{"audio/pcm", voiceRate}, "voice": t.l.voice.name, "voices": t.s.voice.names()}}}
}

// passed takes a piece that the voice's filter is done with.
func (t *liveTalk) passed(h letIn) {
	t.waiting = append(t.waiting, h.sound...)
	switch {
	case h.began:
		t.speaking = "item_" + strings.ToLower(rand.Text())
		t.send(map[string]any{"type": "input_audio_buffer.speech_started", "audio_start_ms": h.ms, "item_id": t.speaking})
	case h.ended:
		t.send(map[string]any{"type": "input_audio_buffer.speech_stopped", "audio_end_ms": h.ms, "item_id": t.speaking})
	}
}

// send writes an event. If it can't, the conversation is over.
func (t *liveTalk) send(x map[string]any) {
	x["event_id"] = "event_" + strings.ToLower(rand.Text())
	data, err := json.Marshal(x)
	if err == nil {
		err = t.w.send(wsText, data)
	}
	if err != nil {
		t.leave()
	}
}

func (t *liveTalk) fail(e *apiError) {
	x := errorBody(e).(map[string]any)
	x["type"] = "error"
	t.send(x)
}

// part is an event of the turn's one part.
func (t *liveTalk) part(kind string, more map[string]any) {
	x := map[string]any{"type": "response." + kind, "response_id": t.reply, "item_id": t.item, "output_index": 0, "content_index": 0}
	for k, v := range more {
		x[k] = v
	}
	t.send(x)
}

func (t *liveTalk) begin() {
	t.turns++
	name := strings.ToLower(rand.Text())
	t.reply, t.item = "resp_"+name, "item_"+name
	t.said.Reset()
	t.send(map[string]any{"type": "response.created", "response": map[string]any{"id": t.reply, "object": "realtime.response", "status": "in_progress", "output": []any{}}})
}

func (t *liveTalk) text(s string) {
	t.said.WriteString(s)
	t.part(map[bool]string{false: "output_audio_transcript.delta", true: "output_text.delta"}[t.written], map[string]any{"delta": s})
}

func (t *liveTalk) sound(x []float32) {
	if !t.written {
		t.part("output_audio.delta", map[string]any{"delta": base64.StdEncoding.EncodeToString(shorts(x))})
	}
}

func (t *liveTalk) end() {
	content := map[string]any{"type": "output_audio", "transcript": t.said.String()}
	if t.written {
		content = map[string]any{"type": "output_text", "text": t.said.String()}
		t.part("output_text.done", map[string]any{"text": t.said.String()})
	} else {
		t.part("output_audio.done", nil)
		t.part("output_audio_transcript.done", map[string]any{"transcript": t.said.String()})
	}
	item := map[string]any{"id": t.item, "object": "realtime.item", "type": "message", "status": "completed", "role": "assistant", "content": []any{content}}
	t.send(map[string]any{"type": "response.done", "response": map[string]any{"id": t.reply, "object": "realtime.response", "status": "completed", "output": []any{item}}})
}

func (t *liveTalk) called(c liveCall) {
	t.asked = append(t.asked, c.id)
	t.send(map[string]any{"type": "response.function_call_arguments.done", "call_id": c.id, "name": c.name, "arguments": c.arguments})
}

// thinner makes 16,000 samples a second of 24,000.
type thinner struct {
	kept []float32 // those that are still looked at
	next int       // where the next one is in them, in halves of a sample
}

const thinReach = 24 // samples to each side that one is made of

// thinBy is how much the samples around one count, if it is on one of them and if it is between two.
var thinBy = func() (by [2][2*thinReach + 1]float32) {
	const cut = 0.95 * soundRate / voiceRate // of the band
	for half := range by {
		sum := 0.0
		all := make([]float64, 2*thinReach+1)
		for i := range all {
			at := float64(i-thinReach) - float64(half)/2
			if math.Abs(at) < thinReach {
				all[i] = cut * (0.5 + 0.5*math.Cos(math.Pi*at/thinReach))
				if at != 0 {
					all[i] = math.Sin(math.Pi*cut*at) / (math.Pi * at) * (0.5 + 0.5*math.Cos(math.Pi*at/thinReach))
				}
			}
			sum += all[i]
		}
		for i, v := range all {
			by[half][i] = float32(v / sum)
		}
	}
	return by
}()

func (t *thinner) add(x []float32) (y []float32) {
	if t.kept == nil {
		t.kept, t.next = make([]float32, thinReach), 2*thinReach
	}
	t.kept = append(t.kept, x...)
	for ; t.next/2+thinReach < len(t.kept); t.next += 3 {
		by, from := &thinBy[t.next%2], t.next/2-thinReach
		var sum float32
		for i, v := range t.kept[from:][:2*thinReach+1] {
			sum += v * by[i]
		}
		y = append(y, sum)
	}
	if drop := min(t.next/2-thinReach, len(t.kept)); drop > 0 {
		t.kept, t.next = append([]float32(nil), t.kept[drop:]...), t.next-2*drop
	}
	return y
}
