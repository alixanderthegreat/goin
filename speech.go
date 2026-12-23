package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"mime/multipart"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
)

// speech answers OpenAI's transcription API for one Whisper model, a recording at a time.
type speech struct {
	name string
	*transcriber
	turn chan struct{}
}

func newSpeech(name string, t *transcriber) *speech {
	return &speech{name: name, transcriber: t, turn: make(chan struct{}, 1)}
}

// recording is a request for a transcription.
type recording struct {
	hint
	format string
	sound  []float32
}

// prepareSpeech reads the form. What this server doesn't do it says, as with a chat.
func (s *server) prepareSpeech(w http.ResponseWriter, r *http.Request) (*recording, error) {
	r.Body = http.MaxBytesReader(w, r.Body, maxBody)
	if err := r.ParseMultipartForm(maxBody); err != nil {
		var large *http.MaxBytesError
		if errors.As(err, &large) || errors.Is(err, multipart.ErrMessageTooLarge) {
			return nil, &apiError{http.StatusRequestEntityTooLarge, "the request is too large"}
		}
		return nil, badRequest("the request isn't a transcription's form: %v", err)
	}
	defer r.MultipartForm.RemoveAll()
	q := &recording{format: "json", hint: hint{random: rand.New(rand.NewPCG(rand.Uint64(), 0))}}
	for name, values := range r.MultipartForm.Value {
		v := strings.TrimSpace(values[0])
		if v == "" {
			continue
		}
		switch strings.TrimSuffix(name, "[]") {
		case "model":
			if v != s.speech.name {
				return nil, &apiError{http.StatusNotFound, fmt.Sprintf("no model %q for speech here, only %q", v, s.speech.name)}
			}
		case "response_format":
			if !slices.Contains([]string{"json", "text", "verbose_json"}, v) {
				return nil, badRequest("response_format %q isn't supported: only json, text and verbose_json are", v)
			}
			q.format = v
		case "language":
			if _, ok := s.speech.r.Languages[languageToken(v)]; !ok {
				return nil, badRequest("language %q isn't one the model knows: it wants a code, such as en", v)
			}
			q.language = v
		case "prompt":
			q.prompt = v
		case "temperature":
			t, err := strconv.ParseFloat(v, 64)
			if err != nil || !(t >= 0 && t <= 1) {
				return nil, badRequest("temperature %q isn't a number from 0 to 1", v)
			}
			q.temperature = t
		case "stream":
			if v != "false" {
				return nil, badRequest("stream isn't supported")
			}
		case "timestamp_granularities":
			for _, v := range values {
				if v != "segment" {
					return nil, badRequest("timestamp_granularities %q isn't supported: only segment is", v)
				}
			}
		default:
			return nil, badRequest("%s isn't supported", name)
		}
	}
	files := r.MultipartForm.File["file"]
	if len(files) != 1 {
		return nil, badRequest("%d files, and one is wanted", len(files))
	}
	f, err := files[0].Open()
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(f)
	if err != nil {
		return nil, err
	}
	if q.sound, err = readWAV(data); err != nil {
		return nil, badRequest("file: %v", err)
	}
	return q, nil
}

func (s *server) transcribe(w http.ResponseWriter, r *http.Request) {
	begin := time.Now()
	var queued time.Duration
	var all []segment
	var language string
	q, err := s.prepareSpeech(w, r)
	if err == nil {
		select {
		case s.speech.turn <- struct{}{}:
			queued = time.Since(begin)
			all, language, err = s.speech.run(r.Context(), q.sound, q.hint)
			<-s.speech.turn
		case <-r.Context().Done():
			err = r.Context().Err()
		}
	}
	status := http.StatusOK
	if err != nil {
		known := s.known(r.Context(), err)
		status = known.status
		writeError(w, known)
	} else {
		s.say(w, q, all, language)
	}
	line := fmt.Sprintf("request: POST /v1/audio/transcriptions model=%s status=%d", s.speech.name, status)
	if q != nil {
		// Counts and times, never what was said.
		line += fmt.Sprintf(" audio=%.1fs segments=%d total=%dms queued=%dms", float64(len(q.sound))/soundRate, len(all),
			time.Since(begin).Milliseconds(), queued.Milliseconds())
	}
	s.log.Print(line)
}

func (s *server) say(w http.ResponseWriter, q *recording, all []segment, language string) {
	text := s.speech.text(all...)
	switch q.format {
	case "text":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		io.WriteString(w, text+"\n")
	case "json":
		writeJSON(w, http.StatusOK, map[string]string{"text": text})
	default:
		list := make([]any, len(all))
		for i, g := range all {
			list[i] = map[string]any{"id": i, "seek": g.at, "start": g.start, "end": g.end, "text": s.speech.text(g), "tokens": g.ids,
				"temperature": g.temperature, "avg_logprob": g.sure, "compression_ratio": g.repeats, "no_speech_prob": g.silent}
		}
		writeJSON(w, http.StatusOK, map[string]any{"task": taskTranscribe, "language": language, "duration": float64(len(q.sound)) / soundRate,
			"text": text, "segments": list})
	}
}

// known gives what the caller is told of an error. One of the engine's own ends the server.
func (s *server) known(ctx context.Context, err error) *apiError {
	var known *apiError
	if gone := ctx.Err(); gone != nil && errors.Is(err, gone) {
		return &apiError{clientGone, "the caller left"}
	} else if errors.As(err, &known) {
		return known
	}
	s.log.Printf("error: %v", err)
	select {
	case s.failed <- err:
	default:
	}
	return &apiError{http.StatusInternalServerError, "the engine failed"}
}
