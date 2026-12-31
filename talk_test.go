package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestEarpiece(t *testing.T) {
	var m earpiece
	at := time.Now()
	after := func(d time.Duration) time.Time { return at.Add(d) }
	next := func(d time.Duration) string {
		piece := []byte("??")
		m.next(after(d), piece)
		return strings.ReplaceAll(string(piece), "\x00", ".")
	}
	is := func(got, want string) {
		t.Helper()
		if got != want {
			t.Errorf("%q is heard, not %q", got, want)
		}
	}
	m.begin()
	m.add(at, []byte("abc"))
	is(next(talkHeld-1), "..") // the first piece waits
	is(next(talkHeld), "ab")
	is(next(talkHeld), "c.")
	is(next(talkHeld), "..")
	m.add(after(time.Second), []byte("de")) // the others don't
	is(next(time.Second), "de")
	m.end()
	if !m.sounds(after(time.Second+talkEcho-1)) || m.sounds(after(time.Second+talkEcho)) {
		t.Error("the echo isn't as long as it should be")
	}
	is(next(time.Second), "..")

	m.begin()
	m.add(after(2*time.Second), []byte("f"))
	m.end()
	is(next(2*time.Second), "f.") // a whole reply doesn't wait

	m.begin()
	m.add(after(3*time.Second), []byte("gh"))
	if !m.hush() {
		t.Error("the server isn't told to stop")
	}
	m.add(after(3*time.Second), []byte("ij")) // from before the server knew
	is(next(4*time.Second), "..")
	m.end()
	if m.hush() {
		t.Error("the server is told to stop what is done")
	}
	m.begin()
	m.add(after(5*time.Second), []byte("kl"))
	is(next(6*time.Second), "kl")
}

func TestSplitJPEG(t *testing.T) {
	one, two := "\xff\xd8one\xff\x00\xff\xd9", "\xff\xd8two\xff\xd9"
	data, got := []byte(one+two+"\xff\xd8thr"), []string{}
	for {
		n, p, _ := splitJPEG(data, false)
		if n == 0 {
			break
		}
		data, got = data[n:], append(got, string(p))
	}
	if !slices.Equal(got, []string{one, two}) {
		t.Errorf("%q", got)
	}
}

// slowly gives no more until something was heard.
type slowly struct {
	io.Reader
	until <-chan struct{}
}

func (s *slowly) Read(p []byte) (int, error) {
	n, err := s.Reader.Read(p)
	if err == io.EOF {
		<-s.until
	}
	return n, err
}

// firstSound tells once when a sound comes.
type firstSound struct {
	once sync.Once
	came chan struct{}
}

func (n *firstSound) Write(p []byte) (int, error) {
	if bytes.Contains(p, []byte{1, 2, 3, 4}) {
		n.once.Do(func() { close(n.came) })
	}
	return len(p), nil
}

func TestHeadset(t *testing.T) {
	picture := "\xff\xd8picture\xff\xd9"
	type event struct {
		Type, Audio string
		Session     struct {
			Instructions string
			Audio        struct{ Output struct{ Voice string } }
		}
		Item struct {
			Content []struct {
				Type  string
				Image string `json:"image_url"`
			}
		}
	}
	var got []event
	done, changed := make(chan struct{}), make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(done)
		if r.URL.String() != "/v1/realtime?model=m" || r.Header.Get("X-Client") != "me" {
			t.Errorf("asked for %s as %q", r.URL, r.Header.Get("X-Client"))
		}
		s, err := upgrade(w, r, "realtime")
		if err != nil {
			t.Error(err)
			return
		}
		say := func(x map[string]any) {
			data, _ := json.Marshal(x)
			s.send(wsText, data)
		}
		var sound, shown bool
		for {
			_, data, err := s.receive()
			if err != nil {
				if !errors.Is(err, errClosed) {
					t.Error(err)
				}
				return
			}
			var x event
			if err := json.Unmarshal(data, &x); err != nil {
				t.Error(err)
			}
			got = append(got, x)
			switch x.Type {
			case "session.update":
				voice := map[string]any{"voice": cmp.Or(x.Session.Audio.Output.Voice, "default"), "voices": []string{"default", "ada"}}
				say(map[string]any{"type": "session.updated", "session": map[string]any{"audio": map[string]any{"output": voice}}})
				if x.Session.Audio.Output.Voice == "ada" {
					close(changed)
				}
			case "input_audio_buffer.append":
				sound = true
			case "conversation.item.create":
				shown = true
			case "response.cancel":
				say(map[string]any{"type": "response.done"})
				s.close(1000, "enough")
				return
			}
			if sound && shown {
				sound, shown = false, false
				say(map[string]any{"type": "response.created"})
				say(map[string]any{"type": "response.output_audio.delta", "delta": base64.StdEncoding.EncodeToString([]byte{1, 2, 3, 4})})
				say(map[string]any{"type": "response.output_audio_transcript.delta", "delta": "Hello."})
			}
		}
	}))
	defer server.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	s, err := dialSocket(ctx, server.URL+"/v1/realtime?model=m", http.Header{"X-Client": {"me"}})
	if err != nil {
		t.Fatal(err)
	}
	heard := &firstSound{came: make(chan struct{})}
	mic := bytes.Repeat([]byte{7}, 2*soundRate/10)
	keys, enter := io.Pipe()
	go func() {
		<-heard.came
		enter.Write([]byte("ada\n"))
		<-changed
		enter.Write([]byte("\n"))
	}()
	var screen strings.Builder
	h := &headset{s: s, screen: &screen}
	err = h.run(ctx, "Be kind.", &slowly{bytes.NewReader(mic), t.Context().Done()}, heard, &slowly{strings.NewReader(picture), t.Context().Done()}, keys)
	if !errors.Is(err, errClosed) || !strings.HasSuffix(err.Error(), ": enough") {
		t.Errorf("it ended with %v", err)
	}
	<-done
	if s := screen.String(); !strings.Contains(s, "type its name and Enter: default, ada.\nHello.") || !strings.HasSuffix(s, "it speaks as ada.\n\n") {
		t.Errorf("the screen has %q", screen.String())
	}
	kinds := map[string]event{}
	for _, x := range got {
		kinds[x.Type] = x
	}
	if len(got) != 5 || got[0].Session.Instructions != "Be kind." || kinds["session.update"].Session.Audio.Output.Voice != "ada" ||
		kinds["input_audio_buffer.append"].Audio != base64.StdEncoding.EncodeToString(mic) || len(kinds["conversation.item.create"].Item.Content) != 1 ||
		kinds["conversation.item.create"].Item.Content[0].Image != "data:image/jpeg;base64,"+base64.StdEncoding.EncodeToString([]byte(picture)) {
		t.Errorf("the server got %+v", got)
	}
}

func TestDialSocketRefused(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/busy" {
			http.Error(w, "another one is under way", http.StatusTooManyRequests)
			return
		}
		http.NotFound(w, r)
	}))
	defer server.Close()
	for at, want := range map[string]string{server.URL + "/busy": "another one is under way", server.URL + "/v1/realtime": "doesn't talk live", "ftp://x": "isn't the address"} {
		if _, err := dialSocket(t.Context(), at, nil); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", at, err)
		}
	}
}
