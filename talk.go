package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"
)

// talk.go: goin talk, which holds a live conversation with a running server: a microphone, a loudspeaker and, if asked for, a camera.

const talkUsage = `usage: goin talk [flags] URL

It talks with the chat model of a running server, such as http://127.0.0.1:11435, if that is one that talks live. Just speak: the
model hears all the time, and answers when it thinks it should. Enter cuts it short, and Ctrl-C ends the conversation. Wear
headphones, or the model hears itself; -speakers does without them. The camera is off unless -camera is there.

It needs Linux with PipeWire (pw-record and pw-play), and ffmpeg for the camera. With GOIN_API_KEY set, it sends that key.

`

const (
	talkPiece = 100 * time.Millisecond // of the microphone's sound in a message
	talkTick  = 20 * time.Millisecond  // of sound that goes to the loudspeaker at once
	talkAhead = 60 * time.Millisecond  // that the loudspeaker is given sound early
	talkHeld  = 300 * time.Millisecond // that a reply waits, as its first piece is shorter than the wait for the second
	talkEcho  = 500 * time.Millisecond // that a room still sounds
)

// headset is the client's side of a live conversation.
type headset struct {
	s        *socket
	earpiece earpiece
	deaf     bool // the microphone counts for nothing while the model is heard
	screen   io.Writer
	voice    string // that answers, or "" for the server's
	only     []byte // a sample of whom the model hears, or nil for everybody
}

func talking(args []string) error {
	f := flag.NewFlagSet("talk", flag.ExitOnError)
	camera := f.String("camera", "", "the camera to show the model, a picture a second, such as `/dev/video0`")
	speakers := f.Bool("speakers", false, "for loudspeakers: the model hears nothing while it speaks, so only Enter cuts it short")
	who := f.String("instructions", "You are a helpful assistant. Answer in a sentence or two.", "what the model is `told` first")
	model := f.String("model", "", "the model's `name` (default the server's)")
	mic := f.String("mic", "", "the PipeWire `node` to hear with (default the system's)")
	speaker := f.String("speaker", "", "the PipeWire `node` to sound from (default the system's)")
	only := f.String("only", "", "a WAV `recording` of your voice, three seconds or more at 16,000 samples a second: the model hears nobody else")
	voice := f.String("voice", "", "the `name` of the voice that answers (default the server's); a wrong one lists them")
	header := http.Header{}
	f.Func("header", "a `line` to add to the request, such as \"X-Client: me\"; more than one can be given", func(line string) error {
		return addHeader(header, line)
	})
	f.Usage = func() {
		fmt.Fprint(f.Output(), talkUsage)
		f.PrintDefaults()
	}
	f.Parse(args)
	if f.NArg() != 1 {
		f.Usage()
		os.Exit(2)
	}
	if key := os.Getenv("GOIN_API_KEY"); key != "" {
		header.Set("Authorization", "Bearer "+key)
	}
	sample, err := voiceSample(*only)
	if err != nil {
		return err
	}
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	at := strings.TrimSuffix(strings.TrimSuffix(f.Arg(0), "/"), "/v1") + "/v1/realtime"
	if *model != "" {
		at += "?model=" + url.QueryEscape(*model)
	}
	s, err := dialSocket(ctx, at, header)
	if err != nil {
		return err
	}
	defer s.c.Close()

	var helpers helpers
	defer helpers.stop()
	out, err := helpers.start(true, "pw-play", pipeWire(voiceRate, *speaker)...)
	if err != nil {
		return err
	}
	in, err := helpers.start(false, "pw-record", pipeWire(soundRate, *mic)...)
	if err != nil {
		return err
	}
	var pictures io.Reader
	if *camera != "" {
		if pictures, err = helpers.start(false, "ffmpeg", "-v", "error", "-nostdin", "-f", "v4l2", "-video_size", "640x480", "-i", *camera,
			"-vf", "fps=5", "-c:v", "mjpeg", "-q:v", "4", "-f", "image2pipe", "-"); err != nil {
			return err
		}
	}
	t := &headset{s: s, only: sample, voice: *voice, deaf: *speakers, screen: os.Stdout}
	return t.run(ctx, *who, in, out, pictures, os.Stdin)
}

// addHeader adds a line such as "Name: value".
func addHeader(h http.Header, line string) error {
	name, value, ok := strings.Cut(line, ":")
	if !ok || strings.TrimSpace(name) == "" {
		return errors.New("it isn't like \"Name: value\"")
	}
	h.Add(strings.TrimSpace(name), strings.TrimSpace(value))
	return nil
}

// voiceSample reads the recording of whom the model hears, as it is sent. Without a name there is none.
func voiceSample(name string) ([]byte, error) {
	if name == "" {
		return nil, nil
	}
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	x, err := readWAV(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return shorts(x), nil
}

// pipeWire has the arguments of pw-play and pw-record for plain sound through a node, or through the system's.
func pipeWire(rate int, node string) []string {
	args := []string{"--raw", "--format", "s16", "--channels", "1", "--rate", fmt.Sprint(rate), "--latency", "20ms"}
	if node != "" {
		args = append(args, "--target", node)
	}
	return append(args, "-")
}

// helpers are the programs that a conversation runs beside it.
type helpers []*exec.Cmd

// start runs a program, and gives what it writes, or what it reads from if feed is set.
func (h *helpers) start(feed bool, name string, args ...string) (*os.File, error) {
	r, w, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	c := exec.Command(name, args...)
	c.Stderr = os.Stderr
	c.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // Ctrl-C is for goin, which stops them itself
	ours, theirs := r, w
	if feed {
		ours, theirs = w, r
		c.Stdin = theirs
	} else {
		c.Stdout = theirs
	}
	err = c.Start()
	theirs.Close()
	if err != nil {
		ours.Close()
		return nil, err
	}
	*h = append(*h, c)
	return ours, nil
}

func (h *helpers) stop() {
	for _, c := range *h {
		c.Process.Signal(syscall.SIGTERM)
	}
	for _, c := range *h {
		late := time.AfterFunc(2*time.Second, func() { c.Process.Kill() })
		c.Wait()
		late.Stop()
	}
}

// run holds the conversation until ctx ends, the server hangs up or something fails. pictures and keys may be nil.
func (t *headset) run(ctx context.Context, who string, mic io.Reader, speaker io.Writer, pictures, keys io.Reader) error {
	input := map[string]any{"format": liveFormat{"audio/pcm", soundRate}}
	if t.only != nil {
		input["speaker"] = map[string]any{"sample": base64.StdEncoding.EncodeToString(t.only)}
	}
	audio := map[string]any{"input": input}
	if t.voice != "" {
		audio["output"] = map[string]any{"voice": t.voice}
	}
	if err := t.send(map[string]any{"type": "session.update", "session": map[string]any{"type": "realtime", "instructions": who,
		"audio": audio}}); err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	ended := make(chan error, 5) // one for each of those below, so that none waits for a reader
	go func() { ended <- t.follow() }()
	go func() { ended <- t.hear(mic) }()
	go func() { ended <- t.sound(ctx, speaker) }()
	if pictures != nil {
		go func() { ended <- t.show(ctx, pictures) }()
	}
	if keys != nil {
		go func() {
			for lines := bufio.NewScanner(keys); lines.Scan(); {
				say := map[string]any{"type": "response.cancel"}
				if name := strings.TrimSpace(lines.Text()); name != "" {
					say = map[string]any{"type": "session.update", "session": map[string]any{"type": "realtime",
						"audio": map[string]any{"output": map[string]any{"voice": name}}}}
				} else if !t.earpiece.hush() {
					continue
				}
				if err := t.send(say); err != nil {
					ended <- err
					return
				}
			}
		}()
	}
	select {
	case <-ctx.Done():
		t.s.close(1000, "")
		fmt.Fprintln(t.screen)
		return nil
	case err := <-ended:
		t.s.close(1000, "")
		return err
	}
}

func (t *headset) send(event any) error {
	data, err := json.Marshal(event)
	if err != nil {
		return err
	}
	return t.s.send(wsText, data)
}

// hear passes on the microphone's sound.
func (t *headset) hear(mic io.Reader) error {
	piece := make([]byte, 2*soundRate*int(talkPiece/time.Millisecond)/1000)
	for {
		if _, err := io.ReadFull(mic, piece); err != nil {
			return fmt.Errorf("the microphone stopped: %w", err)
		}
		if t.deaf && t.earpiece.sounds(time.Now()) {
			clear(piece) // and not left out: the model goes on by the sound it gets
		}
		if err := t.send(map[string]any{"type": "input_audio_buffer.append", "audio": base64.StdEncoding.EncodeToString(piece)}); err != nil {
			return err
		}
	}
}

// sound keeps the loudspeaker going, with silence when there is nothing to say.
func (t *headset) sound(ctx context.Context, speaker io.Writer) error {
	tick := time.NewTicker(talkTick)
	defer tick.Stop()
	piece := make([]byte, 2*voiceRate*int(talkTick/time.Millisecond)/1000)
	for given := time.Now(); ; {
		now := time.Now()
		if now.Sub(given) > time.Second { // the machine slept
			given = now
		}
		for ; given.Before(now.Add(talkAhead)); given = given.Add(talkTick) {
			t.earpiece.next(now, piece)
			if _, err := speaker.Write(piece); err != nil {
				return fmt.Errorf("the loudspeaker stopped: %w", err)
			}
		}
		select {
		case <-tick.C:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// show sends the camera's newest picture each second.
func (t *headset) show(ctx context.Context, pictures io.Reader) error {
	newest, stopped := make(chan []byte, 1), make(chan error, 1)
	go func() {
		s := bufio.NewScanner(pictures)
		s.Buffer(nil, wsMost/2)
		s.Split(splitJPEG)
		for s.Scan() {
			select {
			case <-newest:
			default:
			}
			newest <- bytes.Clone(s.Bytes())
		}
		stopped <- fmt.Errorf("the camera stopped: %w", errors.Join(s.Err(), io.EOF))
	}()
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for {
		select {
		case p := <-newest:
			if err := t.send(map[string]any{"type": "conversation.item.create", "item": map[string]any{"type": "message", "role": "user",
				"content": []any{map[string]any{"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(p)}}}}); err != nil {
				return err
			}
		case err := <-stopped:
			return err
		case <-ctx.Done():
			return ctx.Err()
		}
		select {
		case <-tick.C:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// splitJPEG finds the pictures in a row of them. Inside one, the two bytes that end it never stand together.
func splitJPEG(data []byte, end bool) (int, []byte, error) {
	if i := bytes.Index(data, []byte{0xff, 0xd9}); i >= 0 {
		return i + 2, data[:i+2], nil
	}
	return 0, nil, nil
}

// follow does what the server's events say.
func (t *headset) follow() error {
	listens := false
	for {
		_, data, err := t.s.receive()
		if err != nil {
			return err
		}
		var x struct {
			Type, Delta string
			Error       struct{ Message string }
			Session     struct {
				Audio struct {
					Output struct {
						Voice  string
						Voices []string
					}
				}
			}
		}
		if err := json.Unmarshal(data, &x); err != nil {
			return fmt.Errorf("the server sent what isn't an event: %w", err)
		}
		switch x.Type {
		case "session.updated":
			v := x.Session.Audio.Output
			if listens {
				fmt.Fprintf(t.screen, "From its next answer on it speaks as %s.\n", v.Voice)
				continue
			}
			listens = true
			fmt.Fprintln(t.screen, "It listens. Enter cuts it short, Ctrl-C ends the conversation.")
			if len(v.Voices) > 1 {
				fmt.Fprintf(t.screen, "It speaks as %s. For another voice, type its name and Enter: %s.\n", v.Voice, strings.Join(v.Voices, ", "))
			}
		case "response.created":
			t.earpiece.begin()
		case "response.output_audio.delta":
			sound, err := base64.StdEncoding.DecodeString(x.Delta)
			if err != nil {
				return fmt.Errorf("the server sent sound that isn't in base64: %w", err)
			}
			t.earpiece.add(time.Now(), sound)
		case "response.output_audio_transcript.delta":
			fmt.Fprint(t.screen, x.Delta)
		case "response.done":
			t.earpiece.end()
			fmt.Fprintln(t.screen)
		case "error":
			if !listens {
				return errors.New(x.Error.Message)
			}
			fmt.Fprintln(t.screen, x.Error.Message) // a voice it doesn't have, and the talk goes on
		}
	}
}

// earpiece is the sound that waits for the loudspeaker.
type earpiece struct {
	mu      sync.Mutex
	waiting []byte
	since   time.Time // when the first of it came
	last    time.Time // when some went to the loudspeaker
	coming  bool      // more of the reply is to come
	open    bool      // the reply is being heard
	hushed  bool      // the rest of the reply isn't wanted
}

func (m *earpiece) begin() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.coming, m.hushed = true, false
}

func (m *earpiece) add(now time.Time, sound []byte) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.hushed {
		return
	}
	if len(m.waiting) == 0 {
		m.since = now
	}
	m.waiting = append(m.waiting, sound...)
}

func (m *earpiece) end() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.coming = false
}

// hush drops the reply, and tells whether the server is still at it.
func (m *earpiece) hush() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.waiting, m.open, m.hushed = nil, false, true
	return m.coming
}

// sounds tells whether the model can be heard.
func (m *earpiece) sounds(now time.Time) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.open && len(m.waiting) > 0 || now.Sub(m.last) < talkEcho
}

// next fills piece with what is to be heard now.
func (m *earpiece) next(now time.Time, piece []byte) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.open && len(m.waiting) > 0 && (!m.coming || now.Sub(m.since) >= talkHeld) {
		m.open = true
	}
	n := 0
	if m.open {
		if n = copy(piece, m.waiting); n > 0 {
			m.waiting, m.last = m.waiting[n:], now
		}
		m.open = m.coming || len(m.waiting) > 0
	}
	clear(piece[n:])
}

// dialSocket opens a WebSocket to an http or https address.
func dialSocket(ctx context.Context, at string, header http.Header) (*socket, error) {
	r, err := http.NewRequestWithContext(ctx, http.MethodGet, at, nil)
	if err != nil {
		return nil, err
	}
	port := map[string]string{"http": "80", "https": "443"}[r.URL.Scheme]
	if port == "" || r.URL.Host == "" {
		return nil, fmt.Errorf("%q isn't the address of a server, such as http://127.0.0.1:11435", at)
	}
	if p := r.URL.Port(); p != "" {
		port = p
	}
	key := make([]byte, 16)
	rand.Read(key)
	for name, values := range header {
		r.Header[name] = values
	}
	r.Header.Set("Connection", "Upgrade")
	r.Header.Set("Upgrade", "websocket")
	r.Header.Set("Sec-WebSocket-Version", "13")
	r.Header.Set("Sec-WebSocket-Key", base64.StdEncoding.EncodeToString(key))

	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var dialer interface {
		DialContext(context.Context, string, string) (net.Conn, error)
	} = &net.Dialer{}
	if r.URL.Scheme == "https" {
		dialer = &tls.Dialer{}
	}
	c, err := dialer.DialContext(ctx, "tcp", net.JoinHostPort(r.URL.Hostname(), port))
	if err != nil {
		return nil, err
	}
	end, _ := ctx.Deadline()
	c.SetDeadline(end)
	s := &socket{c: c, r: bufio.NewReader(c), at: wsPatient, client: true}
	answer, err := func() (*http.Response, error) {
		if err := r.Write(c); err != nil {
			return nil, err
		}
		return http.ReadResponse(s.r, r)
	}()
	if err != nil {
		c.Close()
		return nil, err
	}
	if answer.StatusCode != http.StatusSwitchingProtocols || answer.Header.Get("Sec-WebSocket-Accept") != wsAccept(r.Header.Get("Sec-WebSocket-Key")) {
		defer c.Close()
		if answer.StatusCode == http.StatusNotFound {
			return nil, errors.New("this server's model doesn't talk live")
		}
		why, _ := io.ReadAll(io.LimitReader(answer.Body, 500))
		return nil, fmt.Errorf("the server answered %s: %s", answer.Status, bytes.TrimSpace(why))
	}
	c.SetDeadline(time.Time{})
	return s, nil
}
