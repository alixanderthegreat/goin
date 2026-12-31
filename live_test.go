package main

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestThinner(t *testing.T) {
	const hum = 440
	whole := make([]float32, voiceRate)
	for i := range whole {
		whole[i] = float32(math.Sin(2 * math.Pi * hum * float64(i) / voiceRate))
	}
	var in, parts thinner
	y := in.add(whole)
	var z []float32
	for at := 0; at < len(whole); at += 1001 {
		z = append(z, parts.add(whole[at:min(at+1001, len(whole))])...)
	}
	if n := len(y); n > soundRate || n < soundRate-thinReach || len(z) != n {
		t.Fatalf("%d samples, and %d in parts", n, len(z))
	}
	for i := thinReach; i < len(y); i++ {
		if want := math.Sin(2 * math.Pi * hum * float64(i) / soundRate); math.Abs(float64(y[i])-want) > 2e-3 || y[i] != z[i] {
			t.Fatalf("sample %d is %v, in parts %v, want %v", i, y[i], z[i], want)
		}
	}
	// What is too high for the lower rate must go, and not come back as something else.
	for i := range whole {
		whole[i] = float32(math.Sin(2 * math.Pi * 10000 * float64(i) / voiceRate))
	}
	in = thinner{}
	for i, v := range in.add(whole) {
		if i > 2*thinReach && math.Abs(float64(v)) > 5e-3 {
			t.Fatalf("sample %d of a sound too high is %v", i, v)
		}
	}
}

// TestHearing: a live sound's frames join, whatever is kept of what was before.
func TestHearing(t *testing.T) {
	const seconds = 34
	x := make([]float32, seconds*liveSecond)
	for i := range x {
		at := float64(i) / soundRate
		x[i] = float32(0.3*math.Sin(2*math.Pi*(200+20*at)*at) + 0.01*math.Sin(float64(i*i%7919)))
	}
	whole, frames := rawMels(append(make([]float32, liveBefore), x...), liveBefore+len(x), 80)
	var h hearing
	for s := range seconds {
		got, n := h.frames(x[s*liveSecond:][:liveSecond], 80)
		from := s*liveFrames - liveBeside
		if want := liveFrames + 2*liveBeside; s > 0 && n != want || s == 0 && n != want-liveBeside {
			t.Fatalf("second %d has %d frames", s, n)
		}
		from = max(0, from)
		if len(h.kept) > liveKept || h.gone > 0 && s < 29 {
			t.Fatalf("second %d keeps %d samples", s, len(h.kept))
		}
		for m := range 80 {
			for f := range n {
				if want := (whole[m*frames+from+f] + 4) / 4; want > 0.2 && math.Abs(float64(got[m*n+f]-want)) > 1e-4 {
					t.Fatalf("second %d, band %d, frame %d is %v, want %v", s, m, f, got[m*n+f], want)
				}
			}
		}
	}
	if h.gone == 0 {
		t.Error("it never let go of anything")
	}
}

func TestLiveSeam(t *testing.T) {
	mels := make([]float32, 5*soundBands)
	for i := range mels {
		mels[i] = float32(i/soundBands) + 1
	}
	mels[3*soundBands+7] = -4
	if n := flatten(mels, 2); n != 2 || mels[0] != 1 || mels[soundBands] != 1 || mels[7] != -4 || mels[soundBands+7] != -4 || mels[2*soundBands] != 3 {
		t.Errorf("%d frames are silent: %v", n, mels[:9])
	}
	if n := flatten(nil, 2); n != 0 {
		t.Errorf("%d frames of nothing are silent", n)
	}
	const seam = 2 * liveQuiet * soundHop
	one, two := make([]float32, 2*seam), make([]float32, 2*seam)
	for i := range one {
		one[i], two[i] = 1, 1
	}
	fadeSeam(one, 0)
	fadeSeam(two[:seam+5], 0)
	fadeSeam(two[seam+5:], seam+5)
	for i, v := range one {
		if far := i <= seam-liveFade || i >= seam+liveFade; v != two[i] || far != (v == 1) || i == seam && v != 0 {
			t.Fatalf("sample %d is %v, and %v in two parts", i, v, two[i])
		}
	}
}

func TestLiveCall(t *testing.T) {
	var tools []liveTool
	for _, raw := range []string{
		`{"type":"function","name":"add","description":"Adds a \"date\".","parameters":{"type":"object","properties":{"title":{"type":"string"},"minutes":{"type":"integer"},"who":{"type":"array","items":{"type":"string"}}}}}`,
		`{"type":"function","function":{"name":"now"}}`,
	} {
		x, err := readLiveTool([]byte(raw))
		if err != nil {
			t.Fatal(err)
		}
		tools = append(tools, x)
	}
	if want := `{"type": "function", "function": {"name": "add", "description": "Adds a \"date\".", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "minutes": {"type": "integer"}, "who": {"type": "array", "items": {"type": "string"}}}}}}`; tools[0].raw != want {
		t.Errorf("the prompt has %s", tools[0].raw)
	}
	if want := `{"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}}`; tools[1].raw != want {
		t.Errorf("the prompt has %s", tools[1].raw)
	}
	for _, raw := range []string{`3`, `{"type":"function"}`, `{"name":4}`} {
		if _, err := readLiveTool([]byte(raw)); err == nil {
			t.Errorf("%s is a tool", raw)
		}
	}
	for _, x := range []struct{ text, name, want string }{
		{`<function name="now"></function>`, "now", `{}`},
		{`<function name="add"><param name="title">12</param><param name="minutes"> 30 </param><param name="who">["Ann"]</param></function>`, "add", `{"minutes":30,"title":"12","who":["Ann"]}`},
		{"<function name=\"add\"><param name=\"title\"><![CDATA[a < b &\nc]]></param><param name=\"minutes\">half an hour</param></function>", "add",
			`{"minutes":"half an hour","title":"a \u003c b \u0026\nc"}`},
		{`<function name="add"><param name="color">red</param></function>`, "", ""},
		{`<function name="sub"></function>`, "", ""},
		{`{"name":"now"}`, "", ""},
		{`<function name="now">`, "", ""},
	} {
		c, err := readLiveCall(x.text, tools)
		if (err != nil) != (x.name == "") || err == nil && (c.name != x.name || c.arguments != x.want) {
			t.Errorf("%s: %+v, %v", x.text, c, err)
		}
	}
}

// dial opens a WebSocket to h, and gives its raw end.
func dial(t *testing.T, h http.Handler, header string) (net.Conn, *bufio.Reader, string) {
	t.Helper()
	s := httptest.NewServer(h)
	t.Cleanup(s.Close)
	c, err := net.Dial("tcp", s.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	c.SetDeadline(time.Now().Add(10 * time.Second))
	io.WriteString(c, "GET / HTTP/1.1\r\nHost: here\r\nConnection: keep-alive, Upgrade\r\nUpgrade: websocket\r\n"+
		"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n"+header+"\r\n")
	r := bufio.NewReader(c)
	answer, err := http.ReadResponse(r, nil)
	if err != nil {
		t.Fatal(err)
	}
	return c, r, answer.Status + " " + answer.Header.Get("Sec-WebSocket-Accept") + " " + answer.Header.Get("Sec-WebSocket-Protocol")
}

// masked is a client's frame.
func masked(first byte, data []byte) []byte {
	x := []byte{first}
	switch n := len(data); {
	case n < 126:
		x = append(x, 0x80|byte(n))
	default:
		x = binary.BigEndian.AppendUint64(append(x, 0x80|127), uint64(n))
	}
	mask := []byte{1, 2, 3, 4}
	x = append(x, mask...)
	for i, b := range data {
		x = append(x, b^mask[i%4])
	}
	return x
}

func TestSocket(t *testing.T) {
	long := bytes.Repeat([]byte("sound "), 20000)
	ended := make(chan error, 1)
	c, r, status := dial(t, http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		s, err := upgrade(w, q, "realtime")
		if err != nil {
			ended <- err
			return
		}
		for {
			kind, data, err := s.receive()
			if err != nil {
				s.close(1000, "bye")
				ended <- err
				return
			}
			s.send(kind, data)
		}
	}), "Sec-WebSocket-Protocol: other, realtime\r\n")
	if want := "101 Switching Protocols s3pPLMBiTxaQ9kYGzzhZRbK+xOo= realtime"; status != want { // the key's answer is RFC 6455's own example
		t.Fatalf("answered %q", status)
	}
	next := func() (byte, []byte) {
		t.Helper()
		var head [10]byte
		if _, err := io.ReadFull(r, head[:2]); err != nil {
			t.Fatal(err)
		}
		n := int(head[1])
		if n == 126 {
			io.ReadFull(r, head[2:4])
			n = int(binary.BigEndian.Uint16(head[2:]))
		} else if n == 127 {
			io.ReadFull(r, head[2:])
			n = int(binary.BigEndian.Uint64(head[2:]))
		}
		data := make([]byte, n)
		if _, err := io.ReadFull(r, data); err != nil {
			t.Fatal(err)
		}
		return head[0], data
	}
	expect := func(first byte, data string) {
		t.Helper()
		if k, got := next(); k != first || string(got) != data {
			t.Fatalf("got %#x with %d bytes", k, len(got))
		}
	}
	c.Write(masked(0x80|wsText, []byte("hello")))
	expect(0x80|wsText, "hello")
	c.Write(masked(wsText, long[:70000])) // in two parts, with a ping between them
	c.Write(masked(0x80|wsPing, []byte("there?")))
	c.Write(masked(0x80|wsMore, long[70000:]))
	expect(0x80|wsPong, "there?")
	expect(0x80|wsText, string(long))
	c.Write(masked(0x80|wsClose, []byte{3, 232}))
	expect(0x80|wsClose, "\x03\xe8bye")
	if err := <-ended; err != errClosed {
		t.Error(err)
	}
}

func TestSocketRefuses(t *testing.T) {
	for name, data := range map[string][]byte{
		"no mask":         {0x80 | wsText, 1, 'a'},
		"an extension":    masked(0xc0|wsText, []byte("a")),
		"a loose end":     masked(0x80|wsMore, []byte("a")),
		"a split ping":    masked(wsPing, []byte("a")),
		"a strange kind":  masked(0x80|3, []byte("a")),
		"no text":         masked(0x80|wsText, []byte{0xff}),
		"too much":        append([]byte{0x80 | wsText, 0x80 | 127}, 0, 0, 0, 1, 0, 0, 0, 0, 1, 2, 3, 4),
		"a second inside": append(masked(wsText, []byte("a")), masked(wsText, []byte("b"))...),
	} {
		ended := make(chan error, 1)
		c, _, _ := dial(t, http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
			s, err := upgrade(w, q, "")
			if err == nil {
				_, _, err = s.receive()
				s.c.Close()
			}
			ended <- err
		}), "")
		c.Write(data)
		if err := <-ended; err == nil {
			t.Errorf("%s is taken", name)
		}
	}
	w := httptest.NewRecorder()
	if _, err := upgrade(w, httptest.NewRequest("GET", "/", nil), ""); err == nil || !strings.Contains(err.Error(), "WebSocket") {
		t.Errorf("a plain request: %v", err)
	}
}

func TestLiveUpdate(t *testing.T) {
	for _, x := range []struct {
		say   string
		fails bool
	}{
		{`{"type":"realtime","instructions":"Be brief.","tools":[{"type":"function","name":"now"}],"audio":{"input":{"format":{"type":"audio/pcm","rate":16000}},"output":{"voice":"default"}}}`, false},
		{`{"output_modalities":["text"]}`, false},
		{`{"output_modalities":["text","audio"]}`, true},
		{`{"audio":{"input":{"format":{"type":"audio/pcmu"}}}}`, true},
		{`{"audio":{"output":{"voice":"marin"}}}`, true},
		{`{"instructions":"Not this.","tools":[{}]}`, true},
	} {
		var s liveSession
		if err := json.Unmarshal([]byte(x.say), &s); err != nil {
			t.Fatal(err)
		}
		k := &liveTalk{rate: voiceRate, l: &live{}}
		if err := k.update(&s); (err != nil) != x.fails {
			t.Errorf("%s: %v", x.say, err)
		} else if x.fails && k.l.who != "" {
			t.Errorf("%s changed the instructions", x.say)
		}
	}
}
