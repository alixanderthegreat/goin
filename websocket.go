package main

import (
	"bufio"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// The kinds of a WebSocket's frames (RFC 6455).
const (
	wsMore   = 0
	wsText   = 1
	wsBinary = 2
	wsClose  = 8
	wsPing   = 9
	wsPong   = 10
)

const (
	wsMost    = 16 << 20 // bytes in a message
	wsPatient = 30 * time.Second
)

var errClosed = errors.New("the other side closed the connection")

// socket is one end of a WebSocket. One goroutine may read while others write.
type socket struct {
	c  net.Conn
	r  *bufio.Reader
	mu sync.Mutex // for writing
	at time.Duration

	client bool // this is the client's end, which masks what it sends
}

// wsAccept is the answer to a client's key.
func wsAccept(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

// upgrade turns a request into a WebSocket. protocol is the one that the client offers and gets, if it does.
func upgrade(w http.ResponseWriter, r *http.Request, protocol string) (*socket, error) {
	has := func(name, want string) bool {
		for _, line := range r.Header.Values(name) {
			for x := range strings.SplitSeq(line, ",") {
				if strings.EqualFold(strings.TrimSpace(x), want) {
					return true
				}
			}
		}
		return false
	}
	key := r.Header.Get("Sec-WebSocket-Key")
	if raw, err := base64.StdEncoding.DecodeString(key); err != nil || len(raw) != 16 || !has("Connection", "upgrade") || !has("Upgrade", "websocket") ||
		r.Header.Get("Sec-WebSocket-Version") != "13" {
		return nil, &apiError{http.StatusUpgradeRequired, "this is for a WebSocket"}
	}
	c, buffered, err := http.NewResponseController(w).Hijack()
	if err != nil {
		return nil, err
	}
	head := "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + wsAccept(key) + "\r\n"
	if has("Sec-WebSocket-Protocol", protocol) {
		head += "Sec-WebSocket-Protocol: " + protocol + "\r\n"
	}
	c.SetDeadline(time.Time{})
	s := &socket{c: c, r: buffered.Reader, at: wsPatient}
	if err := s.write([]byte(head + "\r\n")); err != nil {
		c.Close()
		return nil, err
	}
	return s, nil
}

func (s *socket) write(data []byte) error {
	s.c.SetWriteDeadline(time.Now().Add(s.at))
	_, err := s.c.Write(data)
	return err
}

// send writes a whole message.
func (s *socket) send(kind byte, data []byte) error {
	frame := []byte{0x80 | kind}
	switch n := len(data); {
	case n < 126:
		frame = append(frame, byte(n))
	case n < 1<<16:
		frame = binary.BigEndian.AppendUint16(append(frame, 126), uint16(n))
	default:
		frame = binary.BigEndian.AppendUint64(append(frame, 127), uint64(n))
	}
	start := len(frame)
	if s.client {
		frame[1] |= 0x80
		frame = binary.NativeEndian.AppendUint32(frame, rand.Uint32())
		start = len(frame)
	}
	frame = append(frame, data...)
	if s.client {
		wsMask(frame[start:], frame[start-4:start])
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.write(frame)
}

// close says why, and ends the connection.
func (s *socket) close(code uint16, why string) {
	s.send(wsClose, append(binary.BigEndian.AppendUint16(nil, code), why[:min(len(why), 120)]...))
	s.c.Close()
}

// receive gives the next message. It answers pings, and pings itself when nothing comes for a while.
func (s *socket) receive() (kind byte, data []byte, err error) {
	for {
		first, body, err := s.frame(wsMost - len(data))
		if err != nil {
			return 0, nil, err
		}
		last, op := first&0x80 != 0, first&0x0f
		switch {
		case first&0x70 != 0:
			return 0, nil, errors.New("a frame with an extension nobody asked for")
		case op >= wsClose && (!last || len(body) > 125):
			return 0, nil, errors.New("a control frame in parts")
		case op == wsClose:
			if len(body) > 2 {
				return 0, nil, fmt.Errorf("%w: %s", errClosed, body[2:])
			}
			return 0, nil, errClosed
		case op == wsPing:
			if err := s.send(wsPong, body); err != nil {
				return 0, nil, err
			}
			continue
		case op == wsPong:
			continue
		case op == wsText || op == wsBinary:
			if kind != 0 {
				return 0, nil, errors.New("a message inside another")
			}
			kind = op
		case op != wsMore || kind == 0:
			return 0, nil, fmt.Errorf("a frame of kind %d", op)
		}
		if data = append(data, body...); !last {
			continue
		}
		if kind == wsText && !utf8.Valid(data) {
			return 0, nil, errors.New("text that isn't UTF-8")
		}
		return kind, data, nil
	}
}

// frame reads one frame of at most so many bytes.
func (s *socket) frame(most int) (first byte, body []byte, err error) {
	for waited := false; ; waited = true {
		s.c.SetReadDeadline(time.Now().Add(s.at))
		_, err := s.r.Peek(1)
		if err == nil {
			break
		}
		if e, ok := err.(net.Error); !ok || !e.Timeout() || waited {
			return 0, nil, err
		}
		if err := s.send(wsPing, nil); err != nil {
			return 0, nil, err
		}
	}
	var head [14]byte
	if _, err := io.ReadFull(s.r, head[:2]); err != nil {
		return 0, nil, err
	}
	masked := head[1]&0x80 != 0
	if masked == s.client {
		return 0, nil, errors.New("a frame without a mask, or one from a server with it")
	}
	n := uint64(head[1] & 0x7f)
	if more := map[uint64]int{126: 2, 127: 8}[n]; more > 0 {
		if _, err := io.ReadFull(s.r, head[2:2+more]); err != nil {
			return 0, nil, err
		}
		n = 0
		for _, b := range head[2 : 2+more] {
			n = n<<8 | uint64(b)
		}
	}
	if n > uint64(most) {
		return 0, nil, errors.New("the message is too long")
	}
	var mask [4]byte
	if masked {
		if _, err := io.ReadFull(s.r, mask[:]); err != nil {
			return 0, nil, err
		}
	}
	body = make([]byte, n)
	if _, err := io.ReadFull(s.r, body); err != nil {
		return 0, nil, err
	}
	wsMask(body, mask[:])
	return head[0], body, nil
}

// wsMask puts a mask on data, or takes it off.
func wsMask(data, mask []byte) {
	for i := range data {
		data[i] ^= mask[i%4]
	}
}
