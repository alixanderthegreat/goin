package main

import (
	"errors"
	"flag"
	"io"
	"net"
	"reflect"
	"strings"
	"testing"
)

func TestOptions(t *testing.T) {
	o, err := readOptions(strings.Fields("-gpus 20,20 -model a/b -also c,d/e -embed /models/near -embed-gpu 1 -talks 3 /models/chat"), io.Discard)
	want := options{
		addr: "127.0.0.1:11435",
		chat: chatOptions{dir: "/models/chat", name: "a/b", also: []string{"c", "d/e"}, split: "20,20", talks: 3, size: 131072, pool: 196608, batch: 1024,
			draft: mostChecked, pixels: 1 << 21, voice: soundSteps},
		small: []smallOptions{{}, {dir: "/models/near", name: "near", card: 1}, {}},
	}
	if err != nil || !reflect.DeepEqual(o, want) {
		t.Errorf("%+v, %v\nwant %+v", o, err, want)
	}
	for args, pool := range map[string]int{"-talks 1 -size 100": 100, "-size 100": 150, "-size 100 -pool 200": 200} {
		if o, err := readOptions(append(strings.Fields(args), "-gpus", "1", "m"), io.Discard); err != nil || o.chat.pool != pool {
			t.Errorf("%s: a pool of %d, %v; want %d", args, o.chat.pool, err, pool)
		}
	}
}

func TestWrongOptions(t *testing.T) {
	for args, want := range map[string]string{
		"":                              errUsage.Error(),
		"m":                             errUsage.Error(),
		"-gpus 1":                       errUsage.Error(),
		"-gpus 1 m n":                   errUsage.Error(),
		"-whisper w m":                  errUsage.Error(),
		"-nothing":                      errUsage.Error(),
		"-h":                            flag.ErrHelp.Error(),
		"-size 0 -gpus 1 m":             "-size or -batch is out of range",
		"-batch 1 -gpus 1 m":            "-size or -batch is out of range",
		"-draft -1 -gpus 1 m":           "-draft is out of range",
		"-pixels 5 -gpus 1 m":           "-pixels is out of range",
		"-talks 17 -gpus 1 m":           "-talks or -pool is out of range",
		"-size 100 -pool 201 -gpus 1 m": "-talks or -pool is out of range",
		"-model a! -gpus 1 m":           `model name "a!": only letters, digits and ._/-`,
		"-also a,,b -gpus 1 m":          `model name "": only letters, digits and ._/-`,
		"-rerank r -rerank-model a!":    `model name "a!": only letters, digits and ._/-`,
	} {
		var out strings.Builder
		_, err := readOptions(strings.Fields(args), &out)
		if err == nil || err.Error() != want {
			t.Errorf("%q: %v, want %s", args, err, want)
		}
		if told := strings.Contains(out.String(), "usage: goin serve"); told != (errors.Is(err, errUsage) || errors.Is(err, flag.ErrHelp)) {
			t.Errorf("%q: the usage was printed: %v", args, told)
		}
	}
}

func TestListen(t *testing.T) {
	if l, err := listen("0.0.0.0:0", ""); err == nil {
		l.Close()
		t.Error("it is open to other machines without a key")
	}
	l, err := listen("127.0.0.1:0", "")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if _, err := listen(l.Addr().(*net.TCPAddr).String(), ""); err == nil {
		t.Error("two on one address")
	}
}

func TestCloseInReverse(t *testing.T) {
	s := newServer("", "", nil, nil, io.Discard)
	var got []int
	for i := range 3 {
		s.closers = append(s.closers, func() error { got = append(got, i); return nil })
	}
	if s.close(); !reflect.DeepEqual(got, []int{2, 1, 0}) {
		t.Errorf("closed in the order %v", got)
	}
}
