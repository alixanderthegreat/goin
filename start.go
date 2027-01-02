package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"syscall"
	"time"
)

// start.go: goin serve, from its flags to its end. What it answers is in serve.go.

const serveUsage = `usage: goin serve -gpus LAYERS,... [flags] DIR
       goin serve [-whisper DIR] [-embed DIR] [-rerank DIR] [flags]

It answers GET /health, GET /v1/models and POST /v1/chat/completions; with -whisper POST /v1/audio/transcriptions, which
takes 16 kHz WAV files; with -embed POST /v1/embeddings; and with -rerank POST /v1/systemone, for questions of type rerank. With GOIN_API_KEY set, a caller must send that key as a bearer token; without it, only this machine
may be served.

`

// options is what serve is asked for.
type options struct {
	addr  string
	chat  chatOptions
	small []smallOptions // one for each of smallKinds
}

// chatOptions is the chat model's part. There is none without a dir.
type chatOptions struct {
	dir, drafter, trellis, name, effort, split string
	also                                       []string // other names it answers to
	talks, size, pool, batch, draft, pixels    int
	voice                                      int
	park                                       int // gigabytes
}

// smallOptions is a small model's part. There is none without a dir.
type smallOptions struct {
	dir, name string
	card      int
}

// smallKinds are the kinds of model that can be beside the chat's: the flag for its folder, which starts the names of its
// other flags, what that says, and how to load one.
var smallKinds = []struct {
	flag, usage string
	load        func(s *server, o smallOptions) error
}{
	{"whisper", "the `folder` of a Whisper checkpoint, to transcribe speech with", (*server).loadSpeech},
	{"embed", "the `folder` of an EmbeddingGemma 2 checkpoint, to turn texts into vectors with", (*server).loadEmbed},
	{"rerank", "the `folder` of a Qwen3-Reranker checkpoint, to tell with how well passages meet a query", (*server).loadRerank},
}

func (s *server) loadSpeech(o smallOptions) error {
	t, w, err := loadTranscriber(o.dir, o.card)
	if err != nil {
		return err
	}
	s.speech, s.closers = newSpeech(o.name, t), append(s.closers, w.close)
	return nil
}

func (s *server) loadEmbed(o smallOptions) error {
	x, e, err := loadEmbedder(o.dir, o.name, o.card)
	if err != nil {
		return err
	}
	s.embed, s.closers = x, append(s.closers, e.close)
	return nil
}

func (s *server) loadRerank(o smallOptions) error {
	x, e, err := loadReranker(o.dir, o.name, o.card)
	if err != nil {
		return err
	}
	s.reranker, s.closers = x, append(s.closers, e.close)
	return nil
}

// errUsage is for flags that ask for nothing goin can do. The usage has been printed.
var errUsage = errors.New("wrong usage")

// serve runs the server until it is told to stop, or fails.
func serve(args []string) error {
	o, err := readOptions(args, os.Stderr)
	switch {
	case errors.Is(err, flag.ErrHelp):
		return nil
	case errors.Is(err, errUsage):
		os.Exit(2)
	case err != nil:
		return err
	}
	key := os.Getenv("GOIN_API_KEY")
	os.Unsetenv("GOIN_API_KEY")
	l, err := listen(o.addr, key)
	if err != nil {
		return err
	}
	defer l.Close()

	began := time.Now()
	s := newServer(o.chat.name, key, nil, nil, os.Stderr)
	defer s.close()
	if err := s.load(o); err != nil {
		return err
	}
	var names []string
	if s.talks != nil {
		names = append(names, s.name)
	}
	for _, x := range s.small() {
		names = append(names, x.name)
	}
	s.log.Printf("goin serving on %v: %s, loaded in %.1f s, build %s", l.Addr(), strings.Join(names, ", "), time.Since(began).Seconds(), build())
	return s.answer(l)
}

// readOptions reads the flags and checks them. It prints to out what is wrong with the flags themselves.
func readOptions(args []string, out io.Writer) (o options, err error) {
	f := flag.NewFlagSet("serve", flag.ContinueOnError)
	f.SetOutput(out)
	c := &o.chat
	f.StringVar(&o.addr, "addr", "127.0.0.1:11435", "`address` to listen on")
	f.StringVar(&c.split, "gpus", "", "how many `layers` go on each card, such as 20,20")
	f.IntVar(&c.talks, "talks", 2, "how many conversations to hold, and requests to answer at once")
	f.IntVar(&c.pool, "pool", 0, "`tokens` of room for all conversations together (default half as much again as -size, or the same for one)")
	f.IntVar(&c.size, "size", 131072, "`tokens` a conversation may have")
	f.IntVar(&c.batch, "batch", 1024, "`tokens` of a prompt to read at once")
	f.IntVar(&c.draft, "draft", mostChecked, "how many `tokens` of a reply to guess at most, and check at once, by copying and with the model's own guesser or the one of -drafter: the reply is the same without, but slower. 0 is for none")
	f.StringVar(&c.drafter, "drafter", "", "the `folder` of a DFlash-2 drafter for the model, which guesses for Muse Glimmer")
	f.StringVar(&c.trellis, "trellis", "", "a .basalt `file` with STQ-Trellis weights for the layers of Muse Glimmer, instead of the folder's own")
	f.IntVar(&c.pixels, "pixels", 1<<21, "the most `pixels` in a picture or a video's frame: a larger one is shrunk. A token is 1024 of them, or 784 for Muse Glimmer. 0 is for no pictures, and leaves 1.2 GB of the first card free, or 2.2 GB")
	f.IntVar(&c.voice, "voice", soundSteps, "in how many `steps` to make the sound of a spoken answer, for MiniCPM-o with its sound model in the folder's own folder voice: fewer are faster and rougher. 0 is for no voice, and leaves 1.5 GB of the last card free")
	f.IntVar(&c.park, "park", 0, "`gigabytes` of the host's memory for conversations of Muse Glimmer that lose their place on the cards: one comes back when a request goes on from it, and isn't read again. A token takes 14 KB")
	f.StringVar(&c.name, "model", "", "the model's `name` (default the folder's)")
	also := f.String("also", "", "other `names` to answer to, such as a,b: those of a model that this one replaces. Replies have the name of -model")
	f.StringVar(&c.effort, "effort", "", "how hard to think for a request that has no reasoning_effort: low, medium, high or xhigh (default the model's own, which is the most)")
	o.small = make([]smallOptions, len(smallKinds))
	for i, kind := range smallKinds {
		x := &o.small[i]
		f.StringVar(&x.dir, kind.flag, "", kind.usage)
		f.StringVar(&x.name, kind.flag+"-model", "", "its `name` (default the folder's)")
		f.IntVar(&x.card, kind.flag+"-gpu", 0, "the `card` it goes on")
	}
	f.Usage = func() {
		fmt.Fprint(f.Output(), serveUsage)
		f.PrintDefaults()
	}
	if err := f.Parse(args); errors.Is(err, flag.ErrHelp) {
		return o, err
	} else if err != nil {
		return o, errUsage
	}
	some := false
	for _, x := range o.small {
		some = some || x.dir != ""
	}
	chats := f.NArg() == 1 && c.split != ""
	if !chats && (f.NArg() > 0 || c.split != "" || !some) {
		f.Usage()
		return o, errUsage
	}
	c.dir = f.Arg(0)
	if err := c.check(); err != nil {
		return o, err
	}
	if chats {
		if c.name, err = nameOr(c.name, c.dir); err != nil {
			return o, err
		}
		if *also != "" {
			c.also = strings.Split(*also, ",")
		}
		for _, x := range c.also {
			if !plainName.MatchString(x) {
				return o, wrongName(x)
			}
		}
	}
	for i := range o.small {
		if x := &o.small[i]; x.dir != "" {
			if x.name, err = nameOr(x.name, x.dir); err != nil {
				return o, err
			}
		}
	}
	return o, nil
}

// check refuses numbers that are out of range, and sets the pool if it wasn't.
func (c *chatOptions) check() error {
	if c.size < 1 || c.size > math.MaxInt32 || c.batch < 2 {
		return errors.New("-size or -batch is out of range")
	}
	if c.pool == 0 {
		if c.pool = c.size; c.talks > 1 {
			c.pool += c.size / 2
		}
	}
	if c.draft < 0 || c.draft > mostChecked {
		return errors.New("-draft is out of range")
	}
	if c.pixels != 0 && (c.pixels < 1<<18 || c.pixels > mostPixels) {
		return errors.New("-pixels is out of range")
	}
	if c.voice < 0 || c.voice > 32 {
		return errors.New("-voice is out of range")
	}
	if c.park < 0 || c.park > 1024 {
		return errors.New("-park is out of range")
	}
	if c.talks < 1 || c.talks > 16 || c.pool < c.size || c.pool > c.talks*c.size {
		return errors.New("-talks or -pool is out of range")
	}
	return nil
}

var plainName = regexp.MustCompile(`^[A-Za-z0-9._/-]+$`)

// nameOr gives a model's name: the folder's if there is none.
func nameOr(name, dir string) (string, error) {
	if name == "" {
		full, err := filepath.Abs(dir)
		if err != nil {
			return "", err
		}
		name = filepath.Base(full)
	}
	if !plainName.MatchString(name) {
		return "", wrongName(name)
	}
	return name, nil
}

func wrongName(name string) error {
	return fmt.Errorf("model name %q: only letters, digits and ._/-", name)
}

// listen opens the address. Other machines may reach it only if there is a key.
func listen(addr, key string) (net.Listener, error) {
	l, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	if a := l.Addr().(*net.TCPAddr); key == "" && !a.IP.IsLoopback() {
		l.Close()
		return nil, fmt.Errorf("%v is open to other machines: set GOIN_API_KEY", a)
	}
	return l, nil
}

// load puts the models on the cards. They are there until close, even after an error.
func (s *server) load(o options) error {
	if o.chat.dir != "" {
		if err := s.loadChat(o.chat); err != nil {
			return err
		}
	}
	for i, x := range o.small {
		if x.dir == "" {
			continue
		}
		if err := smallKinds[i].load(s, x); err != nil {
			return err
		}
		s.origins[x.name] = origin{x.dir, []int{x.card}}
	}
	return nil
}

func (s *server) loadChat(o chatOptions) error {
	cards, layers, err := parseSplit(o.split)
	if err != nil {
		return err
	}
	_, kind, _, err := textConfig(filepath.Join(o.dir, "config.json"))
	if err != nil {
		return err
	}
	if o.drafter != "" && kind != museType {
		return errors.New("-drafter is only for Muse Glimmer")
	}
	if o.trellis != "" && kind != museType {
		return errors.New("-trellis is only for Muse Glimmer")
	}
	if o.park > 0 && kind != museType {
		return errors.New("-park is only for Muse Glimmer")
	}
	var engines []engine
	drafts := 0
	if kind == museType {
		engines, drafts, err = s.loadMuse(o, cards, layers)
	} else {
		engines, drafts, err = s.loadQwen(o, kind, cards, layers)
	}
	if err != nil {
		return err
	}
	if s.talks, err = newTalks(engines, o.size, o.pool); err != nil {
		return err
	}
	for _, k := range s.talks.all {
		k.drafts = drafts
	}
	if o.park > 0 {
		room, free, err := engines[0].(*museSeq).parts[0].pinned(o.park << 30)
		if err != nil {
			return fmt.Errorf("-park: %w", err)
		}
		s.closers = append(s.closers, free) // so that it goes before the cards do
		s.talks.shelf = newShelf(engines[0].(parker), room)
	}
	s.also = o.also
	s.effort = o.effort
	if _, _, err := s.format.prompt(&chat{Effort: o.effort, Messages: []message{{Role: "user", Content: json.RawMessage(`"hi"`)}}}); err != nil {
		return fmt.Errorf("-effort: %w", err)
	}
	s.origins[s.name] = origin{o.dir, cards}
	return nil
}

// loadMuse gives a sequence for every conversation, and how many tokens they can guess at once.
func (s *server) loadMuse(o chatOptions, cards, layers []int) ([]engine, int, error) {
	t, err := loadMuseTokenizer(o.dir)
	if err != nil {
		return nil, 0, err
	}
	s.t, s.format = t, museFormat(t)
	m, err := loadMuse(o.dir)
	if err != nil {
		return nil, 0, err
	}
	if o.trellis != "" {
		if err := m.takeTrellis(o.trellis); err != nil {
			return nil, 0, err
		}
	}
	a, err := newMuseCards(m, cards, layers, o.size, o.pool, min(o.batch, o.size, museRows), false)
	if err != nil {
		return nil, 0, err
	}
	s.closers = append(s.closers, a.close)
	if o.pixels > 0 {
		v, err := loadMuseVision(o.dir, m.c)
		if err == nil && v != nil {
			e := museEyes(o.pixels)
			s.eyes, err = e, a.see(v, e.patches())
		}
		if err != nil {
			return nil, 0, fmt.Errorf("%w (-pixels 0 does without pictures)", err)
		}
	}
	a.checked(o.draft + 1)
	if o.drafter != "" && o.draft > 0 {
		d, err := loadDrafter(o.drafter, m.c)
		if err == nil {
			err = a.assist(d, false)
		}
		if err != nil {
			return nil, 0, err
		}
	}
	engines := make([]engine, o.talks)
	for i := range engines {
		if engines[i], err = a.open(); err != nil {
			return nil, 0, err
		}
	}
	return engines, min(o.draft, a.checks-1), nil
}

// loadQwen does so for Qwen4 and MiniCPM-o, and gives how many tokens it can guess at once.
func (s *server) loadQwen(o chatOptions, kind string, cards, layers []int) (_ []engine, _ int, err error) {
	if kind == omniType {
		if s.t, err = loadOmniTokenizer(filepath.Join(o.dir, "tokenizer.json")); err == nil {
			s.format = omniFormat(s.t)
		}
	} else if s.t, err = loadTokenizer(o.dir); err == nil {
		s.format = qwenFormat(s.t)
	}
	if err != nil {
		return nil, 0, err
	}
	m, err := load(o.dir)
	if err != nil {
		return nil, 0, err
	}
	if o.draft == 0 {
		m.mtp = nil
	}
	g, err := newGPUs(m, cards, layers, o.size, o.pool, false)
	if err != nil {
		return nil, 0, err
	}
	s.closers = append(s.closers, g.close)
	if err := g.batches(min(o.batch, o.size), true); err != nil {
		return nil, 0, err
	}
	if m.vision != nil && o.pixels > 0 {
		if err := g.see(o.pixels); err != nil {
			return nil, 0, fmt.Errorf("%w (-pixels 0 does without pictures)", err)
		}
		s.eyes = qwenEyes(o.pixels)
	}
	if kind == omniType {
		e := omniSenses{marks: s.t.sceneMarks()}
		if e.sees, e.hears, err = g.sense(o.dir, o.pixels > 0); err != nil {
			return nil, 0, err
		}
		if e.sees || e.hears {
			s.eyes = e
		}
		if o.voice > 0 {
			if s.voice, err = loadVoice(o.dir, g.parts[len(g.parts)-1], o.voice); err != nil {
				return nil, 0, fmt.Errorf("%w (-voice 0 does without one)", err)
			}
			if s.voice != nil && g.ears != nil {
				if err := g.ears.stay(); err != nil {
					return nil, 0, fmt.Errorf("a live conversation: %w (-voice 0 does without one)", err)
				}
				s.voice.live = true
				if s.voice.lock, err = loadVoiceLock(filepath.Join(o.dir, "lock")); err != nil {
					return nil, 0, err
				}
			}
		}
	}
	g.drafts(o.draft + 1)
	engines := make([]engine, o.talks)
	for i := range engines {
		if engines[i], err = g.open(); err != nil {
			return nil, 0, err
		}
	}
	return engines, min(o.draft, g.checks-1), nil
}

// close gives the cards back, the last model first.
func (s *server) close() {
	for _, shut := range slices.Backward(s.closers) {
		shut()
	}
}

// answer takes requests until a signal, or an engine's failure. Then no request is under way.
func (s *server) answer(l net.Listener) (err error) {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	h := &http.Server{Handler: s.handler(), ReadHeaderTimeout: 10 * time.Second}
	ended := make(chan error, 1)
	go func() { ended <- h.Serve(l) }()
	select {
	case err = <-ended:
	case err = <-s.failed: // whoever started this can start it again, with the cards afresh
		err = fmt.Errorf("the engine failed: %w", err)
	case <-ctx.Done():
	}
	stop, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	if h.Shutdown(stop) != nil {
		h.Close() // ends the requests that are left
		if s.talks != nil {
			for range s.talks.all {
				s.talks.turns <- struct{}{}
			}
		}
		for _, x := range s.small() {
			x.turn <- struct{}{}
		}
	}
	return err
}
