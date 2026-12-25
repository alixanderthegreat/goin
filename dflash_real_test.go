package main

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// timedSeq adds up what guesses and checks take.
type timedSeq struct {
	*museSeq
	guesses, checks, rows int
	guessing, checking    time.Duration
}

func (q *timedSeq) guess(id, most int) ([]int, error) {
	defer func(at time.Time) { q.guesses, q.guessing = q.guesses+1, q.guessing+time.Since(at) }(time.Now())
	return q.museSeq.guess(id, most)
}

func (q *timedSeq) check(ids []int) (int, error) {
	defer func(at time.Time) {
		q.checks, q.rows, q.checking = q.checks+1, q.rows+len(ids), q.checking+time.Since(at)
	}(time.Now())
	return q.museSeq.check(ids)
}

// TestDraftReal has the real model answer the chats of GOIN_TEST_MUSE_CHATS without its drafter and with it, and expects the same replies.
// GOIN_TEST_DRAFT names the drafter's folder, and GOIN_TEST_DRAFT_WAYS how many tokens to guess, as in 15,7,15x: with an x in f32, and with
// a t at temperature 1.
func TestDraftReal(t *testing.T) {
	dir, small := os.Getenv("GOIN_TEST_MUSE"), os.Getenv("GOIN_TEST_DRAFT")
	if dir == "" || small == "" {
		t.Skip("GOIN_TEST_DRAFT names no drafter")
	}
	var chats []struct {
		chat
		Max int `json:"max"`
	}
	if err := json.Unmarshal([]byte(os.Getenv("GOIN_TEST_MUSE_CHATS")), &chats); err != nil {
		t.Fatal(err)
	}
	on, layers, err := parseSplit(os.Getenv("GOIN_TEST_MUSE_SPLIT"))
	if err != nil {
		t.Fatal(err)
	}
	m, k := mustLoadMuse(t, dir), mustMuseTokenizer(t, dir)
	a := mustMuseCards(t, m, on, layers, 32768, 32768, 256, false)
	if err := a.assist(must(loadDrafter(small, m.c))(t), false); err != nil {
		t.Fatal(err)
	}
	q := &timedSeq{museSeq: must(a.open())(t)}
	all := must(newTalks([]engine{q}, 32768, 32768))(t)
	for _, g := range a.parts {
		if err := g.d.Do(func() error {
			free, err := g.d.FreeBytes()
			fmt.Printf("free on a card: %d MB\n", free>>20)
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}
	for i := range chats {
		ids, _, err := k.musePrompt(&chats[i].chat, "2026-12-24")
		if err != nil {
			t.Fatal(err)
		}
		plain := map[bool][]int{}
		for _, way := range append([]string{"0", "0t"}, strings.Split(os.Getenv("GOIN_TEST_DRAFT_WAYS"), ",")...) {
			drafts := must(strconv.Atoi(strings.TrimRight(way, "tx")))(t)
			hot := strings.Contains(way, "t")
			if drafts == 0 && hot && !strings.Contains(os.Getenv("GOIN_TEST_DRAFT_WAYS"), "t") {
				continue
			}
			a.draft.exact = strings.Contains(way, "x")
			s := sampler{topK: 64, topP: 0.95, random: rand.New(rand.NewPCG(1, 0))}
			if hot {
				s.temperature = 1
			}
			talk := must(all.take(t.Context(), ids))(t)
			talk.drafts = drafts
			talk.ids, talk.marks, talk.moved = nil, nil, false // afresh, so that the drafter has read the prompt as it is asked to now
			if err := q.reset(); err != nil {
				t.Fatal(err)
			}
			at := time.Now()
			logits, _, err := talk.read(t.Context(), ids)
			if err != nil {
				t.Fatal(err)
			}
			*q = timedSeq{museSeq: q.museSeq}
			var made []int
			read := time.Since(at)
			at = time.Now()
			for len(made) < chats[i].Max {
				id := s.pick(logits, nil)
				made = append(made, id)
				if slices.Contains(m.c.eos, id) {
					break
				}
				if logits, err = talk.step(t.Context(), id); err != nil {
					t.Fatal(err)
				}
			}
			took := time.Since(at)
			fmt.Printf("chat %d, %d read in %.2f s, %3s: %d made, %.1f tok/s", i, len(ids), read.Seconds(), way, len(made), float64(len(made))/took.Seconds())
			if q.checks > 0 {
				fmt.Printf("; %d checks of %.1f rows, %.2f tokens each; a guess %.1f ms, a check %.1f ms", q.checks, float64(q.rows)/float64(q.checks),
					float64(len(made))/float64(q.checks), q.guessing.Seconds()*1e3/float64(max(1, q.guesses)), q.checking.Seconds()*1e3/float64(q.checks))
			}
			fmt.Println()
			if drafts == 0 {
				plain[hot] = made
			} else if !slices.Equal(made, plain[hot]) {
				t.Errorf("chat %d, %s: another reply", i, way)
			}
			all.give(talk)
		}
	}
}
