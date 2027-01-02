package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestKnown(t *testing.T) {
	const step = knownStep
	k := newKnown(20)
	system := idsFrom(1e4, 2*step)
	one := append(slices.Clone(system), idsFrom(2e4, 5*step+7)...)
	two := append(slices.Clone(system), idsFrom(3e4, 3*step)...)
	expect := func(what string, ids []int, want int) {
		t.Helper()
		if n := k.of(ids); n != want {
			t.Errorf("%s: %d tokens are known, not %d", what, n, want)
		}
	}
	expect("before anything", one, 0)
	k.add(one)
	expect("the same again", one, 7*step)
	expect("its next turn", append(slices.Clone(one), idsFrom(4e4, 3*step)...), 7*step)
	expect("one that parts from it", append(slices.Clone(one[:4*step+9]), idsFrom(4e4, 3*step)...), 4*step)
	expect("the same system prompt", two, 2*step)
	expect("a part from its middle", one[step:], 0)
	expect("a short one", one[:step-1], 0)
	k.add(two)
	k.add(two)
	if len(k.all) != 10 || len(k.ring) != 10 {
		t.Errorf("%d digests, and %d in the ring, not 10: what two texts share counts once", len(k.all), len(k.ring))
	}
	k.add(idsFrom(5e4, 13*step)) // 3 too many
	expect("one that lost its beginning", one, 7*step)
	k.add(idsFrom(6e4, 4*step))
	expect("one that is forgotten", one, 0)
	expect("a later one", two, 5*step)
	if len(k.all) != 20 || len(k.ring) != 20 {
		t.Errorf("%d digests, and %d in the ring, not 20", len(k.all), len(k.ring))
	}
}

// TestKnownLine has one conversation for two long texts, so that each loses what the other held.
func TestKnownLine(t *testing.T) {
	h, _, _, out := testServer(t, "</think>x<|im_end|>")
	say := func(word string) {
		t.Helper()
		if status, body := post(t, h, fmt.Sprintf(`{"messages":[{"role":"user","content":%q}]}`, strings.Repeat(word, 700))); status != 200 {
			t.Fatalf("%d %s", status, body)
		}
	}
	say("one ")
	say("two ")
	say("one ")
	say("one ")
	h.Close()
	var got [][2]int
	for line := range strings.Lines(out.String()) {
		var x [2]int
		for field := range strings.FieldsSeq(line) {
			fmt.Sscanf(field, "reused=%d", &x[0])
			fmt.Sscanf(field, "known=%d", &x[1])
		}
		got = append(got, x)
	}
	if len(got) != 4 {
		t.Fatalf("%d lines: %s", len(got), out)
	}
	for i, what := range []string{"a new text", "another", "one that was dropped", "one that is there"} {
		reused, known := got[i][0], got[i][1]
		if known < reused || (known-reused >= knownStep) != (i == 2) || (known >= knownStep) != (i >= 2) {
			t.Errorf("%s: reused %d, known %d", what, reused, known)
		}
	}
}
