// A CPU engine for Qwen4-35B-A3B: one sequence, one token at a time, text only.
package main

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"time"
)

const usage = `usage: goinfer-optimized run DIR N ID...
       goinfer-optimized pack SRC DST`

func main() {
	args := os.Args[1:]
	var err error
	switch {
	case len(args) >= 4 && args[0] == "run":
		err = run(args[1], args[2], args[3:])
	case len(args) == 3 && args[0] == "pack":
		err = pack(args[1], args[2])
	default:
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "goinfer-optimized:", err)
		os.Exit(1)
	}
}

func run(dir, count string, words []string) error {
	n, err := strconv.Atoi(count)
	if err != nil || n < 0 {
		return fmt.Errorf("N must be a number of tokens, not %q", count)
	}
	ids := make([]int, len(words))
	for i, w := range words {
		if ids[i], err = strconv.Atoi(w); err != nil {
			return fmt.Errorf("%q is not a token id", w)
		}
	}
	start := time.Now()
	m, err := load(dir)
	if err != nil {
		return err
	}
	loaded := time.Now()
	var logits []float32
	for i, id := range ids {
		if logits, err = m.step(id, i == len(ids)-1); err != nil {
			return err
		}
	}
	fed := time.Now()
	made := 0
	for made < n {
		id := argmax(logits)
		if made > 0 {
			fmt.Print(" ")
		}
		fmt.Print(id)
		made++
		if made == n || slices.Contains(m.c.eos, id) {
			break
		}
		if logits, err = m.step(id, true); err != nil {
			return err
		}
	}
	fmt.Println()
	fmt.Fprintf(os.Stderr, "load %d ms; prompt %d tokens in %d ms; made %d in %d ms\n", loaded.Sub(start).Milliseconds(),
		len(ids), fed.Sub(loaded).Milliseconds(), made, time.Since(fed).Milliseconds())
	return nil
}

func argmax(x []float32) int {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return best
}
