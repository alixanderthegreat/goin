// An engine and a server for Qwen4-35B-A3B and Muse Glimmer 1.5 30B, on NVIDIA cards or the CPU, and for Whisper, on a card.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
)

const usage = `usage: goin run [-gpus LAYERS,...] DIR N ID...
       goin serve [-gpus LAYERS,...] [-whisper DIR] [flags] [DIR]
       goin bench [flags] URL
       goin talk [flags] URL
       goin pack SRC DST
       goin make -teacher INT4 -text DIR (-like PACK | -rates FILE) [flags] SRC DST.basalt`

func main() {
	args := os.Args[1:]
	var err error
	switch {
	case len(args) >= 6 && args[0] == "run" && args[1] == "-gpus":
		err = run(args[3], args[4], args[5:], args[2])
	case len(args) >= 4 && args[0] == "run":
		err = run(args[1], args[2], args[3:], "")
	case len(args) >= 1 && args[0] == "serve":
		err = serve(args[1:])
	case len(args) >= 1 && args[0] == "bench":
		err = benchmark(args[1:])
	case len(args) >= 1 && args[0] == "talk":
		err = talking(args[1:])
	case len(args) == 3 && args[0] == "pack":
		err = pack(args[1], args[2])
	case len(args) >= 1 && args[0] == "make":
		err = makeMuse(args[1:])
	default:
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "goin:", err)
		os.Exit(1)
	}
}

// run feeds the ids in words and prints count more. split is how many layers go on each GPU, or "" for the CPU.
func run(dir, count string, words []string, split string) error {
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
	_, kind, _, err := textConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		return err
	}
	var m *model
	var u *muse
	var step func(int, bool) ([]float32, error)
	var eos []int
	if kind == museType {
		if u, err = loadMuse(dir); err != nil {
			return err
		}
		step, eos = u.step, u.c.eos
	} else {
		if m, err = load(dir); err != nil {
			return err
		}
		step, eos = m.step, m.c.eos
	}
	if split != "" {
		cards, layers, err := parseSplit(split)
		if err != nil {
			return err
		}
		size := max(1, len(ids)+n)
		if u != nil {
			a, err := newMuseCards(u, cards, layers, size, size, 1, false)
			if err != nil {
				return err
			}
			defer a.close()
			q, err := a.open()
			if err != nil {
				return err
			}
			q.placeAll()
			step = q.step
		} else {
			g, err := newGPUs(m, cards, layers, size, size, false)
			if err != nil {
				return err
			}
			defer g.close()
			q, err := g.open()
			if err != nil {
				return err
			}
			q.placeAll()
			step = q.step
		}
	}
	loaded := time.Now()
	var logits []float32
	for i, id := range ids {
		if logits, err = step(id, i == len(ids)-1); err != nil {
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
		if made == n || slices.Contains(eos, id) {
			break
		}
		if logits, err = step(id, true); err != nil {
			return err
		}
	}
	fmt.Println()
	fmt.Fprintf(os.Stderr, "load %d ms; prompt %d tokens in %d ms; made %d in %d ms\n", loaded.Sub(start).Milliseconds(),
		len(ids), fed.Sub(loaded).Milliseconds(), made, time.Since(fed).Milliseconds())
	return nil
}

// parseSplit reads how many layers go on each card, from the first card on.
func parseSplit(split string) (cards, layers []int, err error) {
	for i, w := range strings.Split(split, ",") {
		n, err := strconv.Atoi(w)
		if err != nil {
			return nil, nil, fmt.Errorf("-gpus: %q is not a number of layers", w)
		}
		cards, layers = append(cards, i), append(layers, n)
	}
	return cards, layers, nil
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
