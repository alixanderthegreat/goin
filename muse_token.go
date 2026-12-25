package main

import (
	"path/filepath"
	"unicode"
	"unicode/utf8"
)

// The control tokens of Muse Glimmer. A reply is a row of messages, each to someone: to=self is reasoning, to=commentary and
// to=user are said aloud, and anything else is the name of a tool.
const (
	museBegin   = "<|begin_of_text|>"
	museEnd     = "<|end_of_text|>"
	museStart   = "<|start|>"
	museMessage = "<|message|>"
	museMore    = "<|eom|>" // ends a message when the same speaker goes on
	museTurn    = "<|eot|>" // and when not

	museImage      = "<|image_start|>"
	museImageEnd   = "<|image_end|>"
	museVideo      = "<|vid_start|>"
	museVideoFrame = "<|vid_frame_separator|>"
	museVideoEnd   = "<|vid_end|>"
)

func loadMuseTokenizer(dir string) (*tokenizer, error) {
	path := filepath.Join(dir, "tokenizer.json")
	t, err := loadByteTokenizer(path, nextMuse)
	if err != nil {
		return nil, err
	}
	if err := t.controls(path, museBegin, museEnd, museStart, museMessage, museMore, museTurn); err != nil {
		return nil, err
	}
	t.ends = []int{t.special[museEnd], t.special[museTurn]}
	return t, nil
}

var (
	bigs   = []*unicode.RangeTable{unicode.Lu, unicode.Lt, unicode.Lm, unicode.Lo, unicode.M}
	smalls = []*unicode.RangeTable{unicode.Ll, unicode.Lm, unicode.Lo, unicode.M}
)

// nextMuse gives the length of the first piece of s, by the pattern in Muse Glimmer's tokenizer.json. The first alternative that
// matches wins, each letting go of what it took if that helps:
//
//	[^\r\n\p{L}\p{N}]?[BIG]*[SMALL]+(?i:'s|'t|'re|'ve|'m|'ll|'d)? | [^\r\n\p{L}\p{N}]?[BIG]+[SMALL]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//	| \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
// where BIG is \p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}, SMALL is \p{Ll}\p{Lm}\p{Lo}\p{M}, and the fourth starts with an optional space.
func nextMuse(s string) int {
	while := func(from int, f func(rune) bool) int {
		for from < len(s) {
			r, n := utf8.DecodeRuneInString(s[from:])
			if !f(r) {
				break
			}
			from += n
		}
		return from
	}
	big := func(r rune) bool { return unicode.IsOneOf(bigs, r) }
	small := func(r rune) bool { return unicode.IsOneOf(smalls, r) }
	mixed := func(from int) int { // [BIG]*[SMALL]+, or 0
		top := while(from, big)
		if end := while(top, small); end > top {
			return end
		}
		for top > from {
			r, n := utf8.DecodeLastRuneInString(s[from:top])
			if small(r) {
				return top
			}
			top -= n
		}
		return 0
	}
	capitals := func(from int) int { // [BIG]+[SMALL]*, or 0
		if top := while(from, big); top > from {
			return while(top, small)
		}
		return 0
	}
	first, size := utf8.DecodeRuneInString(s)
	starts := []int{0}
	if first != '\r' && first != '\n' && !unicode.IsLetter(first) && !unicode.IsNumber(first) {
		starts = []int{size, 0}
	}
	for _, word := range []func(int) int{mixed, capitals} {
		for _, from := range starts {
			if end := word(from); end > 0 {
				return end + shortened(s[end:])
			}
		}
	}
	if unicode.IsNumber(first) {
		end := size
		for range 2 {
			if r, n := utf8.DecodeRuneInString(s[end:]); n > 0 && unicode.IsNumber(r) {
				end += n
			}
		}
		return end
	}
	from := 0
	if first == ' ' {
		from = 1
	}
	mark := func(r rune) bool { return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) }
	if end := while(from, mark); end > from {
		return while(end, func(r rune) bool { return r == '\r' || r == '\n' || r == '/' })
	}
	return spaces(s)
}
