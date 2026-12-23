package main

import (
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

func mustGrammar(t testing.TB, text string) *grammar {
	t.Helper()
	g, err := parseGrammar(text)
	if err != nil {
		t.Fatalf("%q: %v", text, err)
	}
	return g
}

// follow tells whether a grammar allows a text as a start, and as a whole.
func follow(t testing.TB, g *grammar, text string) (starts, whole bool) {
	t.Helper()
	m, c := newMatcher(g)
	c, starts = m.advance(c, text)
	if m.err != nil {
		t.Fatal(m.err)
	}
	return starts, starts && m.ends(c)
}

const jsonGrammar = `
# JSON, with rules on more than one line
root   ::= object
value  ::= object | array | string | number |
           ("true" | "false" | "null") ws
object ::= "{" ws (
             string ":" ws value
             ("," ws string ":" ws value)*
           )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [1-9] [0-9]{0,15})? ws
ws ::= | " " | "\n" [ \t]{0,20}
`

func TestGrammar(t *testing.T) {
	for _, x := range []struct {
		grammar           string
		whole, start, bad []string // the texts it allows, those that lack an end, and those it doesn't allow
	}{
		{`root ::= ("yes" | "partly" | "no") " 0." [0-9] [0-9]?` + "\n", []string{"yes 0.8", "partly 0.85"}, []string{"", "n", "no 0."},
			[]string{"Yes", "no 0.855", "no  0.8", "no 1", "yes 0.8\n"}},
		{`root ::= "yes " prob " in:" name | ("partly" | "no") " " prob (" in:" name)?
prob ::= "0." [0-9] [0-9]?
name ::= "one" | "one-more" | "two"`, []string{"yes 0.8 in:one", "yes 0.8 in:one-more", "no 0.9", "no 0.95 in:two"}, []string{"yes 0.8", "no 0.9 in:", "yes 0.8 in:one-"},
			[]string{"yes 0.8 in:three", "yes in:one"}},
		{`root ::= "**Next:** " who " " what
who ::= "a" | "b"
what ::= [a-zA-Z0-9#(] [^\n]{7,12}`, []string{"**Next:** a 12345678", "**Next:** b #é🙂456789012"}, []string{"**Next:** a 1234567", "**Next:** a 1\xf0\x9f"},
			[]string{"**Next:** c", "**Next:** a 1234567\n", "**Next:** a 12345678901234", "**Next:** a é"}},
		{jsonGrammar, []string{`{}`, `{"a": [1, -2.5e+3, {"b": "c\u00e9\n"}], "d": null}`}, []string{`{"a": [[[[`, `{"a`}, []string{`[`, `{"a" 1`, `{,`, `{"a": [}`, `{"a": tru `}},
		{`root ::= [a-c-] [^\]x] [\]\\\x41\u00e9\U0001F642] .`, []string{"-y]\n", "b-A\x00", "aéé🙂", "aa🙂a"}, []string{"a", "aa\xc3"}, []string{"d", "a]", "aax", "aa\xc4"}},
		{`root ::= "a"{2} "b"{1,} "c"{0,2} "d"{0}`, []string{"aab", "aabbbcc"}, []string{"aa"}, []string{"ab", "aac", "aabccc", "aabd"}},
		{"# only a comment\nroot ::= a-1 # and another\r\na-1 ::= \"x\" a-1 | ", []string{"", "x", "xxxx"}, nil, []string{"y"}},
		{`root ::= (("a"?)* | "")+ "b"`, []string{"b", "aab"}, []string{"aa"}, []string{"ba"}},
		{`root ::= "(" root ")" | "x"`, []string{"x", "((x))"}, []string{"((x)", "(((("}, []string{"(x))", "()"}},
		{`root ::= [a\-c]`, []string{"a", "-", "c"}, nil, []string{"b", "\\"}},
		{`root ::= [^a]`, []string{"é", "\uffff", "\U0010ffff", "\ue000"}, []string{"\xf4\x8f", "\xed\x9f"},
			[]string{"\xed\xa0", "\xf4\x90", "\xf5", "\xc0", "\xe0\x80", "\xf0\x8f", "\x80", "\xc3a", "\xc3\xc3"}},
		{`root ::= [\u0800-\uFFFF]`, []string{"\u0800", "\uffff"}, []string{"\xe0\xa0"}, []string{"\u07ff", "\U00010000", "\xf0", "\xdf"}},
	} {
		g := mustGrammar(t, x.grammar)
		check := func(texts []string, starts, whole bool) {
			for _, s := range texts {
				if a, b := follow(t, g, s); a != starts || b != whole {
					t.Errorf("%s\n%q: starts %v, whole %v", x.grammar, s, a, b)
				}
			}
		}
		check(x.whole, true, true)
		check(x.start, true, false)
		check(x.bad, false, false)
	}
}

func TestGrammarRefuses(t *testing.T) {
	for text, want := range map[string]string{
		"":                                 "root",
		`a ::= "b"`:                        "root",
		`root ::= a`:                       `"a"`,
		`root = "a"`:                       "::=",
		`root ::= "a`:                      "ends",
		`root ::= [a`:                      "ends",
		`root ::= []`:                      "no characters",
		`root ::= [^\x00-\U0010FFFF]`:      "no characters",
		`root ::= [b-a]`:                   "range",
		`root ::= ("a"`:                    ")",
		`root ::= "a")`:                    `")"`,
		`root ::= *`:                       `"*"`,
		`root ::= "a"{`:                    "number",
		`root ::= "a"{2,1}`:                "repeat",
		`root ::= "a"{1`:                   "}",
		`root ::= "\q"`:                    "escape",
		`root ::= "\`:                      "escape",
		`root ::= "\x1"`:                   "hexadecimal",
		`root ::= "\uD800"`:                "hexadecimal",
		`root ::= "\UFFFFFFFF"`:            "hexadecimal",
		"root ::= \"a\"\n\nroot ::= \"b\"": "line 3",
		"root ::= \"\xff\"":                "UTF-8",
		`root ::= root "a" | "b"`:          "start with itself",
		"root ::= a\na ::= b? \"x\"* a\nb ::= \"y\"": "start with itself",
		`root ::= "a"{70000}`:                        "repeats",
		`root ::= ("a"{1000}){1000}`:                 "large",
		`root ::= ((""{60000}){60000}){60000}`:       "large",
		"root ::= " + strings.Repeat("(", 1<<20):     "brackets",
	} {
		if _, err := parseGrammar(text); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%.60q: %v, want %q", text, err, want)
		}
	}
	// This one is fine to read, but every character doubles the ways to have come to it.
	m, c := newMatcher(mustGrammar(t, `root ::= "a" root "x" | "a" root "y" | "z"`))
	if _, ok := m.advance(c, strings.Repeat("a", 100)); ok || m.err == nil {
		t.Errorf("an ambiguous grammar: %v, %v", ok, m.err)
	}
}

// randomGrammar gives an expression in GBNF and as Go's regexp has it. Some of its parts are rules of their own.
func randomGrammar(r *rand.Rand, depth int, rules *[]string) (gbnf, re string) {
	pick := func(all ...string) string { return all[r.IntN(len(all))] }
	if depth == 0 || r.IntN(5) == 0 {
		if r.IntN(3) == 0 {
			set := pick(`[ab]`, `[^a]`, `[é-ü]`, `[^b\x{1F642}]`, `[a-cé]`, `[^\x00-b]`)
			return strings.NewReplacer(`\x{1F642}`, "🙂").Replace(set), set
		}
		s := pick("a", "b", "ab", "é", "🙂", "🙃", "ü", "")
		return `"` + s + `"`, "(?:" + s + ")"
	}
	a, ra := randomGrammar(r, depth-1, rules)
	switch r.IntN(5) {
	case 0:
		b, rb := randomGrammar(r, depth-1, rules)
		return "(" + a + " | " + b + ")", "(?:" + ra + "|" + rb + ")"
	case 1:
		mark := pick("*", "+", "?", "{2}", "{1,}", "{0,2}", "{1,3}")
		return "(" + a + ")" + mark, "(?:" + ra + ")" + mark
	case 2:
		*rules = append(*rules, a)
		return fmt.Sprintf("r%d", len(*rules)-1), ra
	}
	b, rb := randomGrammar(r, depth-1, rules)
	return a + " " + b, ra + rb
}

// TestGrammarRandom compares grammars with regular expressions that say the same: on random texts, and on texts that
// are made by going where the grammar allows, which have to come to an end the expression takes.
func TestGrammarRandom(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 7))
	letters := []string{"a", "b", "c", "é", "ü", "🙂", "🙃"}
	matched, walked := 0, 0
	for range 1500 {
		var rules []string
		text, re := randomGrammar(r, 4, &rules)
		text = "root ::= " + text + "\n"
		for i, x := range rules {
			text += fmt.Sprintf("r%d ::= %s\n", i, x)
		}
		g := mustGrammar(t, text)
		want := regexp.MustCompile(`^(?s:` + re + `)$`)
		for range 40 {
			s := ""
			for range r.IntN(6) {
				s += letters[r.IntN(len(letters))]
			}
			starts, whole := follow(t, g, s)
			if whole != want.MatchString(s) {
				t.Fatalf("%s%q: %v, and by %s %v", text, s, whole, re, !whole)
			}
			if whole {
				matched++
			}
			// A walk on from there, byte by byte.
			if m, c := newMatcher(g); starts {
				c, _ = m.advance(c, s)
				b := []byte(s)
				for n := 0; !m.ends(c) || n < 8 && !m.done(c); n++ {
					if n == 400 {
						b = nil // too long to end by luck
						break
					}
					var ways []byte
					for x := range 256 {
						if _, ok := m.advance(c, string([]byte{byte(x)})); ok {
							ways = append(ways, byte(x))
						}
					}
					if len(ways) == 0 {
						t.Fatalf("%s%q: no way on, and no end", text, b)
					}
					x := ways[r.IntN(len(ways))]
					c, _ = m.advance(c, string([]byte{x}))
					b = append(b, x)
				}
				if b != nil {
					walked++
					if !utf8.Valid(b) || !want.Match(b) {
						t.Fatalf("%s%q was allowed, but not by %s", text, b, re)
					}
				}
			}
		}
	}
	if matched < 1000 || walked < 5000 {
		t.Errorf("only %d texts matched and %d walks ended", matched, walked)
	}
}

// TestConstraint picks tokens by random logits: whatever a model wants, what comes out follows the grammar.
func TestConstraint(t *testing.T) {
	k := mustTokenizer(t, filepath.Join("testdata", "text"))
	r := rand.New(rand.NewPCG(3, 3))
	for _, x := range []struct{ grammar, re string }{
		{`root ::= ("yes" | "partly" | "no") " 0." [0-9] [0-9]?`, `^(yes|partly|no) 0\.[0-9][0-9]?$`},
		{`root ::= "go " [a-zA-Z0-9#(] [^\n]{7,30}`, `^go [a-zA-Z0-9#(][^\n]{7,30}$`},
		{`root ::= ([à-ü] | "🙂"){3,5}`, `^([à-ü]|🙂){3,5}$`},
	} {
		g, want := mustGrammar(t, x.grammar), regexp.MustCompile(x.re)
		for _, s := range []sampler{{temperature: 0}, {temperature: 1, topK: 20, topP: 0.95}, {temperature: 1, topK: 0, topP: 1}} {
			s.random = r
			for range 10 {
				c := k.constrain(g)
				text, ended := "", false
				for n := 0; !ended && !c.m.done(c.at); n++ {
					logits := make([]float32, len(k.pieces)+len(k.names)+10) // more than there are tokens, as models have
					for i := range logits {
						logits[i] = float32(r.NormFloat64())
					}
					logits[k.special[imEnd]] = 9
					logits[k.special[callOpen]] = 10
					logits[len(logits)-1] = 11
					id := s.pick(logits, c.allows)
					if id < 0 || n > 200 {
						t.Fatalf("%s: stuck after %q", x.grammar, text)
					}
					c.add(id)
					if ended = k.ending(id); !ended {
						text += k.piece(id)
					}
				}
				if !want.MatchString(text) {
					t.Fatalf("%s: %q", x.grammar, text)
				}
			}
		}
		// The shortcut by first byte changes nothing.
		c := k.constrain(g)
		var allowed []int
		for id := range k.pieces {
			starts, _ := follow(t, g, k.pieces[id])
			if starts != c.allows(id) {
				t.Errorf("%s: token %q: %v", x.grammar, k.pieces[id], !starts)
			}
			if starts {
				allowed = append(allowed, id)
			}
		}
		if len(allowed) == 0 || slices.Contains(allowed, k.special[imEnd]) || c.allows(k.special[imEnd]) {
			t.Errorf("%s: %d tokens can start it", x.grammar, len(allowed))
		}
	}
}

// BenchmarkConstraint is a step where nearly every token is allowed.
func BenchmarkConstraint(b *testing.B) {
	k, err := loadTokenizer(filepath.Join("testdata", "text"))
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		c := k.constrain(mustGrammar(b, `root ::= [^\n]{7,159}`))
		for id := range k.pieces {
			c.allows(id)
		}
	}
}
