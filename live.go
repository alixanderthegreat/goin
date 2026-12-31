package main

import (
	"context"
	"encoding/json"
	"encoding/xml"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// A live conversation goes on in units of a second. In each the model hears a second of sound, may see a picture and read what a call gave,
// decides whether to listen or to speak, writes the words for a second of speech, and may write a part of a call beside that.
// The order and the limits are those of the reference's fc_protocol.py and cap_fc_duplex.py.
const (
	liveWords      = 24      // tokens of speech in a unit, with the mark before them
	liveAside      = 45      // and of a call, while it listens
	liveAsideMouth = 25      // or speaks
	liveBold       = 0.3     // how likely speaking must be
	liveMost       = 1 << 15 // the tokens a conversation remembers; when there are more, the older half goes
)

const (
	liveWho = "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. "
	liveSee = "In the user_video_slot, you receive one frame of the user's video for the current unit. "
	liveHow = "In the user_audio_slot, you receive the user's speech for the current unit. When you need to speak, make a speak decision in the " +
		"ai_spoken_slot and generate the text to be spoken during the current unit; otherwise, make a listen decision. In the ai_non_spoken_slot, " +
		"you may generate tool_call content, but you must not generate think content; if no additional action is needed, generate no_action. In the " +
		"input_event_slot, you receive tool results or other independent event information. Unless there are other special requirements, you must " +
		"follow these interaction principles: you should not speak while the user is speaking. You should begin replying to the user in the unit " +
		"where the user finishes expressing their intent. If the user's intent can be answered without any tool call, you should only generate the " +
		"text to be spoken in the ai_spoken_slot. If the user's request requires a tool call to fulfill, then in that same unit you should begin " +
		"generating a short filler sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin generating the tool call " +
		"content in the ai_non_spoken_slot of that unit."
	liveVoiced = " Speak using the voice in the following audio."

	liveTools = "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
	liveCalls = "\n</tools>\n\nTool usage guidelines:\n" +
		"- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n" +
		"- When calling a function, return an XML object within <function ... </function> using:\n" +
		"<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n" +
		"- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: " +
		"<param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"
)

// liveMarks are the control tokens of a live conversation.
type liveMarks struct {
	unit, unitEnd, video, videoEnd, sound, soundEnd, event, eventEnd, spoken, spokenEnd, aside, asideEnd int
	listen, speak, pad, slotEnd, turnEnd                                                                 int
	call, callEnd, nothing, asideDone, spent                                                             int
	result, resultEnd, id, idEnd, given, givenEnd, news, newsEnd                                         int
	first                                                                                                int // of all control tokens: those before it are text
}

func (t *tokenizer) liveMarks() (m liveMarks, err error) {
	for _, x := range []struct {
		to   *int
		name string
	}{
		{&m.unit, "<unit>"}, {&m.unitEnd, "</unit>"}, {&m.video, "<user_video_slot>"}, {&m.videoEnd, "</user_video_slot>"},
		{&m.sound, "<user_audio_slot>"}, {&m.soundEnd, "</user_audio_slot>"}, {&m.event, "<input_event_slot>"}, {&m.eventEnd, "</input_event_slot>"},
		{&m.spoken, "<ai_spoken_slot>"}, {&m.spokenEnd, "</ai_spoken_slot>"}, {&m.aside, "<ai_non_spoken_slot>"}, {&m.asideEnd, "</ai_non_spoken_slot>"},
		{&m.listen, "<|listen|>"}, {&m.speak, "<|speak|>"}, {&m.pad, "<|tts_pad|>"}, {&m.slotEnd, "<|chunk_eos|>"}, {&m.turnEnd, "<|turn_eos|>"},
		{&m.call, callOpen}, {&m.callEnd, callClose}, {&m.nothing, "<|no_action|>"}, {&m.asideDone, "<|non_spoken_eos|>"},
		{&m.spent, "<|non_spoken_budget_reached|>"}, {&m.result, "<tool_response_event>"}, {&m.resultEnd, "</tool_response_event>"},
		{&m.id, "<tool_call_id>"}, {&m.idEnd, "</tool_call_id>"}, {&m.given, "<tool_response>"}, {&m.givenEnd, "</tool_response>"},
		{&m.news, "<standalone_event>"}, {&m.newsEnd, "</standalone_event>"},
	} {
		id, ok := t.special[x.name]
		if !ok {
			return m, fmt.Errorf("the model has no %s", x.name)
		}
		*x.to = id
	}
	m.first = math.MaxInt
	for _, id := range t.special {
		m.first = min(m.first, id)
	}
	return m, nil
}

// liveTool is something the model may call.
type liveTool struct {
	name string
	raw  string           // as the prompt has it
	kind map[string]value // the schema of every argument
}

// readLiveTool takes a tool as OpenAI's live sessions have it, or as its chats do.
func readLiveTool(raw json.RawMessage) (liveTool, error) {
	v, err := parseValue(raw)
	if err != nil || v.kind != '{' {
		return liveTool{}, errors.New("it isn't a JSON object")
	}
	f := v
	if in, ok := v.fields["function"]; ok {
		f = in
	}
	name := f.fields["name"]
	if name.kind != '"' || name.text == "" {
		return liveTool{}, errors.New("it has no name")
	}
	own := value{kind: '{', keys: []string{"name"}, fields: map[string]value{"name": name}}
	for _, k := range []string{"description", "parameters"} {
		x, ok := f.fields[k]
		if !ok || x.kind == 'n' {
			if k == "description" {
				continue
			}
			x = value{kind: '{', keys: []string{"type", "properties"}, fields: map[string]value{"type": {kind: '"', text: "object"}, "properties": {kind: '{'}}}
		}
		own.keys, own.fields[k] = append(own.keys, k), x
	}
	whole := value{kind: '{', keys: []string{"type", "function"}, fields: map[string]value{"type": {kind: '"', text: "function"}, "function": own}}
	return liveTool{name: name.text, raw: whole.String(), kind: own.fields["parameters"].fields["properties"].fields}, nil
}

// liveCall is a call the model made. Its arguments are JSON.
type liveCall struct{ id, name, arguments string }

// readLiveCall reads what the model wrote for a call.
func readLiveCall(text string, tools []liveTool) (c liveCall, err error) {
	var x struct {
		XMLName xml.Name
		Name    string `xml:"name,attr"`
		Params  []struct {
			Name string `xml:"name,attr"`
			Text string `xml:",chardata"`
		} `xml:"param"`
	}
	if err := xml.Unmarshal([]byte(text), &x); err != nil || x.XMLName.Local != "function" {
		return c, errors.New("the call isn't written as <function name=\"...\">...</function>")
	}
	at := slices.IndexFunc(tools, func(t liveTool) bool { return t.name == x.Name })
	if at < 0 {
		return c, fmt.Errorf("there is no function %q", x.Name)
	}
	args := map[string]json.RawMessage{}
	for _, p := range x.Params {
		kind, ok := tools[at].kind[p.Name]
		if !ok {
			return c, fmt.Errorf("%s has no parameter %q", x.Name, p.Name)
		}
		raw := []byte(strings.TrimSpace(p.Text))
		if kind.fields["type"].text == "string" || !json.Valid(raw) {
			if raw, err = json.Marshal(p.Text); err != nil {
				return c, err
			}
		}
		args[p.Name] = raw
	}
	all, err := json.Marshal(args)
	return liveCall{name: x.Name, arguments: string(all)}, err
}

// liveEars is an engine that hears a live sound.
type liveEars interface {
	minder
	listen(h *hearing, second []float32) (*picture, error)
}

// liveNews is what comes into a conversation beside sound: what a call gave, or anything else.
type liveNews struct{ call, text string }

// liveHeard is told what the model does.
type liveHeard interface {
	begin()            // a turn
	text(s string)     // of it
	sound(x []float32) // of it, not always in step with the text
	end()              // of the turn, when all of it was told
	called(c liveCall)
}

// live is a conversation under way.
type live struct {
	t     *tokenizer
	m     liveMarks
	k     *talk
	voice *liveVoice // nil if it only writes
	out   liveHeard

	who    string // the instructions
	tools  []liveTool
	sample *picture // of the voice to speak with

	ids    []int
	system int   // how many of them are the system's
	units  []int // where each unit starts
	seen   pictures
	frame  *liveFrame // the last one shown
	fine   fineView   // the last one shown in slices
	ears   hearing

	turn    bool   // the model has not said all it wants to
	partial string // the first bytes of a character
	last    rune   // that was told of the turn
	calling bool   // it is in a call
	call    []byte // as far as it is written
	owed    bool   // the end of a call that the last unit had no room for
	calls   int
	wrong   []liveNews // what the model is told of its calls

	saying chan error // the sound of the unit before, or nil
	slow   time.Duration
}

// prefix writes what comes before the first unit.
func (l *live) prefix() []int {
	s := imStart + "system\n"
	ids := l.t.markup(nil, s)
	text := liveWho + liveHow
	if l.frame != nil {
		text = liveWho + liveSee + liveHow
	}
	if l.sample != nil {
		ids = l.t.markup(l.t.text(ids, text+liveVoiced), soundOpen)
		ids = l.t.markup(l.place(ids, l.sample), soundClose)
		text = ""
	}
	text += l.who
	if len(l.tools) > 0 {
		all := make([]string, len(l.tools))
		for i, t := range l.tools {
			all[i] = t.raw
		}
		text += liveTools + "[" + strings.Join(all, ", ") + "]" + liveCalls
	}
	return l.t.markup(l.t.text(ids, text), imEnd)
}

// place adds the tokens of a picture or a sound.
func (l *live) place(ids []int, p *picture) []int {
	if l.seen[p.id] == nil { // or the eyes would have to see it again
		l.seen[p.id] = p
	}
	for i := range p.cols {
		ids = append(ids, p.id+i)
	}
	return ids
}

// start reads what comes before the first unit.
func (l *live) start(ctx context.Context) error {
	l.seen, l.ids, l.units = pictures{}, nil, nil
	l.k.show(l.seen)
	return l.anew(ctx, 0)
}

// anew has the model read the conversation from its system's part on, without the first units.
func (l *live) anew(ctx context.Context, drop int) error {
	var rest []int
	if drop < len(l.units) {
		rest = slices.Clone(l.ids[l.units[drop]:])
	}
	old := l.units
	l.ids = l.prefix()
	l.system, l.units = len(l.ids), nil
	for _, at := range old[min(drop, len(old)):] {
		l.units = append(l.units, at-old[drop]+l.system)
	}
	l.ids = append(l.ids, rest...)
	for id, p := range l.seen {
		if p != l.sample && !slices.Contains(l.ids, id) {
			delete(l.seen, id)
		}
	}
	_, _, err := l.k.read(ctx, l.ids, l.system)
	return err
}

// next is a unit: a second of sound, and a picture, or nil for the last one.
func (l *live) next(ctx context.Context, second []float32, frame *liveFrame, news []liveNews, hush bool) error {
	begin := time.Now()
	if frame != nil {
		first := l.frame == nil
		if l.frame = frame; first && len(l.ids) > 0 { // it is told now that it sees
			if err := l.anew(ctx, 0); err != nil {
				return err
			}
		}
	}
	if most := min(liveMost, l.k.in.size); len(l.ids) > most-most/8 {
		if err := l.anew(ctx, len(l.units)/2); err != nil {
			return err
		}
	}
	heard, err := l.k.e.(liveEars).listen(&l.ears, second)
	if err != nil {
		return err
	}
	l.units = append(l.units, len(l.ids))
	l.ids = append(l.ids, l.m.unit)
	if l.frame != nil {
		l.ids = append(l.place(append(l.ids, l.m.video), l.look()), l.m.videoEnd)
	}
	l.ids = append(l.place(append(l.ids, l.m.sound), heard), l.m.soundEnd)
	l.tell(append(l.wrong, news...))
	l.wrong = nil
	l.ids = append(l.ids, l.m.spoken)
	if err := l.speak(ctx, hush); err != nil {
		return err
	}
	l.ids = append(l.ids, l.m.spokenEnd, l.m.aside)
	if err := l.act(ctx); err != nil {
		return err
	}
	l.ids = append(l.ids, l.m.asideEnd, l.m.unitEnd)
	for _, p := range l.seen { // the pixels aren't needed again
		if p.vectors != nil && p.scene != nil {
			for _, v := range p.scene.views {
				v.rgb = nil
			}
		}
	}
	l.slow = max(l.slow, time.Since(begin))
	return nil
}

// tell writes what came in beside the sound.
func (l *live) tell(news []liveNews) {
	if len(news) == 0 {
		return
	}
	m := &l.m
	l.ids = append(l.ids, m.event)
	for _, x := range news {
		if x.call == "" {
			l.ids = append(l.t.text(append(l.ids, m.news), x.text), m.newsEnd)
			continue
		}
		l.ids = append(l.t.text(append(l.ids, m.result, m.id), x.call), m.idEnd, m.given)
		l.ids = append(l.t.text(l.ids, x.text), m.givenEnd, m.resultEnd)
	}
	l.ids = append(l.ids, m.eventEnd)
}

// read has the model read what is new in ids.
func (l *live) read(ctx context.Context) ([]float32, error) {
	logits, _, err := l.k.read(ctx, l.ids)
	return logits, err
}

func (l *live) step(ctx context.Context, id int) ([]float32, error) {
	l.ids = append(l.ids, id)
	return l.k.step(ctx, id)
}

// likeliest is the best token among those of text, if text is set, and some control tokens.
func (l *live) likeliest(logits []float32, text bool, others ...int) int {
	best := -1
	better := func(id int) {
		if best < 0 || logits[id] > logits[best] {
			best = id
		}
	}
	if text {
		for id := range min(l.m.first, len(logits)) {
			better(id)
		}
	}
	for _, id := range others {
		better(id)
	}
	return best
}

// speak has the model listen, or say its next words.
func (l *live) speak(ctx context.Context, hush bool) error {
	logits, err := l.read(ctx)
	if err != nil {
		return err
	}
	m, going := &l.m, l.turn
	if !going && 1/(1+math.Exp(float64(logits[m.listen]-logits[m.speak]))) <= liveBold {
		l.ids = append(l.ids, m.listen)
		return nil
	}
	if !going {
		if err := l.wait(); err != nil {
			return err
		}
		l.turn, hush = true, false
		l.out.begin()
	}
	if logits, err = l.step(ctx, m.speak); err != nil {
		return err
	}
	var words []word
	for said, told := false, false; ; {
		var id int
		switch {
		case hush:
			id = m.turnEnd
		case len(words)+1 >= liveWords:
			id = m.slotEnd
		case said:
			id = l.likeliest(logits, true, m.turnEnd, m.slotEnd)
		case going:
			id = l.likeliest(logits, true, m.turnEnd, m.pad)
		default:
			id = l.likeliest(logits, true, m.turnEnd)
		}
		if id == m.slotEnd {
			l.ids = append(l.ids, id)
			break
		}
		if logits, err = l.step(ctx, id); err != nil {
			return err
		}
		words = append(words, word{id, slices.Clone(l.k.e.(minder).minds())})
		if id == m.turnEnd || id == m.pad {
			l.turn = id == m.pad
			l.ids = append(l.ids, m.slotEnd)
			break
		}
		said = true
		var text string
		if text, l.partial = wholeRunes(l.partial + l.t.piece(id)); text != "" {
			first, _ := utf8.DecodeRuneInString(text)
			if going && !told && spaced(l.last, first) {
				l.out.text(" ")
			}
			told = true
			l.last, _ = utf8.DecodeLastRuneInString(text)
			l.out.text(text)
		}
	}
	return l.utter(words, !l.turn)
}

// spaced tells whether a space is missing where a second's words meet the next ones. The model leaves it out there, and has been seen
// to go from one second to the next only between words.
func spaced(last, next rune) bool {
	if unicode.Is(unicode.Han, last) || unicode.Is(unicode.Han, next) {
		return false
	}
	if unicode.IsDigit(next) {
		return unicode.IsLetter(last)
	}
	return unicode.IsLetter(next) && (unicode.IsLetter(last) || unicode.IsDigit(last) || strings.ContainsRune(",.;:!?)", last))
}

// utter makes words heard, while the model goes on. ends tells whether the turn ends with them.
func (l *live) utter(words []word, ends bool) error {
	if err := l.wait(); err != nil {
		return err
	}
	if ends {
		l.partial = ""
	}
	done := make(chan error, 1)
	l.saying = done
	go func() {
		var err error
		if l.voice != nil {
			var x []float32
			if x, err = l.voice.say(words, ends); err == nil && len(x) > 0 {
				l.out.sound(x)
			}
		}
		if ends && err == nil {
			l.out.end()
		}
		done <- err
	}()
	return nil
}

// wait waits until what was said is heard.
func (l *live) wait() (err error) {
	if l.saying != nil {
		err, l.saying = <-l.saying, nil
	}
	return err
}

// act has the model write a part of a call, or nothing.
func (l *live) act(ctx context.Context) error {
	m := &l.m
	if len(l.tools) == 0 {
		l.ids = append(l.ids, m.nothing)
		return nil
	}
	logits, err := l.read(ctx)
	if err != nil {
		return err
	}
	most := liveAside
	if l.turn {
		most = liveAsideMouth
	}
	closed := l.owed
	l.owed = false
	for range most {
		var id int
		switch {
		case l.calling && len(l.call) == 0:
			id = l.likeliest(logits, true)
		case l.calling:
			id = l.likeliest(logits, true, m.callEnd)
		case closed:
			id = m.asideDone
		default:
			id = l.likeliest(logits, false, m.nothing, m.call)
		}
		if id == m.asideDone || id == m.nothing {
			l.ids = append(l.ids, id)
			return nil
		}
		if logits, err = l.step(ctx, id); err != nil {
			return err
		}
		switch id {
		case m.call:
			l.calling, l.call = true, nil
		case m.callEnd:
			l.calling, closed = false, true
			l.finish()
		default:
			l.call = append(l.call, l.t.piece(id)...)
		}
	}
	l.owed = closed
	l.ids = append(l.ids, m.spent)
	return nil
}

// finish passes on a call that is written.
func (l *live) finish() {
	l.calls++
	c, err := readLiveCall(string(l.call), l.tools)
	c.id = fmt.Sprintf("tc_%06d", l.calls)
	if err != nil { // it can try again
		l.wrong = append(l.wrong, liveNews{c.id, "error: " + err.Error()})
		return
	}
	l.out.called(c)
}

// stop ends the conversation, wherever it is.
func (l *live) stop() {
	l.wait()
	if l.voice != nil {
		l.voice.stop()
	}
}
