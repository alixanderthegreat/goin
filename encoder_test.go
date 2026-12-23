package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"golang.org/x/text/unicode/norm"
)

type encoderText struct {
	Text string
	IDs  []int
}

type encoderModel struct {
	Config json.RawMessage
	Names  []string
	Shapes [][]int
	Texts  [][]int
	Hidden [][3][]float32 // every 7th value after the first token, the middle one and the last
}

type encoderGolden struct {
	Gemma, Qwen3       []encoderText
	Embedder, Reranker encoderModel
}

// readEncoder gives what tools/encoder_fixtures.py made.
func readEncoder(t *testing.T) (g encoderGolden) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "encoder", "golden.json"))
	if err == nil {
		err = json.Unmarshal(data, &g)
	}
	if err != nil || len(g.Gemma) != 280 || len(g.Qwen3) != 250 || len(g.Embedder.Hidden) != 7 || len(g.Reranker.Hidden) != 7 {
		t.Fatalf("a bad golden.json: %v", err)
	}
	return g
}

func mustGemma(t *testing.T) *gemmaTokenizer {
	t.Helper()
	k, err := loadGemmaTokenizer(filepath.Join("testdata", "encoder", "gemma.json"))
	if err != nil {
		t.Fatal(err)
	}
	return k
}

func mustQwen3(t *testing.T) *tokenizer {
	t.Helper()
	k, err := loadQwen3Tokenizer(filepath.Join("testdata", "encoder", "qwen3.json"))
	if err != nil {
		t.Fatal(err)
	}
	return k
}

func TestEncoderText(t *testing.T) {
	g := readEncoder(t)
	k := mustGemma(t)
	for _, x := range g.Gemma {
		if got := k.text(nil, x.Text); !slices.Equal(got, x.IDs) {
			t.Errorf("Gemma: %q: got %v, want %v", x.Text, got, x.IDs)
		}
	}
	for _, x := range [][]string{{"<eos>", "<bos>", "<eos>"}, {"<mask>", "<|tool>", "<bos>", "<bos>"}, {"<|tool_call>", "<|tool>"}} {
		s, want := "", []int(nil)
		for _, name := range x {
			s, want = s+"the a"+name, append(k.text(want, "the a"), k.ids[name])
		}
		if got := k.text(nil, s); !slices.Equal(got, want) {
			t.Errorf("Gemma: %q: got %v, want %v", s, got, want)
		}
	}
	q := mustQwen3(t)
	for _, x := range g.Qwen3 {
		if got := q.text(nil, norm.NFC.String(x.Text)); !slices.Equal(got, x.IDs) {
			t.Errorf("Qwen3: %q: got %v, want %v", x.Text, got, x.IDs)
		}
	}
	if n, m := q.cut("\u0939\u093f"), next("\u0939\u093f"); n != 3 || m != 6 {
		t.Errorf("a vowel sign: %d and %d bytes, want 3 for Qwen3, to which it is no part of a word, and 6 for Qwen4", n, m)
	}
	r := &reranker{t: q}
	if !slices.Equal(r.prompt("", "a", "e\u0301"), r.prompt(rerankTask, "a", "é")) {
		t.Error("a passage isn't put in its normal form, or no task isn't the usual one")
	}
}

// makeEncoder writes a small checkpoint whose weights come from the fixtures' formula.
func makeEncoder(t *testing.T, m *encoderModel, dtype string) string {
	t.Helper()
	dir := t.TempDir()
	header, data := map[string]any{}, []byte(nil)
	for i, name := range m.Names {
		scale, add, n := 0.3, 0.0, 1
		if strings.Contains(name, "norm") || strings.HasSuffix(name, "layer_scalar") {
			scale, add = 0.5, 1
		}
		if strings.HasPrefix(name, "language_model.") && (strings.Contains(name, ".q_norm") || strings.Contains(name, ".k_norm")) {
			scale, add = 0.03, 0.06 // the reference's scores aren't scaled down, and sharp ones hang on the last bit
		}
		for _, x := range m.Shapes[i] {
			n *= x
		}
		from := len(data)
		for j := range n {
			h := toF16(float32((float64((j*j%65521*31+j*7919+1000*i)%65521)/65521-0.5)*scale + add))
			if dtype == "F16" {
				data = binary.LittleEndian.AppendUint16(data, h)
			} else {
				data = binary.LittleEndian.AppendUint32(data, math.Float32bits(fromF16(h)))
			}
		}
		header[name] = map[string]any{"dtype": dtype, "shape": m.Shapes[i], "data_offsets": []int{from, len(data)}}
	}
	names, _ := json.Marshal(header)
	for len(names)%8 != 0 {
		names = append(names, ' ')
	}
	file := append(binary.LittleEndian.AppendUint64(nil, uint64(len(names))), names...)
	write(t, filepath.Join(dir, "model.safetensors"), append(file, data...))
	write(t, filepath.Join(dir, "config.json"), m.Config)
	return dir
}

func TestEncoderGPU(t *testing.T) {
	index := card(t)
	g := readEncoder(t)
	for _, x := range []struct {
		name string
		m    *encoderModel
		read func([]byte) (*encoderShape, error)
	}{{"embedder", &g.Embedder, readGemma}, {"reranker", &g.Reranker, readQwen3}} {
		for _, dtype := range []string{"F16", "F32"} {
			e, err := loadEncoder(makeEncoder(t, x.m, dtype), index, x.read)
			if err != nil {
				t.Fatal(err)
			}
			defer e.close()
			check := func(how string, texts [][]int, which []int) {
				t.Helper()
				worst, seen := 0.0, 0
				err := e.run(t.Context(), texts, func(i int, rows []float32) error {
					seen++
					for j, at := range [3]int{0, len(texts[i]) / 2, len(texts[i]) - 1} {
						got := rows[at*e.hidden:][:e.hidden]
						if e.out > 0 {
							y := make([]float32, e.out)
							for k := range y {
								y[k] = dot(e.project[k*e.hidden:][:e.hidden], got)
							}
							got = y
						}
						for k, want := range x.m.Hidden[which[i]][j] {
							worst = max(worst, math.Abs(float64(got[7*k]-want)))
						}
					}
					return nil
				})
				if err != nil || seen != len(texts) {
					t.Fatalf("%s: %d of %d texts, %v", how, seen, len(texts), err)
				}
				t.Logf("%s, %s, %s: largest difference %.3g", x.name, dtype, how, worst)
				if !(worst < 0.005) {
					t.Errorf("%s, %s, %s: the vectors differ by up to %v", x.name, dtype, how, worst)
				}
			}
			var all [][]int
			var which []int
			for i := range x.m.Texts {
				check("alone", x.m.Texts[i:i+1], []int{i})
			}
			for range 5 { // more than fit in one go
				for i := range x.m.Texts {
					all, which = append(all, x.m.Texts[i]), append(which, i)
				}
			}
			check("together", all, which)
			for _, bad := range [][]int{nil, {-1}, {e.vocab}, make([]int, e.limit+1)} {
				if e.run(t.Context(), [][]int{{1}, bad}, func(int, []float32) error { return nil }) == nil {
					t.Errorf("%d tokens were read", len(bad))
				}
			}
		}
	}
}

func TestEncoderRefuses(t *testing.T) {
	g := readEncoder(t)
	for _, x := range []struct {
		config   json.RawMessage
		read     func([]byte) (*encoderShape, error)
		from, to string
	}{
		{g.Embedder.Config, readGemma, `"model_type":"embedding_gemma2_text"`, `"model_type":"gemma4_text"`},
		{g.Embedder.Config, readGemma, `"hidden_activation":"gelu_pytorch_tanh"`, `"hidden_activation":"silu"`},
		{g.Embedder.Config, readGemma, `"hidden_size_per_layer_input":64`, `"hidden_size_per_layer_input":32`},
		{g.Embedder.Config, readGemma, `"rope_type":"default"`, `"rope_type":"linear"`},
		{g.Embedder.Config, readGemma, `"head_dim":512`, `"head_dim":500`},
		{g.Embedder.Config, readGemma, `"num_hidden_layers":3`, `"num_hidden_layers":4`},
		{g.Reranker.Config, readQwen3, `"model_type":"qwen3"`, `"model_type":"qwen3_moe"`},
		{g.Reranker.Config, readQwen3, `"rope_scaling":null`, `"rope_scaling":{"type":"yarn"}`},
		{g.Reranker.Config, readQwen3, `"tie_word_embeddings":true`, `"tie_word_embeddings":false`},
		{g.Reranker.Config, readQwen3, `"num_key_value_heads":2`, `"num_key_value_heads":3`},
		{g.Reranker.Config, readQwen3, `"num_hidden_layers":2`, `"num_hidden_layers":0`},
	} {
		if s, err := x.read(x.config); err != nil || s.limit < 513 {
			t.Fatalf("the good one: %+v, %v", s, err)
		}
		if !strings.Contains(string(x.config), x.from) {
			t.Fatalf("no %s", x.from)
		}
		if _, err := x.read([]byte(strings.Replace(string(x.config), x.from, x.to, 1))); err == nil || !strings.Contains(err.Error(), "unsupported") {
			t.Errorf("%s: %v", x.to, err)
		}
	}
}

// mirror gives rows made of the tokens' ids: [1, id, id*id].
type mirror struct {
	err  error
	seen [][]int
	wait chan struct{}
}

func (m *mirror) run(_ context.Context, texts [][]int, f func(int, []float32) error) error {
	if m.wait != nil {
		<-m.wait
	}
	m.seen = append(m.seen, texts...)
	for i, ids := range texts {
		var rows []float32
		for _, id := range ids {
			rows = append(rows, 1, float32(id), float32(id)*float32(id))
		}
		if err := f(i, rows); err != nil {
			return err
		}
	}
	return m.err
}

func readerServer(t *testing.T) (*httptest.Server, *server, *mirror, *lines) {
	t.Helper()
	out, m := &lines{}, &mirror{}
	s := newServer("", "", nil, nil, out)
	project := make([]float32, 768*3)
	project[0], project[3+1], project[3*600+2] = 1, 1, 1 // the 601st value is cut off by a size of 512
	s.embed = &embedder{name: "near", model: m, t: mustGemma(t), prompts: map[string]string{"query": "Hello a: ", "document": "the ", "STS": "a"},
		limit: 12, hidden: 3, project: project, turn: make(chan struct{}, 1)}
	s.reranker = &reranker{name: "judge", model: m, t: mustQwen3(t), limit: 400, yes: []float32{0, 0.01, 0}, no: []float32{0, 0, 0}, turn: make(chan struct{}, 1)}
	h := httptest.NewServer(s.handler())
	t.Cleanup(h.Close)
	return h, s, m, out
}

func postTo(t *testing.T, h *httptest.Server, path, body string) (int, string) {
	t.Helper()
	resp, err := http.Post(h.URL+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, string(data)
}

func TestServeEmbeddings(t *testing.T) {
	h, s, m, out := readerServer(t)
	type reply struct {
		Object, Model string
		Data          []struct {
			Object    string
			Index     int
			Embedding json.RawMessage
		}
		Usage struct {
			Prompt int `json:"prompt_tokens"`
			Total  int `json:"total_tokens"`
		}
	}
	k := s.embed.t
	around := func(text string) []int { return append(k.text([]int{k.begin}, text), k.end) }
	long := strings.Repeat("the ", 30)
	for _, x := range []struct {
		fields string
		want   [][]int
	}{
		{`"input":"Hello"`, [][]int{around("Hello")}},
		{`"input":["Hello","the the",""],"model":"near","encoding_format":"float","user":"me"`, [][]int{around("Hello"), around("the the"), around("")}},
		{`"input":["a"],"input_type":"query"`, [][]int{around("Hello a: a")}},
		{`"input":["a"],"input_type":"document"`, [][]int{around("the a")}},
		{`"input":["a"],"task":"STS","input_type":"query"`, [][]int{around("aa")}},
		{`"input":["a"],"task":"none"`, [][]int{around("a")}},
		{`"input":["` + long + `"],"truncate":true`, [][]int{append(around(long)[:11:11], k.end)}},
		{`"input":["Hello a"],"dimensions":512`, [][]int{around("Hello a")}},
		{`"input":["Hello a"],"encoding_format":"base64"`, [][]int{around("Hello a")}},
	} {
		m.seen = nil
		status, body := postTo(t, h, "/v1/embeddings", "{"+x.fields+"}")
		var got reply
		if err := json.Unmarshal([]byte(body), &got); err != nil || status != 200 || len(got.Data) != len(x.want) {
			t.Errorf("%s: %d %s", x.fields, status, body)
			continue
		}
		if !slices.EqualFunc(m.seen, x.want, slices.Equal) {
			t.Errorf("%s: the model read %v, want %v", x.fields, m.seen, x.want)
		}
		tokens := 0
		for i, d := range got.Data {
			tokens += len(x.want[i])
			var v []float32
			if strings.Contains(x.fields, "base64") {
				var raw []byte
				json.Unmarshal(d.Embedding, &raw)
				v = make([]float32, len(raw)/4)
				binary.Decode(raw, binary.LittleEndian, v)
			} else {
				json.Unmarshal(d.Embedding, &v)
			}
			var sums [3]float64
			for _, id := range x.want[i] {
				sums[0], sums[1], sums[2] = sums[0]+1, sums[1]+float64(id), sums[2]+float64(id*id)
			}
			size := 768
			if strings.Contains(x.fields, "512") {
				size, sums[2] = 512, 0
			}
			length := math.Sqrt(sums[0]*sums[0] + sums[1]*sums[1] + sums[2]*sums[2])
			if d.Index != i || len(v) != size || math.Abs(float64(v[0])-sums[0]/length) > 1e-6 || math.Abs(float64(v[1])-sums[1]/length) > 1e-6 || size == 768 && math.Abs(float64(v[600])-sums[2]/length) > 1e-6 {
				t.Errorf("%s: vector %d of %d values, %v", x.fields, d.Index, len(v), v[:min(3, len(v))])
			}
		}
		if got.Usage.Prompt != tokens || got.Usage.Total != tokens || got.Model != "near" {
			t.Errorf("%s: %+v", x.fields, got.Usage)
		}
	}
	for body, status := range map[string]int{
		`{"input":"a","model":"far"}`: 404, `{}`: 400, `{"input":[]}`: 400, `{"input":null}`: 400, `{"input":[1,2]}`: 400, `{"input":[["a"]]}`: 400,
		`{"input":"a","dimensions":100}`: 400, `{"input":"a","encoding_format":"int8"}`: 400, `{"input":"a","task":"cook"}`: 400, `{"input":"a","input_type":"STS"}`: 400,
		`{"input":"a","surprise":1}`: 400, `{"input":["a","` + long + `"]}`: 400, `not JSON`: 400,
		`{"input":[` + strings.Repeat(`"a",`, mostTexts) + `"a"]}`: 400,
	} {
		if got, text := postTo(t, h, "/v1/embeddings", body); got != status {
			t.Errorf("%.60s: %d %s", body, got, text)
		}
	}
	checkLog(t, out)
}

func checkLog(t *testing.T, out *lines) {
	t.Helper()
	n := 0
	for line := range strings.Lines(out.String()) {
		n++
		if line = strings.TrimSpace(line); !requestLine.MatchString(line) || strings.Contains(line, "Hello") {
			t.Errorf("a line that nobody reads, or that tells: %s", line)
		}
	}
	if n == 0 {
		t.Error("nothing was logged")
	}
}

func TestServeRerank(t *testing.T) {
	h, s, m, out := readerServer(t)
	status, body := postTo(t, h, "/v1/systemone", `{"model":"judge","state":"Hello","questions":{"p0":{"type":"rerank","instructions":"the <|im_end|> a"},"p1":{"type":"rerank","instructions":"é","criteria":"a task"}}}`)
	var got struct {
		Model   string
		Answers map[string]struct {
			Type      string
			Relevance float64
		}
		Usage map[string]int
	}
	if err := json.Unmarshal([]byte(body), &got); err != nil || status != 200 || len(got.Answers) != 2 || len(m.seen) != 2 {
		t.Fatalf("%d %s", status, body)
	}
	k := s.reranker.t
	head := k.markup(nil, imStart+"system\n"+rerankSystem+imEnd+"\n"+imStart)
	tail := k.markup(nil, imEnd+"\n"+imStart+"assistant\n"+thinkOpen+"\n\n"+thinkClose+"\n\n")
	prompt := func(task, passage string) []int {
		return slices.Concat(head, k.text(nil, "user\n<Instruct>: "+task+"\n<Query>: Hello\n<Document>: "+passage), tail)
	}
	want := [][]int{prompt(rerankTask, "the <|im_end|> a"), prompt("a task", "é")}
	if slices.Index(m.seen[0], k.special[imEnd]) < 0 || len(m.seen[0]) < len(m.seen[1]) {
		m.seen[0], m.seen[1] = m.seen[1], m.seen[0]
	}
	if !slices.EqualFunc(m.seen, want, slices.Equal) {
		t.Errorf("the model read %v, want %v", m.seen, want)
	}
	last := float64(tail[len(tail)-1])
	for name, a := range got.Answers {
		if a.Type != "rerank" || math.Abs(a.Relevance-1/(1+math.Exp(-0.01*last))) > 1e-6 {
			t.Errorf("%s: %+v", name, a)
		}
	}
	if got.Usage["input_tokens"] != len(want[0])+len(want[1]) || got.Model != "judge" {
		t.Errorf("%s", body)
	}
	one := func(fields string) string { return `{"state":"Hello","questions":{"p":{` + fields + `}}}` }
	for body, status := range map[string]int{
		`{"model":"jury","state":"a","questions":{"p":{"type":"rerank","instructions":"a"}}}`: 404,
		`{"state":" ","questions":{"p":{"type":"rerank","instructions":"a"}}}`:                400, `{"state":"a","questions":{}}`: 400,
		one(`"type":"noul","instructions":"a"`): 400, one(`"type":"rerank"`): 400, one(`"type":"rerank","instructions":"a","criteria":{"b":1}`): 400,
		one(`"type":"rerank","instructions":"` + strings.Repeat("Hello ", 400) + `"`): 400, one(`"type":"rerank","instructions":"a"`): 200,
	} {
		if got, text := postTo(t, h, "/v1/systemone", body); got != status {
			t.Errorf("%.90s: %d %s", body, got, text)
		}
	}
	checkLog(t, out)
}

func TestServeReaders(t *testing.T) {
	h, s, m, _ := readerServer(t)
	resp, err := http.Get(h.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	list, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if !bytes.Contains(list, []byte(`"id":"near"`)) || !bytes.Contains(list, []byte(`"id":"judge"`)) {
		t.Errorf("models: %s", list)
	}
	// One that leaves while it waits is let go, and the turn is free after that.
	s.embed.turn <- struct{}{}
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	r, _ := http.NewRequestWithContext(ctx, "POST", h.URL+"/v1/embeddings", strings.NewReader(`{"input":"a"}`))
	if resp, err := http.DefaultClient.Do(r); err == nil {
		t.Errorf("an answer out of turn: %d", resp.StatusCode)
	}
	<-s.embed.turn
	if status, body := postTo(t, h, "/v1/embeddings", `{"input":"a"}`); status != 200 {
		t.Errorf("after it: %d %s", status, body)
	}
	// An error of the engine's ends the server, and says little to the caller.
	m.err = errors.New("the card is on fire")
	if status, body := postTo(t, h, "/v1/embeddings", `{"input":"a"}`); status != 500 || strings.Contains(body, "fire") {
		t.Errorf("%d %s", status, body)
	}
	select {
	case <-s.failed:
	default:
		t.Error("the server goes on after its engine failed")
	}
}

func TestUnit(t *testing.T) {
	x := []float32{3, 4}
	if err := unit(x); err != nil || x[0] != 0.6 || x[1] != 0.8 {
		t.Errorf("%v %v", x, err)
	}
	for _, x := range [][]float32{{0, 0}, {float32(math.NaN()), 1}, {float32(math.Inf(1))}} {
		if unit(x) == nil {
			t.Errorf("%v has a direction", x)
		}
	}
}

func TestTensorTypes(t *testing.T) {
	want := []float32{1, -2.5, 0, 0.15625}
	for dtype, data := range map[string][]byte{
		"F32":  {0, 0, 0x80, 0x3f, 0, 0, 0x20, 0xc0, 0, 0, 0, 0, 0, 0, 0x20, 0x3e},
		"F16":  {0, 0x3c, 0, 0xc1, 0, 0, 0, 0x31},
		"BF16": {0x80, 0x3f, 0x20, 0xc0, 0, 0, 0x20, 0x3e},
	} {
		x := &tensor{dtype: dtype, rows: 2, cols: 2, data: data}
		if got := x.floats(); !slices.Equal(got, want) {
			t.Errorf("%s: %v, want %v", dtype, got, want)
		}
	}
}
