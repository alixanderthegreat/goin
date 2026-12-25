"""Makes testdata/muse-text: texts and chats, and the tokens that Meta's tokenizer.json and chat_template.jinja give for them.

    python muse_text_fixtures.py CHECKPOINT OUT [TOKENS [CASES]]

The vocabulary is cut to its first TOKENS (3000), which is a vocabulary too, and small, with the few control tokens that chats use.
0 keeps all. The day is always 2026-12-24.
"""
import datetime, itertools, json, os, random, sys
import transformers.utils.chat_template_utils as templates
from transformers import PreTrainedTokenizerFast

src, out = sys.argv[1:3]
size, cases = (int(x) for x in (sys.argv[3:5] + ["3000", "300"][len(sys.argv) - 3:]))


class Day(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 24)


templates.datetime = Day
os.makedirs(out, exist_ok=True)
file = json.load(open(f"{src}/tokenizer.json"))
if size:
    full = len(file["model"]["vocab"])
    keep = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|patch|>", "<|video|>",
            "<|image_start|>", "<|image_end|>", "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>"]
    file["model"]["vocab"] = {k: i for k, i in file["model"]["vocab"].items() if i < size}
    small = file["model"]["vocab"]
    file["model"]["merges"] = [m for m in file["model"]["merges"] if m[0] in small and m[1] in small and m[0] + m[1] in small]
    file["added_tokens"] = [dict(x, id=size + i) for i, x in enumerate(x for x in file["added_tokens"] if x["content"] in keep)]
    file["post_processor"] = None
    assert len(file["added_tokens"]) == len(keep) and full == 200000
json.dump(file, open(f"{out}/tokenizer.json", "w"), ensure_ascii=False, separators=(",", ":"))
t = PreTrainedTokenizerFast(tokenizer_file=f"{out}/tokenizer.json", bos_token="<|begin_of_text|>")
template = open(f"{src}/chat_template.jinja").read()

r = random.Random(size + 1)
BITS = ["a", "the", "Hello", "don't", "DON'T", "HTTPServer", "iPhone's", "'S", "'ſ", "it'ſ", "'LL", "we'LL", "'", "''re", "é", "e\u0301", "E\u0301", "\u0301", "\u0301A", "\u0301a",
        "ß", "ǅ", "ʰ", "Aʰ", "ʰA", "漢字", "A漢", "漢A", "AB漢C", "かな", "한국어", "नमस्ते", "עברית", "١٢", "Ⅷ", "½", "0", "42", "3.14", "1234567", " ", "  ", "     ", "\t", "\n",
        "\r\n", "\n\n", " \n ", "\r", "\u00a0", "\u2003", "\u0085", "\u200b", "\ufeff", "\x00", "\x1c", "\x7f", ".", ",", "!!!", "...", "()", "{}", "=>", "//", ".\n/", "/\n", "_",
        "snake_case", "camelCase", "SCREAMING_CASE", "🙂", "👩‍👩‍👧", "🏳️‍🌈", "<|eot|>", "<|start|>", "<|patch|>", "<image>", "<video>", "<", "|", ">", "\\", '"', "&", "`",
        "Reasoning effort", "reasoning strength: 3", "http://a.b/c?d=e", "func main() {", "\tif x == nil {\n\t\treturn\n\t}\n", "=" * 40, " " * 70, "\n" * 5, "ab" * 60, "AB" * 30]


def words(n):
    return "".join(r.choice(BITS) + r.choice(["", "", " ", "\n"]) for _ in range(r.randrange(n)))


def data(depth=0):
    kind = r.randrange(9 if depth < 3 else 6)
    if kind < 2:
        return words(5)
    if kind < 6:
        return [None, True, False, r.randrange(-99, 10**20), r.uniform(-9, 9), 1e16, 1e15, 1.5e-7, 0.0001, -0.0, 100.0, 1e300][r.randrange(12)]
    if kind == 6:
        return [data(depth + 1) for _ in range(r.randrange(4))]
    return {words(3): data(depth + 1) for _ in range(r.randrange(4))}


def content():
    kind = r.randrange(8)
    if kind == 0:
        return None
    if kind == 1:  # a part's end and the next one's start make no control token here: goin doesn't let them
        return [{"type": "text", "text": words(8) + "."} for _ in range(r.randrange(4))]
    return words(20)


def function(name):
    f = {"name": name}
    if r.randrange(4):
        f["description"] = r.choice([words(9), "", None])
    if r.randrange(4):
        f["parameters"] = r.choice([{}, None, {"type": "object", "properties": {"a": {"type": "string"}, "b": data()}},
                                    {"type": "object", "properties": {}, "additionalProperties": r.choice([True, False])}])
    if not r.randrange(3):
        f["defer_loading"] = r.choice([True, False])
    return f


def tool(i):
    f = function(r.choice([f"tool_{i}", f'odd "{i}" <|x|>\n&\'>']))
    if r.randrange(4) == 0:
        n = {"type": "namespace", "name": f"space_{r.randrange(3)}", "tools": [r.choice([m, {"type": "function", "function": m}]) for m in
             (function(f"f{j}") for j in range(r.randrange(4)))]}
        if r.randrange(2):
            n["description"] = r.choice(["", words(5)])
        if r.randrange(2):
            n["defer_loading"] = r.choice([True, False])
        return n
    return r.choice([{"type": "function", "function": f}, {"function": f}, dict(f, type="function")])


def chat():
    messages, calls = [], 0
    for _ in range(r.randrange(1, 9)):
        role = r.choice(["system", "developer", "user", "user", "assistant", "assistant", "tools"])
        if role != "tools":
            m = {"role": role, "content": content()}
            if role == "assistant" and r.randrange(5) < 3:
                m[r.choice(["reasoning_content", "reasoning"])] = r.choice([words(9), None, ""])
            messages.append(m)
            continue
        made = []
        for _ in range(r.randrange(1, 4)):
            name = r.choice(["tool_1", "space_1.f2", 'odd "1" <|x|>\n&\'>'])
            made.append({"id": f"call_{calls}", "type": "function", "function": {"name": name, "arguments": {words(2) or "k": data() for _ in range(r.randrange(4))}}})
            calls += 1
        messages.append({"role": "assistant", "content": content(), "tool_calls": made})
        if not r.randrange(4):
            continue  # the calls were never answered
        for m in r.sample(made, len(made)):
            messages.append({"role": "tool", "content": content(), **r.choice([{"tool_call_id": m["id"]}, {"tool_call_id": "unknown"}, {"name": "tool_9"},
                                                                              {"name": "", "tool_call_id": m["id"]}])})
    c = {"messages": messages, **r.choice([{}, {}, {"reasoning_effort": "low"}, {"reasoning_effort": "medium"}, {"reasoning_effort": "high"}])}
    if r.randrange(2):
        c["tools"] = [tool(i) for i in range(r.randrange(1, 4))]
    return c


def plain(text):
    t.backend_tokenizer.encode_special_tokens = True
    ids = t.backend_tokenizer.encode(text, add_special_tokens=False).ids
    t.backend_tokenizer.encode_special_tokens = False
    return ids


def pieces(text):
    """Where the text is cut before anything is merged, in characters."""
    return [end for _, (_, end) in t.backend_tokenizer.pre_tokenizer.pre_tokenize_str(text)]


golden = {"texts": [{"text": x, "ids": plain(x), "pieces": pieces(x)} for x in BITS + [words(60) for _ in range(cases)]], "chats": []}
chats = [chat() for _ in range(cases // 2)]
for marks in itertools.product([None, True, False], repeat=2):  # what a deferred namespace shows of its functions
    chats.append({"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "namespace", "name": "space", "defer_loading": True, "tools": [
        {"name": f"f{i}", **({} if x is None else {"defer_loading": x})} for i, x in enumerate(marks)]}]})
for c in chats:
    text = t.apply_chat_template(c["messages"], tools=c.get("tools"), chat_template=template, add_generation_prompt=True, tokenize=False,
                                 **({"reasoning_effort": c["reasoning_effort"]} if "reasoning_effort" in c else {}))
    golden["chats"].append({"chat": c, "ids": t.backend_tokenizer.encode(text, add_special_tokens=False).ids})

# Chats with pictures of one token, and a video of four frames, two to a second. The marks are what processing_muse_glimmer.py makes of
# the template's: it can't be imported without torchvision.
IMAGE, VIDEO = {"type": "image_url", "image_url": {"url": "PICTURE"}}, {"type": "video", "video": ["FRAME0", "FRAME1", "FRAME0", "FRAME1"]}
SHOWN = {"<|patch|>": "<|image_start|><|patch|><|image_end|>",
         "<|video|>": "<|vid_start|>Time: 0.0s<|video|><|vid_frame_separator|>Time: 1.0s<|video|><|vid_end|>"}
said = lambda s: {"type": "text", "text": s}
golden["seen"] = []
for messages in [
    [{"role": "user", "content": [said("What is "), IMAGE, said(" this? <|patch|>"), IMAGE]}],
    [{"role": "system", "content": "x"}, {"role": "user", "content": [VIDEO, said("When?"), IMAGE]}],
    [{"role": "user", "content": [IMAGE]}, {"role": "assistant", "content": [IMAGE], "reasoning_content": "Hm."}, {"role": "user", "content": "go"},
     {"role": "assistant", "content": [said("a"), VIDEO], "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {}}}]},
     {"role": "tool", "tool_call_id": "1", "content": [said("here"), IMAGE]}]]:
    text = t.apply_chat_template(messages, chat_template=template, add_generation_prompt=True, tokenize=False)
    for mark, shown in SHOWN.items():
        text = text.replace(mark, shown)
    golden["seen"].append({"chat": {"messages": messages}, "ids": t.backend_tokenizer.encode(text, add_special_tokens=False).ids})
json.dump(golden, open(f"{out}/golden.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(file["model"]["vocab"]), "tokens,", len(golden["texts"]), "texts,", len(golden["chats"]), "chats")
