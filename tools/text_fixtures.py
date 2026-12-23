"""Makes testdata/text: texts and chats, and the tokens that Qwen's own code gives for them.

    python text_fixtures.py CHECKPOINT OUT [TOKENS [CASES]]

The vocabulary is cut to its first TOKENS (3000), which is a vocabulary too, and small. 0 keeps all.
"""
import base64, json, os, random, sys
import tiktoken

src, out = sys.argv[1:3]
size, cases = (int(x) for x in (sys.argv[3:5] + ["3000", "300"][len(sys.argv) - 3:]))
sys.path.insert(0, src)
from encoding_qwen4 import Qwen4ChatEncoder

lines = open(f"{src}/tiktoken.model").read().splitlines()
full = len(lines)
lines = lines[:size or full]
config = json.load(open(f"{src}/tokenizer_config.json"))
added = {int(i) - full + len(lines): {"content": x["content"]} for i, x in config["added_tokens_decoder"].items()}
# The pattern of tokenization_qwen4.py.
source = open(f"{src}/tokenization_qwen4.py").read()
pattern = eval(source[source.index("pat_str = (") + 10:].split("\n    )\n")[0] + ")")
model = tiktoken.Encoding("qwen4", pat_str=pattern, special_tokens={x["content"]: i for i, x in added.items()},
                          mergeable_ranks={base64.b64decode(a): int(b) for a, b in (x.split() for x in lines)})


class Tokenizer:
    def tokenize_segment(self, text, *, allow_special=False):
        return model.encode(text, allowed_special="all") if allow_special else model.encode(text, disallowed_special=())

    def decode(self, ids, **_):
        return model.decode(ids)


r = random.Random(1)
BITS = ["a", "the", "Hello", "don't", "'S", "'ſ", "'LL", "'", "''re", "é", "e\u0301", "\u0301", "ß", "漢字", "かな", "한국어", "नमस्ते", "עברית", "١٢", "Ⅷ", "½",
        "0", "42", "3.14", " ", "  ", "     ", "\t", "\n", "\r\n", "\n\n", " \n ", "\r", "\u00a0", "\u2003", "\u0085", "\u200b", "\ufeff", "\x00", "\x1c", "\x7f", ".", ",",
        "!!!", "...", "()", "{}", "=>", "//", "_", "snake_case", "camelCase", "🙂", "👩‍👩‍👧", "🏳️‍🌈", "<think>", "</think>", "<|im_end|>", "<|im_start|>", "<tool_call>",
        "<", "|", ">", "\\", '"', "`", "http://a.b/c?d=e", "func main() {", "\tif x == nil {\n\t\treturn\n\t}\n", "=" * 40, "-" * 9, " " * 70, "\n" * 5, "ab" * 60]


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
    if kind == 1:
        return [r.choice([{"type": "text", "text": words(8)}, words(4)]) for _ in range(r.randrange(4))]
    if kind == 2:
        return r.choice([" \n", "\x1c\u2003"]) + words(6) + r.choice(["\n ", " \x1f"])
    return words(20)


def tool(i):
    f = {"name": f"tool_{i}", "description": words(9), "parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": data()}}}
    return r.choice([{"type": "function", "function": f}, {"function": f}, f, {"type": "function", "function": f, "strict": True}])


def chat():
    messages, calls = [], 0
    for _ in range(r.randrange(1, 9)):
        role = r.choice(["system", "developer", "user", "user", "assistant", "assistant", "tools"])
        if role != "tools":
            m = {"role": role, "content": content()}
            if role == "assistant":
                kind = r.randrange(5)
                if kind < 3:
                    m[["reasoning_content", "reasoning", "reasoning_content"][kind]] = [words(9), [{"type": "text", "text": words(5)}, words(3)], None][r.randrange(3)]
            messages.append(m)
            continue
        ids = []
        made = []
        for _ in range(r.randrange(1, 4)):
            ids.append(f"call_{calls}")
            calls += 1
            args = {words(2) or "k": data() for _ in range(r.randrange(4))}
            args = r.choice([args, json.dumps(args), json.dumps(args, indent=2, ensure_ascii=False), json.dumps([args, {"z": 1}]), "", None])
            made.append({"id": ids[-1], "type": "function", "function": {"name": f"tool_{r.randrange(3)}", "arguments": args}})
        messages.append({"role": "assistant", "content": content(), "tool_calls": made})
        r.shuffle(ids)
        if r.randrange(5) == 0:
            ids[0] = r.choice(["unknown", None])
        for i in ids:
            messages.append({"role": "tool", "content": content(), **({"tool_call_id": i} if i else {})})
    c = {"messages": messages, **r.choice([{}, {}, {"enable_thinking": False}, {"enable_thinking": True, "reasoning_effort": "low"},
                                           {"reasoning_effort": "xhigh"}, {"reasoning_effort": "off"}])}
    if r.randrange(2):
        c["tools"] = [tool(i) for i in range(r.randrange(1, 4))]
    return c


encoder = Qwen4ChatEncoder(Tokenizer())
texts = BITS + [words(60) for _ in range(cases)]
golden = {"texts": [{"text": x, "ids": model.encode(x, disallowed_special=()), "markup": model.encode(x, allowed_special="all")} for x in texts], "chats": []}
for _ in range(cases // 3):
    c = chat()
    golden["chats"].append({"chat": c, "ids": encoder.render_tokens(c["messages"], c.get("tools"), add_generation_prompt=True,
                            enable_thinking=c.get("enable_thinking"), reasoning_effort=c.get("reasoning_effort"))})
os.makedirs(out, exist_ok=True)
open(f"{out}/tiktoken.model", "w").write("\n".join(lines) + "\n")
json.dump({"added_tokens_decoder": added}, open(f"{out}/tokenizer_config.json", "w"), indent=1)
json.dump(golden, open(f"{out}/golden.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(lines), "tokens,", len(golden["texts"]), "texts,", len(golden["chats"]), "chats")
