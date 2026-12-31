"""Makes testdata/omni-text: texts and chats, and the tokens that MiniCPM-o's tokenizer.json and chat_template.jinja give for them.

    python omni_text_fixtures.py CHECKPOINT OUT [TOKENS [CASES]]

The vocabulary is cut to its first TOKENS (500), which is a vocabulary too, and small, with the control tokens of the template. 0 keeps all.
"""
import json, os, random, sys
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import render_jinja_template

src, out = sys.argv[1:3]
size, cases = (int(x) for x in (sys.argv[3:5] + ["500", "14"][len(sys.argv) - 3:]))
file = json.load(open(f"{src}/tokenizer.json"))
template = open(f"{src}/chat_template.jinja").read()
vocab = file["model"]["vocab"]
full = len(vocab)
size = size or full
file["model"]["vocab"] = {k: i for k, i in vocab.items() if i < size}
file["model"]["merges"] = [m for m in file["model"]["merges"] if vocab["".join(m if isinstance(m, list) else m.split(" "))] < size]
if size < full:
    file["added_tokens"] = [x for x in file["added_tokens"] if x["content"] in template or x["content"] in ("<|endoftext|>", "<|audio_start|>", "<|audio_end|>", "<slice>", "</slice>", "<image_id>", "</image_id>")]
for i, x in enumerate(file["added_tokens"]):
    x["id"] = size + i
file["post_processor"] = None
os.makedirs(out, exist_ok=True)
json.dump(file, open(f"{out}/tokenizer.json", "w"), ensure_ascii=False, separators=(",", ":"))
model = Tokenizer.from_file(f"{out}/tokenizer.json")
names = [x["content"] for x in file["added_tokens"]]

r = random.Random(1)
BITS = ["a", "the", "Hello", "don't", "'S", "'ſ", "'LL", "'", "''re", "é", "e\u0301", "\u0301", "ß", "漢字", "한국어", "नमस्ते", "עברית", "١٢", "Ⅷ", "½", "Å",
        "0", "42", "3.14", " ", "  ", "     ", "\t", "\n", "\r\n", "\n\n", " \n ", "\r", "\u00a0", "\u2003", "\u0085", "\u200b", "\ufeff", "\x00", "\x1c", "\x7f", ".", ",",
        "!!!", "()", "{}", "=>", "//", "_", "snake_case", "camelCase", "🙂", "👩‍👩‍👧", "<", "|", ">", "\\", '"', "http://a.b/c?d=e", "\tif x == nil {\n\t\treturn\n\t}\n"]
CONTROLS = ["<think>", "</think>", "<|im_end|>", "<|im_start|>", "<tool_call>", "</tool_response>"]


def words(n, bits=BITS):
    return "".join(r.choice(bits) + r.choice(["", "", " ", "\n"]) for _ in range(r.randrange(n)))


def data(depth=0):
    kind = r.randrange(9 if depth < 2 else 6)
    if kind < 2:
        return words(4)
    if kind < 6:
        return r.choice([None, True, False, r.randrange(-99, 10**20), r.uniform(-9, 9), 1e16, 1e15, 1.5e-7, 0.0001, -0.0, 100.0])
    if kind == 6:
        return [data(depth + 1) for _ in range(r.randrange(4))]
    return {words(3): data(depth + 1) for _ in range(r.randrange(3))}


def content():
    kind = r.randrange(6)
    if kind == 0:
        return None
    if kind == 1:
        return [{"type": "text", "text": words(4)} for _ in range(r.randrange(4))]
    if kind == 2:
        return r.choice([" \n", "\x1c\u2003"]) + words(5) + r.choice(["\n ", " \x1f"])
    return words(9)


def tool(i):
    return {"type": "function", "function": {"name": f"tool_{i}", "description": words(5), "parameters": {"type": "object", "properties": {"b": data()}}}}


def chat():
    messages, calls = [{"role": "system", "content": content()}] * r.randrange(2), 0
    messages.append({"role": "user", "content": content()})
    for _ in range(r.randrange(6)):
        role = r.choice(["user", "assistant", "tools", "tools"])
        m = {"role": "user" if role == "user" else "assistant", "content": content()}
        if role != "user":
            kind = r.randrange(5)
            if kind < 2:
                m["reasoning_content"] = [words(6), None][kind]
            elif kind == 2:
                m["content"] = r.choice(["<think>\n", "", "x<think>"]) + words(5) + "\n</think>\n\n" + words(5)
        messages.append(m)
        if role != "tools":
            continue
        m["tool_calls"] = []
        for _ in range(r.randrange(1, 4)):
            args = {words(2) or "k": data() for _ in range(r.randrange(4))}
            m["tool_calls"].append({"id": f"call_{calls}", "type": "function", "function": {"name": f"tool_{r.randrange(3)}", "arguments": args}})
            calls += 1
        messages += [{"role": "tool", "content": content(), "tool_call_id": x["id"]} for x in m["tool_calls"]]
    c = {"messages": messages, **r.choice([{}, {"enable_thinking": False}, {"enable_thinking": True}])}
    if r.randrange(3) == 0:
        c["tools"] = [tool(i) for i in range(r.randrange(1, 3))]
    return c


def ids(text, plain=False):
    if not plain:
        return model.encode(text, add_special_tokens=False).ids
    # The control tokens' names as text: the same file without them.
    return bare.encode(text, add_special_tokens=False).ids


bare = Tokenizer.from_str(json.dumps({**file, "added_tokens": []}))
texts = BITS + CONTROLS + [words(20, BITS + CONTROLS) for _ in range(cases)]
golden = {"texts": [{"text": x, "ids": ids(x, True), "markup": ids(x)} for x in texts], "chats": []}
for _ in range(cases):
    c = chat()
    (said,), _ = render_jinja_template([c["messages"]], tools=c.get("tools"), chat_template=template, add_generation_prompt=True,
                                       **({"enable_thinking": c["enable_thinking"]} if "enable_thinking" in c else {}))
    golden["chats"].append({"chat": c, "ids": ids(said)})
json.dump(golden, open(f"{out}/golden.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(size, "tokens,", len(golden["texts"]), "texts,", len(golden["chats"]), "chats,", len(names), "control tokens")
