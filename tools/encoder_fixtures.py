"""Makes testdata/encoder: what transformers' own code gives for made-up small models and texts.

    python encoder_fixtures.py EMBEDDINGGEMMA2 QWEN3_RERANKER OUT

The two are released checkpoints' folders, of which only the tokenizers are used, cut to a small part.
"""
import json, math, os, random, sys
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModel, Qwen3Config, Qwen3Model

gemma, qwen, out = sys.argv[1:4]
torch.set_num_threads(4)
os.makedirs(out, exist_ok=True)
golden = {}

r = random.Random(1)
BITS = ["a", "the", "Hello", " don't", "'S", "'ll", "é", "e\u0301", "\u0301", "\u0939\u093f", "漢字", "١٢", "½", "0", "42", " 1999", " ", "  ", "     ", "\t", "\n", "\n\n\n", "\r\n", " \n ",
        "\u00a0", "\u2003", "\u200b", ".", ",", "!!!", "...", "()", "_", "snake_case", "🙂", "<", "|", "\"", " gordi", " .", "func (t *T) text() {\n\t\treturn nil\n}", "ab" * 30, "\U00010348"]
texts = ["".join(r.choice(BITS) for _ in range(r.randint(1, 9))) for _ in range(250)]
marked = [t + r.choice(["<bos>", "<eos>", "<|tool>", "<mask>x", "<|tool_call>", "<|\"|>"]) + u for t, u in zip(texts[:30], texts[30:])]


def goldens(name, full, texts):
    json.dump(full, open(f"{out}/{name}.json", "w"), ensure_ascii=True, separators=(",", ":"))
    tok = Tokenizer.from_str(json.dumps(full))
    golden[name] = [dict(text=t, ids=tok.encode(t, add_special_tokens=False).ids) for t in texts]
    print(name, len(full["model"]["vocab"]), "tokens", len(full["model"]["merges"]), "merges")


# Gemma's: the bytes, the characters of the texts, and what can be made of those among the first 6000 ids.
full = json.load(open(f"{gemma}/tokenizer.json"))
vocab, added = full["model"]["vocab"], {a["content"] for a in full["added_tokens"]}
chars = set("".join(texts).replace(" ", "▁")) - set("\U00010348\u0939")
keep = {k: v for k, v in vocab.items() if k in added or k in chars or (len(k) == 6 and k.startswith("<0x")) or (v < 6000 and set(k) <= chars and len(k) > 1)}
merges = [m for m in full["model"]["merges"] if all(p in keep for p in m) and "".join(m) in keep]
full["model"].update(vocab=keep, merges=merges)
full["post_processor"] = None
goldens("gemma", full, texts + marked)

# Qwen3's: the first 3000.
full = json.load(open(f"{qwen}/tokenizer.json"))
vocab = {k: v for k, v in full["model"]["vocab"].items() if v < 3000}
merges = [m for m in full["model"]["merges"] if "".join(m if isinstance(m, list) else m.split(" ")) in vocab]
full["model"].update(vocab=vocab, merges=merges)
special = [a for a in full["added_tokens"] if a["content"] in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")]
full.update(added_tokens=[], post_processor=None)
goldens("qwen3", full, texts)
full["added_tokens"] = special
json.dump(dict(model=dict(vocab=vocab), added_tokens=special), open(f"{out}/qwen3.json", "w"), ensure_ascii=True, separators=(",", ":"))


# Models that compute: their weights come from a formula, so they needn't be kept.
def values(shape, seed, scale, add):
    i = np.arange(math.prod(shape), dtype=np.int64)
    x = ((i * i % 65521 * 31 + i * 7919 + seed) % 65521) / 65521 - 0.5
    return torch.from_numpy((x * scale + add).astype(np.float32).reshape(shape)).half().float()


def run(name, model, prefix, texts):
    model = model.eval()
    state = model.state_dict()
    assert all(v.dtype == torch.float32 for v in state.values())
    names = sorted(state)
    for i, k in enumerate(names):
        one = "norm" in k or k.endswith("layer_scalar")
        scale, add = (0.5, 1.0) if one else (0.3, 0.0)
        if name == "embedder" and (".q_norm" in k or ".k_norm" in k):  # its scores aren't scaled down, and sharp ones hang on the last bit
            scale, add = 0.03, 0.06
        state[k].copy_(values(tuple(state[k].shape), 1000 * i, scale, add))
    golden[name] = dict(config=None, names=[prefix + k for k in names], shapes=[list(state[k].shape) for k in names], texts=[], hidden=[])
    for ids in texts:
        with torch.no_grad():
            h = model(input_ids=torch.tensor([ids])).last_hidden_state[0]
        golden[name]["texts"].append(ids)
        golden[name]["hidden"].append([[round(float(v), 5) for v in h[at][::7]] for at in (0, len(ids) // 2, len(ids) - 1)])


VOCAB = 300
texts = [[(i * i * 7 + i * k + k) % VOCAB for i in range(n)] for k, n in enumerate((1, 40, 513, 2, 64, 65, 33))]
config = AutoConfig.from_pretrained(gemma).text_config.to_dict()
kinds = ["sliding_attention", "sliding_attention", "full_attention"]
config.update(vocab_size=VOCAB, hidden_size=64, hidden_size_per_layer_input=64, intermediate_size=160, num_hidden_layers=3, layer_types=kinds, embedding_dim=48,
              num_attention_heads=4, num_key_value_heads=2, head_dim=256, per_layer_config={"02": dict(head_dim=512, num_key_value_heads=1)})
c = AutoConfig.for_model("embedding_gemma2_text", **{k: v for k, v in config.items() if k != "model_type"})
c._attn_implementation = "eager"
run("embedder", AutoModel.from_config(c, dtype=torch.float32), "language_model.", texts)
golden["embedder"]["config"] = dict(model_type="embedding_gemma2", text_config=config)

config = dict(model_type="qwen3", vocab_size=VOCAB, hidden_size=64, intermediate_size=160, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=128, hidden_act="silu",
              rms_norm_eps=1e-6, rope_theta=1000000, rope_scaling=None, attention_bias=False, use_sliding_window=False, tie_word_embeddings=True, max_position_embeddings=4096)
run("reranker", Qwen3Model(Qwen3Config(**{k: v for k, v in config.items() if k != "model_type"}, attn_implementation="eager")), "model.", texts)
golden["reranker"]["config"] = config

json.dump(golden, open(f"{out}/golden.json", "w"), separators=(",", ":"))
