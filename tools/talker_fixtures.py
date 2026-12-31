"""Makes testdata/talker.json: what transformers' Llama says as the talker of MiniCPM-o 5.5, unit by unit, always taking the likeliest token,
for made-up states and a small model whose weights come from a formula.

    python talker_fixtures.py OUT.json
    python talker_fixtures.py CHECKPOINT OUT.json     the real talker, for the same kind of input
"""
import json, math, sys
import numpy as np
import torch
from transformers import LlamaConfig, LlamaModel

torch.set_num_threads(6)


def values(shape, seed, scale, add=0.0):
    i = np.arange(math.prod(shape), dtype=np.int64)
    x = ((i * i % 65521 * 31 + i * 7919 + seed) % 65521) / 65521 - 0.5
    return torch.from_numpy((x * scale + add).astype(np.float32).reshape(shape)).half().float()


def talk(c, get, units):
    n = c["hidden_size"]
    llama = LlamaModel(LlamaConfig(hidden_size=n, intermediate_size=c["intermediate_size"], num_attention_heads=c["num_attention_heads"], vocab_size=8,
                                   num_hidden_layers=c["num_hidden_layers"], num_key_value_heads=c["num_key_value_heads"], max_position_embeddings=4096)).eval()
    llama.load_state_dict({k: get("tts.model." + k) if k != "embed_tokens.weight" else torch.zeros(8, n) for k in llama.state_dict()})
    words, sounds = get("tts.emb_text.weight"), get("tts.emb_code.0.weight")
    way = get("tts.head_code.0.parametrizations.weight.original1")
    head = get("tts.head_code.0.parametrizations.weight.original0") * way / way.norm(dim=1, keepdim=True)
    linear = lambda i, x: torch.nn.functional.linear(x, get(f"tts.projector_semantic.linear{i}.weight"), get(f"tts.projector_semantic.linear{i}.bias"))
    cache, at, out = None, 0, []
    for ids, states, end in units:
        x = torch.nn.functional.normalize(linear(2, torch.relu(linear(1, states))), dim=-1) + words[ids]
        marks = [c["text_eos_token_id"]] * end + [c["audio_bos_token_id"]]
        x, said, ended = torch.cat([x, words[marks]]), [], False
        for t in range(26):
            y = llama(inputs_embeds=x[None], position_ids=torch.arange(at, at + len(x))[None], past_key_values=cache, use_cache=True)
            cache, at = y.past_key_values, at + len(x)
            logits = head @ y.last_hidden_state[0, -1] / 0.8
            for token in set(said[-16:]):
                by = 1.05 ** said[-16:].count(token)
                logits[token] = logits[token] * by if logits[token] < 0 else logits[token] / by
            if not end and out:
                logits[-1] = -math.inf
            token = int(logits.argmax())
            ended = token == len(logits) - 1
            if ended or t == 25:
                break
            said.append(token)
            x = sounds[token][None]
        logits[-1] = max(float(logits[-1]), -99.0)
        out.append(dict(said=said, ended=ended, logits=[round(float(v), 4) for v in logits[::max(len(logits) // 40, 1)]]))
        print(len(said), "sounds", said, "up to", float(logits.max()))
    return out


with torch.no_grad():
    if len(sys.argv) == 3:
        from safetensors import safe_open
        src = sys.argv[1]
        where = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
        get = lambda k: safe_open(f"{src}/{where[k]}", "pt").get_tensor(k).float()
        c, names, shapes = json.load(open(f"{src}/config.json"))["tts_config"], [], []
    else:
        c = dict(hidden_size=128, intermediate_size=192, num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=2, llm_dim=96, num_audio_tokens=90,
                 num_text_tokens=60, audio_bos_token_id=58, text_eos_token_id=59)
        n = c["hidden_size"]
        llama = LlamaModel(LlamaConfig(hidden_size=n, intermediate_size=192, num_attention_heads=2, vocab_size=8, num_hidden_layers=2, num_key_value_heads=2))
        all_shapes = {"tts.model." + k: tuple(v.shape) for k, v in llama.state_dict().items() if k != "embed_tokens.weight"}
        all_shapes.update({"tts.emb_text.weight": (60, n), "tts.emb_code.0.weight": (90, n), "tts.head_code.0.parametrizations.weight.original0": (90, 1),
                           "tts.head_code.0.parametrizations.weight.original1": (90, n), "tts.projector_semantic.linear1.weight": (n, 96),
                           "tts.projector_semantic.linear1.bias": (n,), "tts.projector_semantic.linear2.weight": (n, n), "tts.projector_semantic.linear2.bias": (n,)})
        names = sorted(all_shapes)
        shapes = [all_shapes[k] for k in names]
        weights = {k: values(s, 1000 * i, 0.5 if len(s) == 1 else 0.4) for i, (k, s) in enumerate(zip(names, shapes))}
        get = weights.get
    units, first = [], 0
    for count, end in (9, 0), (3, 0), (20, 0), (2, 1):
        ids = [(first + i) * 7 % (c["num_text_tokens"] - 10) for i in range(count)]
        units.append((ids, values((count, c["llm_dim"]), 17 * first, 4.0), end))
        first += count
    out = talk(c, get, units)
    json.dump(dict(names=names, shapes=shapes, units=[dict(words=u[0], seed=17 * i, end=bool(u[2]), **o) for u, o, i in
                                                      zip(units, out, np.cumsum([0] + [len(u[0]) for u in units]).tolist())]), open(sys.argv[-1], "w"), separators=(",", ":"))
