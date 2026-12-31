"""Compares logits that goin made with those of transformers' own code, on a real MiniCPM-o 5.5 checkpoint.

    python omni_check.py CHECKPOINT OUT/chat0 ...

Each chat is a .json with the tokens and a .f32 with goin's logits for every one, as TestOmniReal writes them. The weights are
taken one layer at a time: all of them would take 140 GB as 32-bit floats.
"""
import json, sys, time
import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as ref

src = sys.argv[1]
config = json.load(open(f"{src}/config.json"))
cfg = Qwen3_5MoeTextConfig(**{k: v for k, v in config.items() if k not in ("model_type", "vision_config", "audio_config", "auto_map", "architectures")})
cfg._attn_implementation = "eager"
where = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
files = {f: safe_open(f"{src}/{f}", "pt") for f in set(where.values())}


def fill(module, prefix):
    for name, _ in list(module.named_parameters()):
        at = module.get_submodule(name.rpartition(".")[0])
        k = "llm." + prefix + name
        setattr(at, name.rpartition(".")[2], torch.nn.Parameter(files[where[k]].get_tensor(k).float(), requires_grad=False))
    return module


chats = [(json.load(open(p + ".json")), p) for p in sys.argv[2:]]
start = time.time()
with torch.no_grad():
    with torch.device("meta"):
        model = ref.Qwen3_5MoeForCausalLM(cfg).eval()
    body = model.model
    fill(body.embed_tokens, "model.embed_tokens.")
    x = [body.embed_tokens(torch.tensor([c["ids"]])) for c, _ in chats]
    body.embed_tokens = None
    turn = ref.Qwen3_5MoeTextRotaryEmbedding(cfg)
    masks, angles = [], []
    for h in x:
        n = h.shape[1]
        masks.append(torch.full((n, n), torch.finfo(torch.float32).min).triu(1)[None, None])
        angles.append(turn(h, torch.arange(n).view(1, 1, -1).expand(3, 1, -1)))
    for i, kind in enumerate(cfg.layer_types):
        layer = fill(body.layers[i], f"model.layers.{i}.")
        for j in range(len(x)):
            x[j] = layer(x[j], position_embeddings=angles[j], attention_mask=masks[j] if kind == "full_attention" else None)
        body.layers[i] = torch.nn.Identity()
    fill(body.norm, "model.norm.")
    fill(model.lm_head, "lm_head.")
    for (c, p), h in zip(chats, x):
        want = model.lm_head(body.norm(h)[0])
        got = torch.from_numpy(np.fromfile(p + ".f32", np.float32)).view(want.shape)
        diff = (got - want).abs()
        same = got.argmax(-1) == want.argmax(-1)
        top = want.topk(2).values
        gaps = (top[:, 0] - top[:, 1])[~same].tolist()
        kl = (want.log_softmax(-1).exp() * (want.log_softmax(-1) - got.log_softmax(-1))).sum(-1)
        print(f"{p}: {len(want)} positions, largest difference {diff.max():.3g}, mean {diff.mean():.3g}, of logits up to {want.abs().max():.3g}; "
              f"same first choice at {int(same.sum())}, reference's gap where not {gaps}; largest KL {kl.max():.3g}")
        print("  the reference would make the same reply:", want[c["prompt"] - 1:-1].argmax(-1).tolist() == c["ids"][c["prompt"]:])
print(f"{time.time() - start:.0f} s")
