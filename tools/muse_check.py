"""Compares logits that goin made with those of transformers' own code, on a real Muse Glimmer INT4 checkpoint.

    python muse_check.py CHECKPOINT OUT/chat0 ...

Each chat is a .json with the tokens and a .f32 with goin's logits for every one, as TestMuseReal writes them. The weights are
unpacked by the formula in the checkpoint's qat_quantization_spec.json, one layer at a time: all of them would take 110 GB.
"""
import json, sys, time
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as ref

src = sys.argv[1]
cfg = AutoConfig.from_pretrained(src).get_text_config()
cfg._attn_implementation = "eager"
where = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
files = {f: safe_open(f"{src}/{f}", "pt") for f in set(where.values())}
get = lambda k: files[where[k]].get_tensor(k)


def weight(k):
    if k in where:
        return get(k).float()
    b, scale, offset = get(k + "_packed"), get(k + "_scale").float(), get(k + "_offset").float()
    q = torch.stack([b & 15, b >> 4], -1).view(*scale.shape, -1).float()
    return ((q + offset[..., None]) * scale[..., None]).to(torch.bfloat16).float().view(b.shape[0], -1)


def fill(module, prefix):
    for name, _ in list(module.named_parameters()):
        at = module.get_submodule(name.rpartition(".")[0])
        setattr(at, name.rpartition(".")[2], torch.nn.Parameter(weight(prefix + name), requires_grad=False))


chats = [(json.load(open(p + ".json")), p) for p in sys.argv[2:]]
start = time.time()
with torch.no_grad():
    with torch.device("meta"):
        model = ref.MuseGlimmerTextModel(cfg)
    model.eval()
    at = "model.language_model."
    fill(model.embed_tokens, at + "embed_tokens.")
    x = [model.embed_tokens(torch.tensor([c["ids"]])) for c, _ in chats]
    model.embed_tokens = None
    turn = ref.MuseGlimmerTextRotaryEmbedding(cfg)
    masks, angles = [], []
    for h in x:
        n = h.shape[1]
        assert n <= cfg.sliding_window, "longer than the window: the mask here is the plain one"
        masks.append(torch.full((n, n), torch.finfo(torch.float32).min).triu(1)[None, None])
        angles.append(turn(h, torch.arange(n)[None]))
    for i in range(cfg.num_hidden_layers):
        layer = model.layers[i]
        fill(layer, f"{at}layers.{i}.")
        for j in range(len(x)):
            x[j] = layer(x[j], attention_mask=masks[j], position_embeddings=angles[j] if cfg.layer_rope_theta[i] else None)
        model.layers[i] = torch.nn.Identity()
    fill(model.norm, at + "norm.")
    head = weight("lm_head.weight")
    for (c, p), h in zip(chats, x):
        want = model.norm(h)[0] @ head.T * cfg.output_multiplier
        want = torch.tanh(want / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
        got = torch.from_numpy(np.fromfile(p + ".f32", np.float32)).view(want.shape)
        diff = (got - want).abs()
        same = got.argmax(-1) == want.argmax(-1)
        top = want.topk(2).values
        gaps = (top[:, 0] - top[:, 1])[~same].tolist()
        kl = (want.log_softmax(-1).exp() * (want.log_softmax(-1) - got.log_softmax(-1))).sum(-1)
        print(f"{p}: {len(want)} positions, largest difference {diff.max():.3g}, mean {diff.mean():.3g}, of logits up to {want.abs().max():.3g}; "
              f"same first choice at {int(same.sum())}, reference's gap where not {gaps}; largest KL {kl.max():.3g}")
        made = c["ids"][c["prompt"]:]
        print("  the reference would make the same reply:", want[c["prompt"] - 1:-1].argmax(-1).tolist() == made)
print(f"{time.time() - start:.0f} s")
