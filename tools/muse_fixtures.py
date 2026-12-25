"""Makes testdata/muse and testdata/muse-int4: small random Muse Glimmer models and the logits transformers' own code gives.

    python muse_fixtures.py OUT

The second's weights are stored as Meta's INT4 checkpoint has them, by the formulas in its qat_quantization_spec.json, and the
reference runs on what they stand for. The vision tower is left out of both.
"""
import json, os, sys
import torch
import transformers
from safetensors.torch import save_file
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

torch.set_num_threads(4)
GROUP = 256
SLIDE, FULL = "sliding_attention", "full_attention"
VISION = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=1, num_attention_heads=2, layer_types=[FULL])
COMMON = dict(rms_norm_eps=1e-5, post_norm_eps=1e-8, hidden_activation="silu", attention_bias=False,
              tie_word_embeddings=False, max_position_embeddings=4096, bos_token_id=1, eos_token_id=2, pad_token_id=0)
MODELS = {
    # The window is passed many times over, and one layer of each kind follows another.
    "muse": dict(length=48, packed=False, text=dict(
        vocab_size=120, hidden_size=48, intermediate_size=72, num_hidden_layers=6, num_attention_heads=6,
        num_key_value_heads=2, head_dim=12, sliding_window=7, qk_scale_factor=3.1, output_multiplier=0.4,
        final_logit_softcapping=9.0, layer_types=[SLIDE, SLIDE, FULL, SLIDE, FULL, FULL],
        layer_rope_theta=[10000.0, 10000.0, 0, 10000.0, 0, 0],
        rope_parameters=dict(rope_type="default", rope_theta=10000.0))),
    "muse-int4": dict(length=24, packed=True, text=dict(
        vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=8,
        num_key_value_heads=2, head_dim=32, sliding_window=5, qk_scale_factor=3.87, output_multiplier=0.2,
        final_logit_softcapping=20.0, layer_types=[SLIDE, FULL], layer_rope_theta=[500000.0, 0],
        rope_parameters=dict(rope_type="default", rope_theta=500000.0))),
}


def pack(w):
    """fractional_q4: the codes, two to a byte, with an f16 scale and offset for every GROUP weights of a row."""
    rows, cols = w.shape
    g = w.float().view(rows, cols // GROUP, GROUP)
    low, high = g.amin(-1), g.amax(-1)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = (span / 15).clamp(min=2.0 ** -24).to(torch.float16)
    offset = (low / scale.float()).to(torch.float16)
    q = torch.round(g / scale.float()[..., None] - offset.float()[..., None]).clamp(0, 15)
    value = ((q + offset.float()[..., None]) * scale.float()[..., None]).view(rows, cols).to(torch.bfloat16)
    q = q.to(torch.uint8).view(rows, cols)
    return {"_packed": q[:, ::2] | q[:, 1::2] << 4, "_scale": scale, "_offset": offset}, value.float()


def make(name, spec, out):
    for seed in range(100):
        cfg = MuseGlimmerConfig(text_config=dict(COMMON, **spec["text"]), vision_config=VISION, image_token_id=3, video_token_id=4)
        cfg._attn_implementation = "eager"
        model = MuseGlimmerForConditionalGeneration(cfg).eval()
        g, stored = torch.Generator().manual_seed(seed), {}
        for key, p in model.state_dict(keep_vars=True).items():
            if "vision" in key or not isinstance(p, torch.nn.Parameter):
                continue
            n = torch.randn(p.shape, generator=g)
            w = 1 + 0.3 * n if key.endswith("language_model.norm.weight") else 0.3 * n if p.dim() == 1 else n * (1.5 / p.shape[-1] ** 0.5)
            if spec["packed"] and p.dim() == 2:
                parts, p.data = pack(w)
                stored.update({key + suffix: v.contiguous() for suffix, v in parts.items()})
            else:
                stored[key] = w.to(torch.bfloat16)
                p.data = stored[key].float()
        ids = torch.randint(5, spec["text"]["vocab_size"], (1, spec["length"]), generator=torch.Generator().manual_seed(1000 + seed))
        with torch.no_grad():
            logits, now, nxt = model(input_ids=ids, use_cache=False).logits[0], ids, []
            last = logits[-1]
            gap = min((row.topk(2).values[0] - row.topk(2).values[1]).item() for row in logits)
            for _ in range(12):
                gap = min(gap, (last.topk(2).values[0] - last.topk(2).values[1]).item())
                nxt.append(int(last.argmax()))
                now = torch.cat([now, torch.tensor([[nxt[-1]]])], 1)
                last = model(input_ids=now, use_cache=False).logits[0, -1]
        if gap > 1e-3 and 2 not in nxt:
            break
        print(f"{name}: seed {seed} skipped, closest first choice {gap:.2g}")
    else:
        sys.exit(f"{name}: no usable seed")
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    save_file(stored, os.path.join(d, "model.safetensors"))
    text = {k: v for k, v in cfg.text_config.to_dict().items() if k in spec["text"] or k in COMMON or k == "model_type"}
    conf = {"model_type": "muse_glimmer", "text_config": text}
    if spec["packed"]:
        conf["quantization_config"] = {"quant_method": "fractional_q4", "group_size": GROUP}
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(conf, f, indent=1)
    with open(os.path.join(d, "golden.json"), "w") as f:
        json.dump({"made_by": f"tools/muse_fixtures.py, transformers {transformers.__version__}, seed {seed}",
                   "ids": ids[0].tolist(), "next": nxt,
                   "logits": [[float(f"{v:.8g}") for v in row] for row in logits.tolist()]}, f)
    print(f"{name}: seed {seed}, closest first choice {gap:.2g}, max |logit| {logits.abs().max():.3g}, "
          f"{len(set(logits.argmax(-1).tolist()))} different picks")


if __name__ == "__main__":
    for name, spec in MODELS.items():
        make(name, spec, sys.argv[1])
