"""Makes testdata/muse-pictures: a small random Muse Glimmer 1.5 that sees, and what transformers' own code gives for it.

    python muse_vision_fixtures.py OUT

transformers 5.26 follows Muse Glimmer 1.0 and ignores two keys that 1.5's config.json has. as_1_5 adds what they mean, as Meta's own
code for ExecuTorch and llama.cpp has it: use_ij_pos_encoding reads the table of places row by row, and video_compression_ratio
averages each 2x2 patches of a video before they become tokens.
"""
import ast, itertools, json, math, os, random, sys
import numpy as np
import torch
import transformers
from PIL import Image
from safetensors.torch import save_file
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from transformers.models.muse_glimmer import modeling_muse_glimmer as code
from muse_fixtures import COMMON, GROUP, MODELS, pack

VISION = dict(hidden_size=192, intermediate_size=256, num_hidden_layers=5, num_attention_heads=2, pos_emb_height=4, pos_emb_width=4,
              max_position_embeddings=16, layer_norm_eps=1e-5, layer_types=["window_attention"] * 3 + ["full_attention"] * 2)
EXTRA = dict(use_ij_pos_encoding=True, video_compression_ratio=4)
FINE = 32  # the tower's group


def reference(path, name):
    """A function out of a file of transformers that needs torchvision to be imported."""
    tree = ast.parse(open(os.path.join(transformers.__path__[0], path)).read())
    names = {"math": math, "itertools": itertools}
    exec(compile(ast.Module([x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name], []), name, "exec"), names)
    return names[name]


def as_1_5():
    """Reads the places by row and column: the reference swaps the two before it calls this."""
    plain = code.get_vision_interpolation_indices_and_weights
    code.get_vision_interpolation_indices_and_weights = lambda grid, **k: plain(grid[:, [0, 2, 1]], **k)


def pooled(x, grid):
    t, h, w = grid.tolist()
    return x.view(t, h // 2, 2, w // 2, 2, -1).mean((2, 4)).reshape(t * h * w // 4, -1), torch.tensor([[t, h // 2, w // 2]])


def see(model, patches, grid, video):
    """The vectors of an image, or of a video [t, h, w] in patches."""
    tower, grid = model.model.vision_tower, torch.tensor([grid])
    shuffle = tower.pixel_shuffle
    if video:
        tower.pixel_shuffle = lambda x, g, **k: shuffle(*pooled(x, g[0]))
    try:
        x = tower(pixel_values=patches, grid_thw=grid).last_hidden_state
    finally:
        tower.pixel_shuffle = shuffle
    return model.model.perception_emb_norm(model.model.vision_projection(model.model.vision_adapter(x)))


def paint(rows, cols, t=0):
    """The t-th frame that the Go tests paint too, [rows, cols, 3]."""
    y, x, c = torch.meshgrid(torch.arange(rows), torch.arange(cols), torch.arange(3), indexing="ij")
    return ((x * x // 7 + x * y // 5 + 3 * y * c + 40 * c + t * (y + 60)) % 256).to(torch.uint8)


def patches(first, second):
    """MuseGlimmerVideoProcessor.patchify for two frames."""
    x = torch.stack([first, second]).permute(0, 3, 1, 2).float() / 127.5 - 1
    h, w = x.shape[2] // 14, x.shape[3] // 14
    return x.view(2, 3, h, 14, w, 14).permute(2, 4, 0, 1, 3, 5).reshape(h * w, -1)


def affine4(w):
    """int4 with a scale and a least value for every FINE weights."""
    g = w.float().view(w.shape[0], -1, FINE)
    low = g.amin(-1).to(torch.float16)
    scale = ((g.amax(-1) - low.float()) / 15).clamp(min=2.0 ** -24).to(torch.float16)
    q = torch.round((g - low.float()[..., None]) / scale.float()[..., None]).clamp(0, 15)
    value = (q * scale.float()[..., None] + low.float()[..., None]).view(w.shape).to(torch.bfloat16)
    q = q.to(torch.uint8).view(w.shape)
    return {"_packed": q[:, ::2] | q[:, 1::2] << 4, "_scale": scale, "_min": low}, value.float()


def even8(w):
    """int8 with a scale for every FINE weights."""
    g = w.float().view(w.shape[0], -1, FINE)
    scale = (g.abs().amax(-1) / 127).to(torch.float16)
    q = torch.round(g / scale.float()[..., None]).clamp(-128, 127)
    return {"": q.to(torch.int8).view(w.shape), "_scale": scale}, (q * scale.float()[..., None]).view(w.shape).to(torch.bfloat16).float()


def build(seed):
    text = MODELS["muse-int4"]["text"]
    cfg = MuseGlimmerConfig(text_config=dict(COMMON, **text), vision_config=VISION, image_token_id=3, video_token_id=4,
                            out_hidden_size=4 * VISION["hidden_size"], projector_hidden_size=64, projector_hidden_act="gelu")
    cfg._attn_implementation = "eager"
    model = MuseGlimmerForConditionalGeneration(cfg).eval()
    g, stored = torch.Generator().manual_seed(seed), {}
    for key, p in model.state_dict(keep_vars=True).items():
        if not isinstance(p, torch.nn.Parameter):
            continue
        n = torch.randn(p.shape, generator=g)
        if "vision" in key:
            w = (1 + 0.3 * n if "norm" in key or "ln_" in key else n) if p.dim() == 1 and key.endswith("weight") else 0.3 * n if p.dim() == 1 \
                else n if "position" in key else n * (1.5 / p.shape[-1] ** 0.5)
        else:
            w = 1 + 0.3 * n if key.endswith("language_model.norm.weight") else 0.3 * n if p.dim() == 1 else n * (1.5 / p.shape[-1] ** 0.5)
        kind = None
        if p.dim() == 2 and "vision" not in key:
            kind = pack
        elif key.endswith((".q_proj.weight", ".k_proj.weight", ".attn.proj.weight", ".mlp.fc1.weight")) and "tower" in key:
            kind = affine4
        elif key.endswith((".v_proj.weight", ".mlp.fc2.weight")) and "tower" in key:
            kind = even8
        if kind:
            parts, p.data = kind(w)
            stored.update({key + suffix: v.contiguous() for suffix, v in parts.items()})
        else:
            stored[key] = w.to(torch.bfloat16)
            p.data = stored[key].float()
    return cfg, model, stored


SEEN = [("image", 3, 5), ("video", 2, 1), ("image", 1, 2)]  # their rows and columns of tokens


def make(out):
    r = random.Random(1)
    for seed in range(100):
        cfg, model, stored = build(seed)
        vectors, ids = [], [5, 6, 7]
        with torch.no_grad():
            for kind, rows, cols in SEEN:
                side = 56 if kind == "video" else 28
                h, w = rows * side, cols * side
                first, second = paint(h, w), paint(h, w, int(kind == "video"))
                vectors.append(see(model, patches(first, second), [1, h // 14, w // 14], kind == "video"))
                ids += [3 if kind == "image" else 4] * (rows * cols) + [r.randrange(5, 64) for _ in range(3)]
            ids = torch.tensor([ids])
            where = (ids == 3) | (ids == 4)
            embeds = model.model.get_input_embeddings()(torch.where(where, 0, ids))
            embeds[where] = torch.cat(vectors)
            embed = lambda i: model.model.get_input_embeddings()(torch.tensor([[i]]))
            logits, nxt = model(inputs_embeds=embeds, use_cache=False).logits[0], []
            last, gap = logits[-1], 9.0
            for _ in range(12):
                gap = min(gap, (last.topk(2).values[0] - last.topk(2).values[1]).item())
                nxt.append(int(last.argmax()))
                embeds = torch.cat([embeds, embed(nxt[-1])], 1)
                last = model(inputs_embeds=embeds, use_cache=False).logits[0, -1]
        if gap > 1e-2 and not {2, 3, 4} & set(nxt):
            break
    else:
        sys.exit("no usable seed")
    os.makedirs(out, exist_ok=True)
    save_file(stored, os.path.join(out, "model.safetensors"))
    text = {k: v for k, v in cfg.text_config.to_dict().items() if k in MODELS["muse-int4"]["text"] or k in COMMON or k == "model_type"}
    vision = {k: v for k, v in cfg.vision_config.to_dict().items() if k in VISION or k in
              ("patch_size", "patch_temporal", "merge_size", "hidden_act", "rope_parameters", "model_type")}
    conf = {"model_type": "muse_glimmer", "text_config": text, "vision_config": dict(vision, **EXTRA), "image_token_id": 3, "video_token_id": 4,
            "out_hidden_size": cfg.out_hidden_size, "projector_hidden_size": 64, "projector_hidden_act": "gelu",
            "quantization_config": {"quant_method": "fractional_q4", "group_size": GROUP}}
    json.dump(conf, open(os.path.join(out, "config.json"), "w"), indent=1)

    fit, smart_resize = [], reference("models/muse_glimmer/image_processing_muse_glimmer.py", "smart_resize")
    for _ in range(3000):
        h, w = (r.randrange(1, r.choice([60, 700, 5000])) for _ in range(2))
        if r.randrange(3) == 0:
            w = h
        side, most = r.choice([(28, 4096), (28, 300), (56, 256)])
        a, b = smart_resize(h, w, side, most)
        fit.append([h, w, side, most, a // side, b // side])
    shrunk = {}
    for h, w, to_h, to_w in [(100, 90, 56, 28), (37, 60, 56, 84), (28, 200, 28, 56)]:
        im = Image.fromarray(paint(h, w).numpy()).resize((to_w, to_h), Image.LANCZOS)
        shrunk[f"{h} {w} {to_h} {to_w}"] = np.asarray(im).reshape(-1).tolist()
    short = lambda rows: [[float(f"{v:.7g}") for v in row] for row in rows.tolist()]
    json.dump({"made_by": f"tools/muse_vision_fixtures.py, transformers {transformers.__version__}, seed {seed}",
               "ids": ids[0].tolist(), "next": nxt, "seen": SEEN, "logits": short(logits), "vectors": short(torch.cat(vectors)),
               "fit": fit, "resized": shrunk}, open(os.path.join(out, "golden.json"), "w"), separators=(",", ":"))
    v = torch.cat(vectors)
    print(f"seed {seed}, closest choice {gap:.2g}, {len(v)} vectors, max |vector| {v.abs().max():.3g}, max |logit| {logits.abs().max():.3g}, "
          f"cosine of two vectors {torch.cosine_similarity(v[0], v[7], 0):.3g}, size {sum(x.nbytes for x in stored.values())}")


if __name__ == "__main__":
    torch.set_num_threads(4)
    as_1_5()
    make(sys.argv[1])
