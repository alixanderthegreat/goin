"""Makes testdata/: small random Qwen4 models and the logits transformers' own Qwen4 code gives for them. The one called plain
is a Qwen3.5 MoE model, stored as MiniCPM-o 5.5 stores its language half.

    python fixtures.py OUT [NAME...]

Seeds whose expert or block choices are close to a tie are skipped, so any correct engine picks the same ones.
"""
import ast, json, math, os, sys
import torch
import transformers
from transformers import Qwen4MoeTextConfig, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref

torch.set_num_threads(2)
MARGIN = 1e-3

BASE = dict(
    max_position_embeddings=4096, rms_norm_eps=1e-6, hidden_act="silu", output_gate_type="sigmoid",
    linear_conv_kernel_dim=4, ple_conv_kernel_size=4, make_ngram_vocab_size_divisible_by=16,
    indexer_kv_heads=1, attention_bias=False, tie_word_embeddings=False,
)
MODELS = {
    # Blocks fill and overflow the budget many times; the end token sits inside the prompt.
    "sparse": dict(length=72, eos_at=(9, 30, 31), dtype=torch.float32, config=dict(
        vocab_size=96, hidden_size=48, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_key_head_dim=8, linear_value_head_dim=12, linear_num_key_heads=2,
        linear_num_value_heads=4, moe_intermediate_size=40, shared_expert_intermediate_size=56,
        num_experts=8, num_experts_per_tok=3, hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=32,
        ngram_size=3, heads_per_ngram=4, ngram_vocab_size_base=101, split_ngram_parts=3, seed=7,
        indexer_n_heads=4, indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4, eos_token_id=95,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5),
        layer_types=["linear_attention"] * 3 + ["indexed_attention"])),
    # Every size differs from the first model's, the weights are bf16, and attention comes early.
    "shapes": dict(length=40, eos_at=(0, 17), dtype=torch.bfloat16, config=dict(
        vocab_size=130, hidden_size=40, num_hidden_layers=5, num_attention_heads=6, num_key_value_heads=3,
        head_dim=24, linear_key_head_dim=16, linear_value_head_dim=8, linear_num_key_heads=3,
        linear_num_value_heads=6, moe_intermediate_size=24, shared_expert_intermediate_size=32,
        num_experts=12, num_experts_per_tok=4, hc_count=3, hc_lowrank=20, ple_layer_ids=[3], ple_embed_dim=48,
        ngram_size=4, heads_per_ngram=2, ngram_vocab_size_base=53, split_ngram_parts=2, seed=1234,
        indexer_n_heads=3, indexer_head_dim=20, indexer_budget=6, indexer_compress_ratio=2, eos_token_id=3,
        rope_parameters=dict(rope_type="default", rope_theta=500000.0, partial_rotary_factor=0.25),
        layer_types=["linear_attention", "indexed_attention", "linear_attention", "linear_attention",
                     "indexed_attention"])),
}

# With larger weights, the reference's two ways to compute linear attention differ by more than the test allows.
PLAIN = dict(size=0.6, length=72, eos_at=(9, 30), dtype=torch.bfloat16, config=dict(
    max_position_embeddings=4096, rms_norm_eps=1e-6, hidden_act="silu", linear_conv_kernel_dim=4, attention_bias=False,
    tie_word_embeddings=False, vocab_size=96, hidden_size=48, num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2,
    head_dim=16, linear_key_head_dim=8, linear_value_head_dim=12, linear_num_key_heads=2, linear_num_value_heads=4,
    moe_intermediate_size=40, shared_expert_intermediate_size=56, num_experts=8, num_experts_per_tok=3, eos_token_id=95,
    rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5, mrope_section=[2, 1, 1],
                         mrope_interleaved=True),
    layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"]))

closest = [float("inf")]


def gap(scores, k):
    """How far the k-th best is from the next, over every row that has both."""
    if scores.shape[-1] <= k:
        return
    top = scores.float().topk(k + 1, dim=-1).values
    a, b = top[..., k - 1], top[..., k]
    real = torch.isfinite(a) & torch.isfinite(b)
    if real.any():
        closest[0] = min(closest[0], (a - b)[real].min().item())


def watch():
    pick = ref.select_topk_indices

    def select(scores, budget, *a, **kw):
        gap(scores, min(budget, scores.shape[-1]))
        return pick(scores, budget, *a, **kw)

    ref.select_topk_indices = select


def randomize(model, seed, size=1.5):
    g = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        n = torch.randn(p.shape, generator=g)
        if name.endswith("A_log"):
            p.data = torch.log(0.01 + 15.99 * torch.rand(p.shape, generator=g))
        elif name.endswith("dt_bias"):
            p.data = -3 + n
        elif p.dim() == 1:  # norms, around the 0 that means a scale of 1
            p.data = 0.3 * n
        elif "conv1d" in name or "embed" in name:
            p.data = 0.5 * n
        else:
            p.data = n * (size / p.shape[-1] ** 0.5)
        if name.endswith("linear_attn.norm.weight"):  # a plain scale
            p.data = 1 + 0.3 * n


def make(name, spec, out, config=lambda **k: Qwen4MoeTextConfig(**BASE, **k), kind=Qwen4MoeForCausalLM):
    for seed in range(200):
        closest[0] = float("inf")
        cfg = config(**spec["config"])
        cfg._attn_implementation = "eager"
        model = kind(cfg).eval()
        randomize(model, seed, spec.get("size", 1.5))
        for p in model.parameters():  # not .to(dtype): that also rounds the rotary table, which no file stores
            p.data = p.data.to(spec["dtype"]).float()
        for layer in model.model.layers:
            layer.mlp.gate.register_forward_pre_hook(
                lambda m, a, k=cfg.num_experts_per_tok: gap(a[0].reshape(-1, a[0].shape[-1]) @ m.weight.T, k))
        g = torch.Generator().manual_seed(1000 + seed)
        ids = torch.randint(0, cfg.vocab_size, (1, spec["length"]), generator=g)
        for i in spec["eos_at"]:
            ids[0, i] = cfg.eos_token_id
        with torch.no_grad():
            logits = model(ids, use_cache=False).logits[0]
            cache, steps, nxt = None, [], []
            for i in range(spec["length"]):  # the same tokens one at a time, through the reference's cache
                r = model(ids[:, i : i + 1], cache=cache, use_cache=True)
                cache = r.cache
                steps.append(r.logits[0, -1])
            drift = (torch.stack(steps) - logits).abs().max().item()
            last = steps[-1]
            for _ in range(12):
                nxt.append(int(last.argmax()))
                r = model(torch.tensor([[nxt[-1]]]), cache=cache, use_cache=True)
                cache, last = r.cache, r.logits[0, -1]
        if closest[0] > MARGIN and drift < 2e-5:
            break
        print(f"{name}: seed {seed} skipped, closest choice {closest[0]:.2g}, step/whole differ by {drift:.2g}")
    else:
        sys.exit(f"{name}: no usable seed")
    d = os.path.join(out, name)
    model.to(spec["dtype"]).save_pretrained(d)
    for extra in ("generation_config.json",):
        if os.path.exists(os.path.join(d, extra)):
            os.remove(os.path.join(d, extra))
    with open(os.path.join(d, "golden.json"), "w") as f:
        json.dump({"made_by": f"tools/fixtures.py, transformers {transformers.__version__}, seed {seed}",
                   "ids": ids[0].tolist(), "next": nxt,
                   "logits": [[float(f"{v:.8g}") for v in row] for row in logits.tolist()]}, f)
    print(f"{name}: seed {seed}, closest choice {closest[0]:.2g}, step/whole differ by {drift:.2g}, "
          f"max |logit| {logits.abs().max():.3g}, {len(set(logits.argmax(-1).tolist()))} different picks")


def make_plain(out):
    """The model as transformers saves it, then under MiniCPM-o's names: its config.json is flat, with parts goin leaves alone."""
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
    make("plain", PLAIN, out, Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM)
    d = os.path.join(out, "plain")
    config = json.load(open(f"{d}/config.json"))
    config.update(model_type="minicpmo", text_model_type=config["model_type"], architectures=["MiniCPMO"],
                  vision_config=dict(model_type="minicpmv4_7_vision", hidden_size=8), audio_config=dict(model_type="whisper"))
    json.dump(config, open(f"{d}/config.json", "w"), indent=2, sort_keys=True)
    weights = {"llm." + k: v for k, v in load_file(f"{d}/model.safetensors").items()}
    weights["vpm.post_layernorm.weight"] = torch.zeros(8, dtype=torch.bfloat16)
    save_file(weights, f"{d}/model.safetensors")


PICTURES = [(2, 3), (4, 1)]  # rows and columns of tokens, each 32 pixels a side


def paint(rows, cols):
    """The picture that the Go test paints too, [rows, cols, 3]."""
    y, x, c = torch.meshgrid(torch.arange(rows), torch.arange(cols), torch.arange(3), indexing="ij")
    return ((x * x // 7 + x * y // 5 + 3 * y * c + 40 * c) % 256).to(torch.uint8)


def patches(rgb):
    """Qwen2VLImageProcessor.patchify's order, before the values are scaled to -1..1."""
    h, w = rgb.shape[0] // 16, rgb.shape[1] // 16
    x = rgb.permute(2, 0, 1).reshape(3, h // 2, 2, 16, w // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
    return x.unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(h * w, 3 * 2 * 16 * 16)


def make_pictures(out):
    """A model that sees two pictures: the tower's vectors for them, and the text model's logits around them."""
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
    text = dict(BASE, **MODELS["sparse"]["config"])
    text["rope_parameters"] = dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=1.0,
                                   mrope_section=[3, 3, 2], mrope_interleaved=True)
    vision = dict(depth=2, hidden_size=144, intermediate_size=100, num_heads=2, num_position_embeddings=25,
                  out_hidden_size=48, patch_size=16, temporal_patch_size=2, spatial_merge_size=2)
    pad = 90
    pixels = torch.cat([patches(paint(32 * r, 32 * c)) for r, c in PICTURES])
    values = (pixels.float() - 127.5) / 127.5
    grids = torch.tensor([[1, 2 * r, 2 * c] for r, c in PICTURES])
    for seed in range(200):
        closest[0] = float("inf")
        cfg = Qwen4MoeConfig(text_config=text, vision_config=vision, image_token_id=pad, video_token_id=91,
                             vision_start_token_id=92, vision_end_token_id=93)
        cfg._attn_implementation = "eager"
        model = Qwen4MoeForConditionalGeneration(cfg).eval()
        randomize(model, seed)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16).float()
        for layer in model.model.language_model.layers:
            layer.mlp.gate.register_forward_pre_hook(
                lambda m, a: gap(a[0].reshape(-1, a[0].shape[-1]) @ m.weight.T, text["num_experts_per_tok"]))
        g = torch.Generator().manual_seed(1000 + seed)
        ids = torch.randint(0, pad, (56,), generator=g).tolist()
        ids[9], ids[33] = 95, 95
        for at, (r, c) in ((23, PICTURES[1]), (5, PICTURES[0])):  # one starts, and one ends, inside a block
            ids[at:at] = [92] + [pad] * (r * c) + [93]

        def run(ids):
            t = torch.tensor([ids])
            return model(input_ids=t, pixel_values=values, image_grid_thw=grids, mm_token_type_ids=(t == pad).int(),
                         use_cache=False).logits[0]

        with torch.no_grad():
            vectors = model.model.visual(values, grid_thw=grids).pooler_output
            logits, nxt, now = run(ids), [], list(ids)
            last = logits[-1]
            for _ in range(12):
                nxt.append(int(last.argmax()))
                now.append(nxt[-1])
                last = run(now)[-1]
        if closest[0] > MARGIN and pad not in nxt:
            break
        print(f"pictures: seed {seed} skipped, closest choice {closest[0]:.2g}")
    else:
        sys.exit("pictures: no usable seed")
    d = os.path.join(out, "pictures")
    model.to(torch.bfloat16).save_pretrained(d)
    if os.path.exists(os.path.join(d, "generation_config.json")):
        os.remove(os.path.join(d, "generation_config.json"))
    # The file it is in needs torchvision, which nothing here does.
    source = open(os.path.join(transformers.__path__[0], "models/qwen2_vl/image_processing_qwen2_vl.py")).read()
    keep = [x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == "smart_resize"]
    names = {"math": math}
    exec(compile(ast.Module(keep, []), "smart_resize", "exec"), names)
    smart_resize = names["smart_resize"]
    sizes = [(h, w) for h in (1, 15, 16, 48, 80, 300, 1080, 2160, 4000) for w in (1, 17, 100, 256, 720, 1920, 3840, 9000)
             if max(h, w) <= 200 * min(h, w)]
    shrunk = {}
    for (h, w), (to_h, to_w) in {(50, 37): (64, 32), (150, 211): (32, 64), (40, 64): (96, 64), (33, 90): (33, 32)}.items():
        x = torch.nn.functional.interpolate(paint(h, w).permute(2, 0, 1)[None], (to_h, to_w), mode="bicubic", antialias=True)
        shrunk[f"{h} {w} {to_h} {to_w}"] = x[0].permute(1, 2, 0).flatten().tolist()
    short = lambda rows: [[float(f"{v:.8g}") for v in row] for row in rows.tolist()]
    with open(os.path.join(d, "golden.json"), "w") as f:
        json.dump({"made_by": f"tools/fixtures.py, transformers {transformers.__version__}, seed {seed}",
                   "ids": ids, "next": nxt, "logits": short(logits), "vectors": short(vectors),
                   "pictures": PICTURES, "patches": patches(paint(32 * 4, 32)).tolist(),
                   "fit": [[h, w, *smart_resize(h, w, 32, 1 << 16, most), most] for h, w in sizes for most in (1 << 18, 1 << 21)],
                   "resized": shrunk}, f)
    print(f"pictures: seed {seed}, closest choice {closest[0]:.2g}, max |logit| {logits.abs().max():.3g}, "
          f"max |vector| {vectors.abs().max():.3g}, {len(set(logits.argmax(-1).tolist()))} different picks")



FRAMES, SIZE, IMAGE = 3, (2, 3), (4, 1)  # a video of three frames, and an image after it


def paint_frame(rows, cols, t):
    """The t-th frame of the video that the Go test paints too."""
    y = torch.arange(rows)[:, None, None]
    return ((paint(rows, cols).int() + t * (y + 60)) % 256).to(torch.uint8)


def video_patches(frames):
    """Qwen3VLVideoProcessor.patchify, for frames [n, rows, cols, 3] of an even number."""
    n, h, w = frames.shape[0], frames.shape[1] // 16, frames.shape[2] // 16
    x = frames.permute(0, 3, 1, 2).reshape(n // 2, 2, 3, h // 2, 2, 16, w // 2, 2, 16)
    return x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(n // 2 * h * w, 3 * 2 * 16 * 16)


def reference(path, name):
    """A function out of a file of transformers that needs torchvision to be imported."""
    source = open(os.path.join(transformers.__path__[0], path)).read()
    keep = [x for x in ast.walk(ast.parse(source)) if isinstance(x, ast.FunctionDef) and x.name == name]
    for x in keep:  # their types may be of what isn't here
        x.returns, x.decorator_list = None, []
        for a in x.args.args:
            a.annotation = None
    names = {"math": math}
    exec(compile(ast.Module(keep[:1], []), name, "exec"), names)
    return names[name]


def make_video(out):
    """The model of make_pictures sees a video, and then an image."""
    from transformers import Qwen4MoeForConditionalGeneration
    model = Qwen4MoeForConditionalGeneration.from_pretrained(os.path.join(out, "pictures"), dtype=torch.float32,
                                                             attn_implementation="eager").eval()
    text = model.config.text_config
    for layer in model.model.language_model.layers:
        layer.mlp.gate.register_forward_pre_hook(
            lambda m, a: gap(a[0].reshape(-1, a[0].shape[-1]) @ m.weight.T, text.num_experts_per_tok))
    frames = [paint_frame(32 * SIZE[0], 32 * SIZE[1], t) for t in range(FRAMES)]
    scale = lambda x: (x.float() - 127.5) / 127.5
    clip = video_patches(torch.stack(frames + frames[-1:]))
    image = patches(paint(32 * IMAGE[0], 32 * IMAGE[1]))
    clip_grid = torch.tensor([[(FRAMES + 1) // 2, 2 * SIZE[0], 2 * SIZE[1]]])
    image_grid = torch.tensor([[1, 2 * IMAGE[0], 2 * IMAGE[1]]])
    for seed in range(200):
        closest[0] = float("inf")
        g = torch.Generator().manual_seed(2000 + seed)
        ids = torch.randint(0, 90, (60,), generator=g).tolist()
        ids[9], ids[33] = 95, 95
        one = [92] + [91] * (SIZE[0] * SIZE[1]) + [93]
        for at, put in ((40, [92] + [90] * (IMAGE[0] * IMAGE[1]) + [93]), (23, one + [93]), (17, one), (14, [92])):
            ids[at:at] = put

        def run(ids):
            t = torch.tensor([ids])
            return model(input_ids=t, pixel_values=scale(image), image_grid_thw=image_grid, pixel_values_videos=scale(clip),
                         video_grid_thw=clip_grid, mm_token_type_ids=(t == 90).int() + 2 * (t == 91).int(),
                         use_cache=False).logits[0]

        with torch.no_grad():
            see = lambda x, grid: model.model.visual(scale(x), grid_thw=grid).pooler_output
            vectors = torch.cat([see(clip, clip_grid), see(image, image_grid)])
            logits, nxt, now = run(ids), [], list(ids)
            last = logits[-1]
            for _ in range(12):
                nxt.append(int(last.argmax()))
                now.append(nxt[-1])
                if nxt[-1] in (90, 91):  # one more of these than there are vectors
                    break
                last = run(now)[-1]
        if closest[0] > MARGIN and not {90, 91} & set(nxt):
            break
        print(f"video: seed {seed} skipped, closest choice {closest[0]:.2g}")
    else:
        sys.exit("video: no usable seed")
    fit = reference("models/qwen3_vl/video_processing_qwen3_vl.py", "smart_resize")
    times = reference("models/qwen3_vl/processing_qwen3_vl.py", "_calculate_timestamps")
    midpoint = type("", (), {"video_processor": type("", (), {"timestamp_anchor": "midpoint"})})
    sizes = [(n, h, w) for n in (2, 3, 8, 61, 768) for h in (1, 20, 48, 300, 720, 1080) for w in (17, 100, 640, 1920, 3840)
             if max(h, w) <= 200 * min(h, w)]
    short = lambda rows: [[float(f"{v:.8g}") for v in row] for row in rows.tolist()]
    d = os.path.join(out, "video")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "golden.json"), "w") as f:
        json.dump({"made_by": f"tools/fixtures.py, transformers {transformers.__version__}, seed {seed}",
                   "ids": ids, "next": nxt, "logits": short(logits), "vectors": short(vectors), "patches": clip.tolist(),
                   "fit": [[*x, *fit(*x, temporal_factor=2, factor=32, min_pixels=4096, max_pixels=25165824)] for x in sizes],
                   "times": [{"frames": n, "fps": fps, "text": [f"<{t:.1f} seconds>" for t in times(midpoint, list(range(n)), fps)]}
                             for n, fps in ((2, 2), (3, 2), (7, 0.3), (10, 24), (9, 29.97), (40, 10))]}, f)
    print(f"video: seed {seed}, closest choice {closest[0]:.2g}, max |logit| {logits.abs().max():.3g}, "
          f"max |vector| {vectors.abs().max():.3g}, {len(set(logits.argmax(-1).tolist()))} different picks")


watch()
makers = {name: lambda out, name=name, spec=spec: make(name, spec, out) for name, spec in MODELS.items()}
makers.update(plain=make_plain, pictures=make_pictures, video=make_video)
for name in sys.argv[2:] or makers:
    makers[name](sys.argv[1])
