"""Makes testdata/scenes.json: how MiniCPM-o 5.5 slices pictures, where it puts their tokens, and what transformers' tower gives for made-up
pictures and a small model whose weights come from a formula.

    python omni_eyes_fixtures.py CHECKPOINT OUT.json
    python omni_eyes_fixtures.py CHECKPOINT PICTURE.png OUT.f32     the real eyes: all the vectors of a picture

It runs processing_minicpmo.py and mrope_canvas.py of the checkpoint: do that where there is no network.
"""
import importlib, json, math, os, sys, tempfile, zlib
import numpy as np
import torch
from PIL import Image
from transformers.models.minicpmv4_7.configuration_minicpmv4_7 import MiniCPMV4_7Config
from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import MiniCPMV4_7Merger, MiniCPMV4_7VisionModel
from transformers.vision_utils import get_vision_nearest_position_ids

torch.set_num_threads(6)
src = sys.argv[1]
home = tempfile.mkdtemp()
os.symlink(os.path.abspath(src), f"{home}/makers")
sys.path.append(home)
cut = importlib.import_module("makers.processing_minicpmo").MiniCPMVImageProcessor(version=5.5)
canvas = importlib.import_module("makers.mrope_canvas")
OPEN, SHUT, SLICE, UNSLICE, LINE, VIEW, TEXT = 1, 2, 3, 4, 5, 6, 7
IDS = dict(im_start_id=OPEN, im_end_id=SHUT, slice_start_id=SLICE, slice_end_id=UNSLICE, newline_id=LINE)


def crc(numbers):
    return zlib.crc32(" ".join(str(int(x)) for x in numbers).encode())


def tokens(size, most=9):
    """A picture's tokens, and the patches on the sides of its views."""
    whole = cut.find_best_resize(size, 448, 14, allow_upscale=True)
    grid = cut.get_sliced_grid(size, most)
    ids, sides = [], []
    if grid:
        whole = cut.find_best_resize(size, 448, 14)
        w, h = cut.get_refine_size(size, grid, 448, 14, allow_upscale=True)
        one = w // grid[0], h // grid[1]
        ids = [SLICE] + [VIEW] * (one[0] * one[1] // 56**2) + [UNSLICE]
        ids = ((ids * grid[0] + [LINE]) * grid[1])[:-1]
        sides = [(one[1] // 14, one[0] // 14)] * (grid[0] * grid[1])
    return [OPEN] + [VIEW] * (whole[0] * whole[1] // 56**2) + [SHUT] + ids, [(whole[1] // 14, whole[0] // 14)] + sides


def places(ids, sides):
    x = torch.tensor(ids)
    bounds = torch.stack([torch.where((x == OPEN) | (x == SLICE))[0] + 1, torch.where((x == SHUT) | (x == UNSLICE))[0]], 1)
    return canvas._compute_canvas_single(x, torch.arange(len(ids)), bounds, torch.tensor(sides), IDS)


def values(shape, seed, scale, add=0.0):
    i = np.arange(math.prod(shape), dtype=np.int64)
    x = ((i * i % 65521 * 31 + i * 7919 + seed) % 65521) / 65521 - 0.5
    return torch.from_numpy((x * scale + add).astype(np.float32).reshape(shape)).half().float()


def drawing(w, h):
    y, x = np.mgrid[:h, :w]
    return Image.fromarray(np.stack([(x * 3 + y) % 256, (x * y // 7) % 256, 255 * ((x // 20 + y // 30) % 2)], 2).astype(np.uint8))


def see(config, get, image):
    vpm, merger = MiniCPMV4_7VisionModel(config.vision_config).eval(), MiniCPMV4_7Merger(config).eval()
    for model, at in (vpm, "vpm."), (merger, "resampler."):
        model.load_state_dict({k: get(at + k) for k in model.state_dict()})
    x, out = cut.preprocess(image), []
    for pixels, size in zip(x["pixel_values"][0], x["tgt_sizes"][0]):
        size = torch.tensor(np.array(size))[None]
        y = vpm(torch.tensor(np.array(pixels))[None], target_sizes=size).last_hidden_state
        out += merger(y, size // 2)
    return torch.cat(out)


with torch.no_grad():
    if len(sys.argv) == 4:
        from safetensors import safe_open
        where = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
        get = lambda k: safe_open(f"{src}/{where[k]}", "pt").get_tensor(k).float()
        config = MiniCPMV4_7Config(vision_config=json.load(open(f"{src}/config.json"))["vision_config"], text_config={"model_type": "qwen3_5_text", "hidden_size": 2048})
        y = see(config, get, Image.open(sys.argv[2]).convert("RGB"))
        y.numpy().astype(np.float32).tofile(sys.argv[3])
        print(tuple(y.shape), "vectors, up to", float(y.abs().max()))
        sys.exit()

    golden = dict(sizes=[], frames=[], nearest=[])
    r = np.random.RandomState(1)
    for _ in range(300):
        area, shape = 10 ** r.uniform(3, 7), 2 ** r.normal(0, 1.5)
        size = max(int(math.sqrt(area * shape)), 1), max(int(math.sqrt(area / shape)), 1)
        if max(size) > 200 * min(size):
            continue
        ids, sides = tokens(size)
        at = places([TEXT] * 5 + ids + [TEXT] * 3, sides)
        golden["sizes"].append([*size, len(ids), *sides[0], *sides[-1], len(sides), int(at[0, -1]), crc(at.flatten())])
    # Three frames of a video, on a line each.
    for size in (1280, 720), (720, 1280), (100, 100):
        ids, sides = tokens(size, 1)
        at = places([TEXT] * 5 + (ids + [LINE]) * 3 + [TEXT], sides * 3)
        golden["frames"].append([*size, crc(at.flatten())])
    golden["nearest"] = [crc(get_vision_nearest_position_ids(torch.tensor([[1, n]]), 70)) for n in range(4, 456, 4)]

    config = MiniCPMV4_7Config(vision_config=dict(hidden_size=144, intermediate_size=208, num_hidden_layers=3, num_attention_heads=2, patch_size=14, image_size=980,
                                                  insert_layer_id=1), insert_layer_id=1, text_config={"model_type": "qwen3_5_text", "hidden_size": 48})
    assert config.vision_config.insert_layer_id == 1
    shapes = {"vpm." + k: tuple(v.shape) for k, v in MiniCPMV4_7VisionModel(config.vision_config).state_dict().items()}
    shapes.update({"resampler." + k: tuple(v.shape) for k, v in MiniCPMV4_7Merger(config).state_dict().items()})
    names, weights = sorted(shapes), {}
    for i, name in enumerate(names):
        norm, flat = "layer_norm" in name, len(shapes[name]) == 1
        weights[name] = values(shapes[name], 1000 * i, 0.5 if norm or flat else 0.6 if "embed" in name else 0.4, 1.0 if norm and name.endswith("weight") else 0.0)
    golden.update(names=names, shapes=[shapes[n] for n in names], pictures=[])
    for w, h in (300, 200), (90, 1000), (900, 700):
        y = see(config, weights.get, drawing(w, h))
        at = sorted({t for t in (0, 1, 9, 47, 63, 64, 65, len(y) // 2, len(y) - 1) if t < len(y)})
        golden["pictures"].append(dict(w=w, h=h, tokens=len(y), at=at, want=[[round(float(v), 4) for v in y[t][::4]] for t in at]))
        print(w, h, len(y), float(y.abs().max()))
    json.dump(golden, open(sys.argv[2], "w"), separators=(",", ":"))
