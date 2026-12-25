"""What the reference makes of two pictures with the real tower, for TestMuseTowerReal.

    python muse_vision_check.py CHECKPOINT OUT

It needs about 10 GB and a minute. OUT gets the vectors of an image and of two frames of a video, as f32.
"""
import glob, json, sys
import torch
from safetensors import safe_open
from transformers import MuseGlimmerConfig
from transformers.models.muse_glimmer import modeling_muse_glimmer as code
from muse_vision_fixtures import FINE, as_1_5, paint, patches, see

src, out = sys.argv[1:3]
SEEN = [("image", 12, 20), ("video", 5, 7)]  # as in the test


def value(get, name):
    if name + "_packed" in names:
        p = get(name + "_packed")
        q = torch.stack([p & 15, p >> 4], -1).view(p.shape[0], -1)
        low = get(name + "_min").float()
    elif name + "_scale" in names:
        q, low = get(name), 0
    else:
        return get(name).float()
    group = lambda x: x.repeat_interleave(FINE, 1) if torch.is_tensor(x) else x
    return (q.float() * group(get(name + "_scale").float()) + group(low)).to(torch.bfloat16).float()


names = {}
for path in glob.glob(src + "/*.safetensors"):
    f = safe_open(path, "pt")
    names.update({k: f for k in f.keys() if "vision" in k})
get = lambda name: names[name].get_tensor(name)
cfg = MuseGlimmerConfig(**{k: v for k, v in json.load(open(src + "/config.json")).items() if k != "quantization_config"})
cfg.vision_config._attn_implementation = "sdpa"
as_1_5()


class Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = code.MuseGlimmerVisionModel._from_config(cfg.vision_config)
        self.vision_adapter = code.MuseGlimmerVisionAdapter(cfg)
        self.vision_projection = torch.nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False)
        self.perception_emb_norm = code.MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)


class Outer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Inner()


with torch.device("meta"):
    m = Outer()
rotary = code.MuseGlimmerVisionRotaryEmbedding(cfg.vision_config)
state = {k: value(get, k) for k, _ in m.named_parameters()}
assert {k.split(".weight")[0].split(".bias")[0] for k in names} == {k.rsplit(".", 1)[0] for k in state}
m.load_state_dict(state, assign=True)
m.model.vision_tower.rotary_emb = rotary
m.eval()
with torch.no_grad(), open(out, "wb") as f:
    for kind, rows, cols in SEEN:
        side = 56 if kind == "video" else 28
        h, w = rows * side, cols * side
        v = see(m, patches(paint(h, w), paint(h, w, int(kind == "video"))), [1, h // 14, w // 14], kind == "video")
        f.write(v.contiguous().numpy().tobytes())
        print(kind, tuple(v.shape), "max", v.abs().max().item(), "cosine of the first two", torch.cosine_similarity(v[0], v[1], 0).item())
