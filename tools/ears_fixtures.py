"""Makes testdata/ears.json: what transformers' Whisper blocks give when they hear as MiniCPM-o 5.5 has them hear, a second at a time and
never ahead, for a made-up sound and a small model whose weights come from a formula.

    python ears_fixtures.py OUT.json
    python ears_fixtures.py CHECKPOINT SOUND.wav OUT.f32     the real ears: all the vectors of a sound
"""
import json, math, sys, wave
import numpy as np
import torch
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

torch.set_num_threads(6)


def tones(n):
    """The sound of tools/speech_fixtures.py."""
    i = np.arange(n)
    pitch = 200 + (i // 16000 * 37 % 23) * 150
    noise = (i * 7919 % 65521) / 65521 - 0.5
    return (0.3 * np.sin(2 * math.pi * pitch * (i % 16000) / 16000) + 0.02 * noise).astype(np.float32)


def values(shape, seed, scale, add=0.0):
    i = np.arange(math.prod(shape), dtype=np.int64)
    x = ((i * i % 65521 * 31 + i * 7919 + seed) % 65521) / 65521 - 0.5
    return torch.from_numpy((x * scale + add).astype(np.float32).reshape(shape)).half().float()


def hear(config, get, sound):
    config._attn_implementation = "eager"
    apm = WhisperEncoder(config).eval()
    apm.load_state_dict({k: get("apm." + k) for k in apm.state_dict()})
    first, second = [(get(f"audio_projection_layer.linear{i}.weight"), get(f"audio_projection_layer.linear{i}.bias")) for i in (1, 2)]
    extract, vectors = WhisperFeatureExtractor(feature_size=80), []
    for at in range(0, len(sound), 480000):
        f = extract(sound[at:at + 480000], sampling_rate=16000, return_tensors="pt", return_attention_mask=True, padding="max_length")
        x = f.input_features[:, :, :int(f.attention_mask.sum())]
        x = torch.nn.functional.gelu(apm.conv2(torch.nn.functional.gelu(apm.conv1(x)))).transpose(1, 2)
        n = x.shape[1]
        x = x + apm.embed_positions.weight[:n]
        row, col = torch.arange(n)[:, None], torch.arange(n)[None]
        mask = torch.zeros(n, n).masked_fill(col >= (row // 50 + 1) * 50, float("-inf"))[None, None]
        for layer in apm.layers:
            x = layer(x, mask)
            x = x[0] if isinstance(x, tuple) else x
        x = torch.nn.functional.linear(torch.relu(torch.nn.functional.linear(apm.layer_norm(x), *first)), *second)
        vectors.append(torch.nn.functional.avg_pool1d(x.transpose(1, 2), 5, 5)[0].T)
    return torch.cat(vectors)


with torch.no_grad():
    if len(sys.argv) == 4:
        from safetensors import safe_open
        src = sys.argv[1]
        where = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
        get = lambda k: safe_open(f"{src}/{where[k]}", "pt").get_tensor(k).float()
        config = json.load(open(f"{src}/config.json"))["audio_config"]
        config.pop("_name_or_path", None)
        w = wave.open(sys.argv[2])
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        sound = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        y = hear(WhisperConfig(**config), get, sound)
        y.numpy().astype(np.float32).tofile(sys.argv[3])
        print(tuple(y.shape), "vectors, up to", float(y.abs().max()))
        sys.exit()

    HIDDEN, OUT = 128, 48
    config = WhisperConfig(num_mel_bins=80, d_model=HIDDEN, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=192, max_source_positions=1500)
    shapes = {"apm." + k: tuple(v.shape) for k, v in WhisperEncoder(config).state_dict().items()}
    for i, width in (1, HIDDEN), (2, OUT):
        shapes.update({f"audio_projection_layer.linear{i}.weight": (OUT, width), f"audio_projection_layer.linear{i}.bias": (OUT,)})
    names, weights = sorted(shapes), {}
    for i, name in enumerate(names):
        norm, flat = "layer_norm" in name, len(shapes[name]) == 1
        weights[name] = values(shapes[name], 1000 * i, 0.5 if norm or flat else 0.6 if "embed" in name else 0.4, 1.0 if norm and name.endswith("weight") else 0.0)
    golden = dict(names=names, shapes=[shapes[n] for n in names], sounds=[])
    for n in 16000 * 7 + 123, 16000 * 33 + 5000, 1700:
        y = hear(config, weights.get, tones(n))
        at = sorted({t for t in (0, 1, 9, 10, 11, 47, 69, len(y) // 2, 299, 300, 301, len(y) - 1) if t < len(y)})
        golden["sounds"].append(dict(samples=n, tokens=len(y), at=at, want=[[round(float(v), 5) for v in y[t][::3]] for t in at]))
        print(n, len(y), float(y.abs().max()))
    json.dump(golden, open(sys.argv[1], "w"), separators=(",", ":"))
