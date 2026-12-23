"""Makes testdata/speech: what transformers' own Whisper code gives for made-up sounds, texts and models.

    python speech_fixtures.py CHECKPOINT OUT

CHECKPOINT is a released Whisper's folder, of which only the tokenizer is used, cut to its first 3000 tokens.
"""
import json, math, os, random, sys
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput

src, out = sys.argv[1:3]
torch.set_num_threads(4)
os.makedirs(out, exist_ok=True)
golden = {}

# The control tokens of a small model: 96 words, then these, then the times.
WORDS, END, START, EN, FR, DE, TRANSLATE, TRANSCRIBE, BEFORE, SILENT, NO_TIMES = 96, 96, 97, 98, 99, 100, 101, 102, 104, 105, 106
FIRST, VOCAB = NO_TIMES + 1, NO_TIMES + 1 + 1501
RULES = dict(decoder_start_token_id=START, eos_token_id=END, no_timestamps_token_id=NO_TIMES, prev_sot_token_id=BEFORE, max_length=448,
             max_initial_timestamp_index=50, lang_to_id={"<|en|>": EN, "<|fr|>": FR, "<|de|>": DE},
             task_to_id={"transcribe": TRANSCRIBE, "translate": TRANSLATE}, suppress_tokens=[3, 17, START, TRANSLATE, TRANSCRIBE, 103, BEFORE, SILENT],
             begin_suppress_tokens=[9, END])


def sound(n):
    """Tones that change every second, with some noise."""
    i = np.arange(n)
    pitch = 200 + (i // 16000 * 37 % 23) * 150
    noise = (i * 7919 % 65521) / 65521 - 0.5
    return (0.3 * np.sin(2 * math.pi * pitch * (i % 16000) / 16000) + 0.02 * noise).astype(np.float32)


# The mels, in a few places.
golden["mels"] = []
for mels, n in (80, 16000 * 7 + 123), (128, 16000 * 33 + 77), (128, 90):
    f = WhisperFeatureExtractor(feature_size=mels)(sound(n), sampling_rate=16000, return_tensors="np",
                                                  **(dict(truncation=False, padding="longest") if n > 480000 else {})).input_features[0]
    at = [(m, t) for m in range(0, mels, 9) for t in [0, 1, 50, 99, 100, 101, 333, n // 160 - 1, n // 160, f.shape[1] - 1] if 0 <= t < f.shape[1]]
    golden["mels"].append(dict(mels=mels, samples=n, frames=f.shape[1], at=at, want=[round(float(f[a]), 6) for a in at]))

# The tokenizer.
full = json.load(open(f"{src}/tokenizer.json"))
vocab = {k: v for k, v in full["model"]["vocab"].items() if v < 3000}
merges = [m for m in full["model"]["merges"] if "".join(m if isinstance(m, list) else m.split(" ")) in vocab]
full["model"].update(vocab=vocab, merges=merges)
full.update(added_tokens=[], post_processor=None)
json.dump({"model": {"vocab": vocab}}, open(f"{out}/tokenizer.json", "w"), ensure_ascii=True, separators=(",", ":"))
tok = Tokenizer.from_str(json.dumps(full))
r = random.Random(1)
BITS = ["a", "the", "Hello", "don't", "'S", "'LL", "'ll", "'", "''re", "é", "e\u0301", "\u0301", "漢字", "한국어", "नमस्ते", "١٢", "Ⅷ", "½", "0", "42", "1999", " ", "  ",
        "     ", "\t", "\n", "\r\n", " \n ", "\u00a0", "\u2003", "\u0085", "\u200b", ".", ",", "!!!", "...", "()", "_", "snake_case", "🙂", "<|en|>", "<|0.00|>", "<", "|",
        "\"", " gordi", " 9", " .", "ab" * 30]
texts = ["".join(r.choice(BITS) for _ in range(r.randint(1, 9))) for _ in range(250)]
golden["texts"] = [dict(text=t, ids=tok.encode(t, add_special_tokens=False).ids) for t in texts]

# A model that computes: its weights come from a formula, so they needn't be kept.
def values(shape, seed, scale, add=0.0):
    i = np.arange(math.prod(shape), dtype=np.int64)
    x = ((i * i % 65521 * 31 + i * 7919 + seed) % 65521) / 65521 - 0.5
    return torch.from_numpy((x * scale + add).astype(np.float32).reshape(shape)).half().float()


def config(**more):
    return WhisperConfig(**{**dict(vocab_size=VOCAB, num_mel_bins=80, d_model=128, encoder_layers=2, encoder_attention_heads=2, decoder_layers=2, decoder_attention_heads=2,
        encoder_ffn_dim=192, decoder_ffn_dim=160, max_source_positions=1500, max_target_positions=448, pad_token_id=END, bos_token_id=END, eos_token_id=END,
        decoder_start_token_id=START, suppress_tokens=None, begin_suppress_tokens=None), **more})


small = WhisperForConditionalGeneration(config()).eval()
with torch.no_grad():
    for i, name in enumerate(sorted(k for k in small.state_dict() if k != "proj_out.weight")):
        p = small.state_dict()[name]
        norm = "layer_norm" in name
        p.copy_(values(tuple(p.shape), 1000 * i, 0.5 if norm or p.dim() == 1 else 0.6 if "embed" in name else 0.4, 1.0 if norm and name.endswith("weight") else 0.0))
    feats = torch.from_numpy(WhisperFeatureExtractor(feature_size=80)(sound(16000 * 7 + 123), sampling_rate=16000, return_tensors="np").input_features)
    ids = [BEFORE] + [i * 7 % WORDS for i in range(20)] + [START, EN, TRANSCRIBE, FIRST + 3, 5, 80, FIRST + 700, FIRST + 700, 1]
    logits = small(input_features=feats, decoder_input_ids=torch.tensor([ids])).logits[0]
    golden["model"] = dict(ids=ids, names=sorted(k for k in small.state_dict() if k != "proj_out.weight"),
                           logits={str(i): [round(float(v), 5) for v in logits[i][::13]] for i in (20, 21, 23, 26, 29)})


# The loop over the windows, around a model that only makes up odds, from the window's pitch and all the tokens so far.
def odds(key, ids):
    t = np.arange(VOCAB, dtype=np.int64)
    s, n = int(sum(ids)), len(ids)
    x = ((t * 7919 + key * 104729 + s * 1299709 + n * 32452843) % 1000003) / 1000003 * 8
    x[FIRST:] -= 5 + 0.05 * np.abs(t[FIRST:] - FIRST - (key * 37 % 40 + n * 19 % 1500))
    if (key + s) % 5 == 0:
        x[FIRST:] += 9
    if (key + s) % 23 == 0:
        x[END] += 12
    if ids[-1] == START and key % 4 == 1:
        x[SILENT] += 25
    return x


class Stub(WhisperForConditionalGeneration):
    def forward(self, input_features=None, decoder_input_ids=None, encoder_outputs=None, **_):
        key = int((encoder_outputs or self.model.encoder(input_features))[0][0, 0, 0])
        rows = [odds(key, decoder_input_ids[0, :i + 1].tolist()) for i in range(decoder_input_ids.shape[1])]
        return Seq2SeqLMOutput(logits=torch.from_numpy(np.stack(rows)).float()[None])


class Ear(torch.nn.Module):
    main_input_name = "input_features"

    def __init__(self, was):
        super().__init__()
        self.conv1, self.conv2, self.dtype = was.conv1, was.conv2, torch.float32

    def forward(self, input_features, **_):
        key = int(input_features[0, :, :50].mean(1).argmax())
        return BaseModelOutput(last_hidden_state=torch.full((1, 1500, 128), float(key)))


stub = Stub(config()).eval()
stub.model.encoder = Ear(stub.model.encoder)
for k, v in dict(RULES, return_timestamps=True, is_multilingual=True, pad_token_id=END, use_cache=False).items():
    setattr(stub.generation_config, k, v)
golden["rules"], golden["loops"] = RULES, []
extract = WhisperFeatureExtractor(feature_size=80)
for n, prompt, language in (16000 * 5, None, None), (16000 * 30, None, "fr"), (16000 * 75 + 800, None, None), (16000 * 190 + 31, [5, 6, 7], None), (16000 * 95, list(range(20, 90)) * 5, "de"):
    long = n > 480000
    f = extract(sound(n), sampling_rate=16000, return_tensors="pt", **(dict(truncation=False, padding="longest", return_attention_mask=True) if long else {}))
    kw = dict(attention_mask=f.attention_mask) if long else {}
    if prompt:
        kw.update(prompt_ids=torch.tensor([BEFORE] + prompt), prompt_condition_type="first-segment")
    with torch.no_grad():
        g = stub.generate(f.input_features, return_timestamps=True, return_segments=True, temperature=(0.0,), logprob_threshold=-1.0, no_speech_threshold=0.6,
                          compression_ratio_threshold=2.4, condition_on_prev_tokens=True, language=language, task="transcribe", use_cache=False, **kw)
    golden["loops"].append(dict(samples=n, prompt=prompt or [], language=language or "", segments=[
        dict(start=round(float(s["start"]), 3), end=round(float(s["end"]), 3), ids=s["tokens"].tolist()) for s in g["segments"][0]]))
    print(n, len(golden["loops"][-1]["segments"]), "segments", sum(len(s["ids"]) for s in golden["loops"][-1]["segments"]), "tokens")

json.dump(golden, open(f"{out}/golden.json", "w"), separators=(",", ":"))
