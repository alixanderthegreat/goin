"""Makes what goin speaks with out of MiniCPM-o 5.5's token2wav folder: sound.safetensors, with the flow, the vocoder and a voice.

    python sound_pack.py CHECKPOINT VOICE.wav OUT.safetensors
    python sound_pack.py CHECKPOINT VOICES_DIR OUT_DIR              only a voice for each of the folder's WAV files, for the model's folder voices
    python sound_pack.py CHECKPOINT VOICE.wav SPEECH.wav OUT_DIR     a reference for the tests: the tokens of a recording, said by the voice

It runs the makers' stepaudio2 and s3tokenizer (minicpmo-utils): do that where there is no network.
"""
import os, sys, time
import librosa
import numpy as np
import torch
from safetensors.torch import save_file
from stepaudio2.token2wav import Token2wav

torch.manual_seed(1)
torch.set_num_threads(8)
t = Token2wav(sys.argv[1] + "/assets/token2wav_causal_vocoder", device="cpu")


def voice(path):
    tokens, _, speaker, mels, _ = t._prepare_prompt(path)
    print(path, tokens.shape[1], "tokens,", mels.shape[1], "frames")
    heard = torch.from_numpy(librosa.load(path, sr=16000, mono=True)[0].copy())  # what the model hears of the voice in a live talk
    return {"voice.tokens": tokens[:1].float().contiguous(), "voice.mels": mels[0].clone().contiguous(), "voice.speaker": speaker[:1].clone().contiguous(), "voice.samples": heard}


if os.path.isdir(sys.argv[2]):
    for name in sorted(os.listdir(sys.argv[2])):
        if name.endswith(".wav"):
            save_file(voice(f"{sys.argv[2]}/{name}"), f"{sys.argv[3]}/{name[:-4]}.safetensors")
    sys.exit()

tokens, _, speaker, mels, _ = t._prepare_prompt(sys.argv[2])
print("the voice:", tokens.shape[1], "tokens,", mels.shape[1], "frames")

if len(sys.argv) == 4:
    out = {}
    for part, model in ("flow.", t.flow), ("vocoder.", t.hift):
        for k, v in model.state_dict().items():
            out[part + k] = v.detach().clone().float().contiguous()
    # A matrix with a length for every row is stored as their product.
    for k in [k for k in out if k.endswith("parametrizations.weight.original0")]:
        g, v = out.pop(k), out.pop(k[:-1] + "1")
        out[k.replace("parametrizations.weight.original0", "weight")] = (v * (g / v.flatten(1).norm(dim=1).view(-1, *[1] * (v.dim() - 1)))).contiguous()
    out["voice.tokens"], out["voice.mels"], out["voice.speaker"] = tokens[0].float(), mels[0].clone(), speaker[0].clone()
    out["voice.samples"] = torch.from_numpy(librosa.load(sys.argv[2], sr=16000, mono=True)[0].copy())  # what the model hears of the voice in a live talk
    save_file(out, sys.argv[3])
    for k, v in out.items():
        print(k, tuple(v.shape))
    sys.exit()

said = t._prepare_prompt(sys.argv[3])[0][0].tolist()[:113]
dir = sys.argv[4]
keep = lambda name, x: x.detach().numpy().astype(np.float32).tofile(f"{dir}/{name}.f32")
frames = mels.shape[1]
keep("noise", t.flow.decoder.rand_noise[0, :, :frames + 400].T)
keep("hum", t.bounded_vocoder.model.m_source.l_sin_gen.sine_waves[0, :300 * 480])
np.array(said, dtype=np.int32).tofile(f"{dir}/said.i32")
stages = {}
t.flow.encoder_proj.register_forward_hook(lambda m, i, o: stages.setdefault("mu", []).append(o[0]))
b = time.time()
t.set_stream_cache(sys.argv[2])
print("the voice read in", round(time.time() - b, 2), "s")
made, sound, step = [], [], t.flow.inference_chunk


def watched(*a, **k):
    y, cache = step(*a, **k)
    made.append(y[0].T)
    return y, cache


t.flow.inference_chunk = watched
at = 0
while at < len(said):
    last = at + 25 + 3 >= len(said)
    part = said[at:] if last else said[at:at + 28]
    b = time.time()
    sound.append(torch.from_numpy(t.stream(part, last_chunk=last, return_waveform=True)[0].copy()))
    print(len(part), "tokens,", len(made[-1]), "frames,", len(sound[-1]), "samples,", round(time.time() - b, 2), "s")
    at = len(said) if last else at + 25
keep("mu_voice", stages["mu"][0])
keep("mu", torch.cat(stages["mu"][1:]))
keep("mels", torch.cat(made))
keep("sound", torch.cat(sound))
