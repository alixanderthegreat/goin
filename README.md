# goin

A model server for your own NVIDIA cards, in one Go binary: no Python, no cgo, no CUDA toolkit. It speaks OpenAI's API, so
most tools that let you set the server's address can use it.

It runs a few models, not any model:

| For | Model | Endpoint |
|---|---|---|
| chat, tools, pictures and video | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `/v1/chat/completions` |
| the same | [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), in Meta's int4 or in 3.5 bits | `/v1/chat/completions` |
| the same, and it hears, speaks and [talks live](docs/minicpm-o.md) | [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) | `/v1/chat/completions`, `/v1/realtime` |
| speech to text | [Whisper](https://huggingface.co/openai/whisper-small), the multilingual ones | `/v1/audio/transcriptions` |
| embeddings | [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) | `/v1/embeddings` |
| reranking | [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | `/v1/systemone` |

It reads the original checkpoints from Hugging Face, not GGUF files. If you want another chat model,
[llama.cpp](https://github.com/ggml-org/llama.cpp) runs far more of them, and
[Adding a chat model](docs/adding-a-model.md) says what it takes to teach goin another.

## What you need

- **Linux on x86-64**, with NVIDIA's driver. That is all goin has been run on. It was made with driver 620.
- **An RTX 30 series card or newer** (Ampere). Pictures, video and Whisper need its tensor cores.
- **For chat, two 16 GB cards, or one for Muse Glimmer in [3.5 bits](#or-all-of-muse-glimmer-on-one-16-gb-card)** without pictures.
  Both models have been run on two, where Qwen4 takes 27 GB as below and Muse Glimmer 22 GB. Qwen4 takes 22 GB with
  `-pixels 0 -talks 1 -size 32768`, so one 24 GB card may do, but nobody has tried.
- **For chat, disk:** 18 GB for Muse Glimmer, or 35 GB in 3.5 bits, and 66 GB for Qwen4.
- **Go 1.27**, if you build it yourself. An older Go, from 1.21 on, fetches that by itself.

Whisper, the embedder and the reranker are small: all three together take 3.4 GB of a card, with Whisper large-v3-turbo.

## Install

Either download it from the [releases](https://github.com/alixanderthegreat/goin/releases) and unpack it: one file, `goin`, which
needs nothing but a Linux with glibc. Or build it:

```sh
go install github.com/alixanderthegreat/goin@latest
```

This puts `goin` in `~/go/bin`. If your shell can't find it there, run `export PATH="$PATH:$HOME/go/bin"`. To see that it
works, before you download anything large and without a card, run the tiny model that the tests use:

```sh
git clone https://github.com/alixanderthegreat/goin
goin run goin/testdata/shapes 5 1 2 3
```

It prints `118 49 31 89 100`. The model is random numbers, so they mean nothing, but they are the right ones.

## Start small: speech to text

This is a 1 GB download, and a quick way to see goin use your card. `hf` is
[Hugging Face's command line](https://huggingface.co/docs/huggingface_hub/guides/cli).

```sh
hf download openai/whisper-small config.json generation_config.json tokenizer.json model.safetensors --local-dir whisper-small
goin serve -whisper whisper-small
```

Then, from another terminal, with a 16 kHz WAV file:

```sh
curl http://127.0.0.1:11435/v1/audio/transcriptions -F model=whisper-small -F file=@speech.wav
```

`ffmpeg -i anything.mp3 -ar 16000 -ac 1 speech.wav` makes one.

## Chat

There are two chat models for work, and [MiniCPM-o 5.5](docs/minicpm-o.md) for talking. goin serves one of
them at a time, and callers don't have to know which:

| | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---|---|
| Download | 66 GB, 42 of it a table that is read from the disk | 18 GB |
| On the cards, as below | 27 GB | 22 GB |
| [Speed](#how-fast) | faster, at reading above all | about half as fast at prose, and three quarters at editing code |
| Thinking | can be turned off | always some, if only 20 to 60 tokens |
| `reasoning_effort` | `low`, `high`, `xhigh` | also `medium` |

**Take Muse Glimmer for coding and agents, and Qwen4 for long prompts and quick prose.** We had both work 23 of our own finished Go
tickets again, once each, with the repos' tests as the judge:

| | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---|---|
| Passed | 15 of 23 | 18 of 23 |
| Tokens written, on average | 26,500 | 6,800 |
| Time for all 23 | 90 minutes | 65 minutes |

So Muse Glimmer is done sooner, though it writes prose at about half the speed. That it passes more could still be luck: there
were five that only it passed, and two that only Qwen4 did. We haven't compared them at chat or at pictures.

### Get Qwen4 and serve it

Get the model already packed into the 4-bit form that goes on the cards (24 GB), and the 11 of Qwen's own files that hold a large
table goin reads from there (42 GB). Keep the two folders side by side, with these names:

```sh
hf download alixanderthegreat/Qwen4-35B-A3B-goin --local-dir Qwen4-35B-A3B.goin
hf download Qwen/Qwen4-35B-A3B --include "model-0000?-of-00033.safetensors" --include "model-0001[01]-of-00033.safetensors" --local-dir Qwen4-35B-A3B
```

It has 40 layers, and `-gpus` says how many go on each card:

```sh
goin serve -gpus 20,20 -model chat Qwen4-35B-A3B.goin
```

You can also pack it yourself, from the whole of Qwen's checkpoint. That takes 140 GB of disk, a few minutes, and no card:

```sh
hf download Qwen/Qwen4-35B-A3B --local-dir Qwen4-35B-A3B
goin pack Qwen4-35B-A3B Qwen4-35B-A3B.goin
```

### Or get Muse Glimmer and serve it

Meta's int4 checkpoint is served as it is, with nothing to pack. It has 52 layers:

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir Muse-Glimmer-1.5-30B-INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir Muse-Glimmer-1.5-30B-INT4-assistant
goin serve -gpus 26,26 -model chat -effort low -drafter Muse-Glimmer-1.5-30B-INT4-assistant Muse-Glimmer-1.5-30B-INT4
```

The second is Meta's drafter (1.8 GB). It guesses up to 15 tokens at once, and the model checks them in one pass. Without it the
replies are the same, but new text comes at 23 to 26 tokens a second. `-effort low` is there because the model, left to itself, thinks for a
thousand tokens even about a small question.

### Or all of Muse Glimmer on one 16 GB card

[florian862-art](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) has made the layers' weights smaller, from Meta's
unquantized ones, for the engine [Basalt](https://github.com/jesdga95/basalt). goin reads the same file. In 3.5 bits a weight it is
closer to the original than Meta's int4 is, and all 52 layers fit on one card with the drafter. Get the two folders above and this
file (16 GB), and then:

```sh
hf download florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --local-dir Muse-Glimmer-STQ
goin serve -gpus 52 -talks 1 -size 98304 -pixels 0 -model chat -effort low \
  -trellis Muse-Glimmer-STQ/Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt \
  -drafter Muse-Glimmer-1.5-30B-INT4-assistant Muse-Glimmer-1.5-30B-INT4
```

- **Meta's folder is still needed.** The layers come from the file, and everything else from there.
- **It is a tight fit:** one conversation of up to 98,304 tokens, no pictures, and 0.5 GB left. If a desktop uses the card as well, make
  `-size` smaller: each 10,000 tokens take 0.13 GB.
- **Pictures need a smaller file or a second card.** With the 3.0-bit file, pictures and 65,536 tokens fit. We haven't measured how
  much worse its replies are.
- **On two cards**, give `-trellis` in the command before this one. That takes 21 GB instead of 22, and prompts are read 6 to 8% faster.

### Ask it something

The server is ready when it says `goin serving on 127.0.0.1:11435`. Then, from another terminal:

```sh
curl http://127.0.0.1:11435/v1/chat/completions -d '{
  "model": "chat",
  "messages": [{"role": "user", "content": "Say hello."}]
}'
```

`-model chat` is why the model is called that here. With a name that isn't a model's own, you can change models later and leave
the callers alone. If they already use some other name, `-also that-name` answers to it too. `/v1/models` says what is really
behind a name: each model's folder (`path`), its `cards`, and the version of goin (`build`).

### How much it thinks

A request can say so with `reasoning_effort`, and `-effort` is for the requests that don't. This asks for no thinking:
`"chat_template_kwargs": {"enable_thinking": false}`. Muse Glimmer can't do without, so it then gets up to 256 tokens of thought, on top
of the request's `max_tokens`. A `thinking_token_budget` of 0 stops that too, but then it answers badly.

### If the cards run out of memory

Give it less to hold:

- `-pixels 0` does without pictures, and saves 1.2 GB on the first card, or 2.2 GB with Muse Glimmer.
- `-talks 1` holds one conversation, not two.
- `-size 32768` makes the longest conversation shorter.

`goin serve -h` lists every flag.

### Send a video

goin takes a video as its frames, in order, with how many there are to a second (2, if you leave `fps` out). It opens no video
files, so cut the clip first, for example `ffmpeg -i clip.mp4 -vf fps=2,scale=640:-2 %04d.jpg`. This sends it:

```python
import base64, glob, json, urllib.request

frames = ["data:image/jpeg;base64," + base64.b64encode(open(f, "rb").read()).decode() for f in sorted(glob.glob("*.jpg"))]
body = {"model": "chat", "messages": [{"role": "user", "content": [
    {"type": "video", "video": frames, "fps": 2},
    {"type": "text", "text": "What happens, and when?"},
]}]}
request = urllib.request.Request("http://127.0.0.1:11435/v1/chat/completions", json.dumps(body).encode())
print(json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"])
```

The frames have to be of one size, and the request at most 64 MB. Qwen4 takes 2 to 768 frames, and shrinks them so that a clip is
about 12,000 tokens at most: 86 frames of 640x360 are 9,900, and the first word comes after about 4 seconds. Muse Glimmer takes 2 to
600 frames, at up to 256 tokens for each two.

## With Gordi

[Gordi](https://github.com/alixanderthegreat/gordi) is a coding assistant for the terminal. With goin running as above, put this in
`~/.config/gordi/config.json`:

```json
{
  "base_url": "http://127.0.0.1:11435/v1",
  "api_key": "none",
  "model": "chat",
  "context_window": 131072
}
```

Then `chmod 600 ~/.config/gordi/config.json`, or Gordi warns that others can read the key in it. `context_window` is goin's
`-size`: change them together. `gordi doctor` tells you whether it can reach the model.

## Serve other machines

By default only your own machine can reach goin. It refuses to listen any wider without a key, which callers then send as a bearer
token (Gordi's `api_key`):

```sh
export GOIN_API_KEY=$(openssl rand -hex 32)
goin serve -addr 0.0.0.0:11435 -gpus 20,20 -model chat Qwen4-35B-A3B.goin
```

It speaks plain HTTP, so keep it on a network you trust, or behind something that does TLS.

## How fast

On two RTX 5060 Ti with 16 GB each, half the layers on each, as `goin bench` measures it (the median; v0.3.0, and two
runs where there are two numbers):

| | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---|---|
| First word after 500 tokens of new text | 0.19 s | 0.32 s |
| 2,000 | 0.44 s | 0.9 to 1.0 s |
| 16,000 | 2.2 s | 6.4 to 7.0 s |
| 64,000 | 8.3 s | 31 s |
| The next turn after those 64,000, which reads only what is new | 0.06 s | 0.20 s |
| Writing a story, tokens a second | 113 | 59 |
| An explanation | 132 | 63 |
| A code edit, where more can be guessed | 215 | 161 |
| JSON, likewise | 207 | 192 |
| A reply while 16,000 tokens are read for someone else | 80 | 41 |
| And how long those 16,000 take then | 4.0 s | 12.5 s |

Both read the same texts, which are about a tenth fewer tokens for Muse Glimmer. The first word is of its short thought: it has to say
first whom that is for. Its first word about a picture of 1400x420 comes
after 1 second, and about one of 2 megapixels, the most unless you raise `-pixels`, after 3.

**On one of the two cards, in 3.5 bits as above,** Muse Glimmer writes about as fast as on both, as the cards take turns at a reply. Prompts take
nearly twice as long, as two cards read them side by side: 1.2 s for 2,000, 10 s for 16,000 and 52 s for 64,000.

To time your own server, or another one that speaks OpenAI's API, while nothing else uses it:

```sh
goin bench -json results.jsonl http://127.0.0.1:11435                        # about two minutes
goin bench -against results.jsonl http://127.0.0.1:11435                     # after a change: what got faster or slower
```

It calls a case faster or slower only when no run of the one is among the other's, and the medians are more than 3% apart.

## What it doesn't do

- **Chat:** no `response_format`, forced tool, log probabilities or penalties; it answers those with an error, not by ignoring
  them. To hold an answer to a form, send a `grammar` in llama.cpp's GBNF. Tell the model the form as well, and allow a space
  after the colons of JSON: Muse Glimmer writes one, and fills in nonsense if it can't.
- **Pictures:** PNG, JPEG and GIF, in a `data:` URL. It fetches nothing from the web.
- **Video:** no files and no sound, only [frames](#send-a-video).
- **Speech:** 16 kHz WAV only; no streaming, translation or subtitles.
- **Embeddings:** text only, up to 513 tokens each.

## When it doesn't start

| It says | It means |
|---|---|
| `no NVIDIA driver: libcuda.so.1 …` | the driver isn't installed, or a container can't see it |
| `… is open to other machines: set GOIN_API_KEY` | see [Serve other machines](#serve-other-machines) |
| `…: no such file or directory` or `unsupported: …` | the folder isn't one of the models above, is a quantized copy, or didn't download whole |

## Test

```sh
go test ./...
GOIN_TEST_GPU=0 go test ./...   # on card 0 too
```

[How goin works](docs/how-it-works.md) is for whoever changes it: the parts, why they are as they are, and how to test a change.
[Adding a chat model](docs/adding-a-model.md) goes through what a new one takes.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) says how to send a change.

## License

Apache-2.0. Most of the kernels come from [our fork](https://github.com/alixanderthegreat/goinfer) of
[goinfer](https://github.com/townsendmerino/goinfer), by Francis Townsend-Merino, under the MIT license. Those for Qwen4 are ours, and
many of the others are his. The weights in 3.5 bits and how to multiply by them are [Basalt](https://github.com/jesdga95/basalt)'s, by
Jesús Gulfo, under the MIT license, and build on sushi and ExLlamaV3. The model code follows Hugging Face's Transformers. [NOTICE](NOTICE) has the details.
