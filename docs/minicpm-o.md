# MiniCPM-o 5.5: a model that hears, sees and talks

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) by OpenBMB came out on 2026-12-28, under Apache 2.0. It is one model of 35B with
256 experts in each layer, and it takes sound and pictures and answers in writing or in speech. It can also hold a live conversation: it hears all the
time, sees a picture a second, and decides by itself when to speak. goin does all of that on two 16 GB cards, with no Python running.

This page is how to run it, what we measured, and what it doesn't do. How it works inside is in [How goin works](how-it-works.md).

## Get it and serve it

You need two 16 GB cards, the makers' checkpoint (73 GB), and 26 GB more of disk for the packed one. goin has it since v0.3.0:

```sh
hf download openbmb/MiniCPM-o-5_5 --local-dir MiniCPM-o-5_5
goin pack MiniCPM-o-5_5 MiniCPM-o-5_5.goin
goin serve -gpus 20,20 -model chat MiniCPM-o-5_5.goin
```

It now writes, hears and sees. **To speak it needs one more file**, its sound model with a sample of the voice it is to have. That is made once,
from a clone of goin, with the makers' own Python code. We ran it on the CPU, with Python 3.12, torch and torchaudio 2.8, librosa, onnxruntime
and the makers' `minicpmo-utils` from PyPI:

```sh
mkdir MiniCPM-o-5_5.goin/voice
python tools/sound_pack.py MiniCPM-o-5_5 MiniCPM-o-5_5/assets/ref_audio_en.wav MiniCPM-o-5_5.goin/voice/sound.safetensors
```

`ref_audio_en.wav` is the makers' English sample, and the model speaks in a copy of that voice.

**For more voices,** put a recording of each in a folder, five to seven seconds of clear speech. Use your own voice, one that is made up, or that of
somebody who agreed to it:

```sh
mkdir MiniCPM-o-5_5.goin/voices
python tools/sound_pack.py MiniCPM-o-5_5 recordings MiniCPM-o-5_5.goin/voices     # recordings/ada.wav makes the voice ada
```

They are small files beside the sound model, and the server finds them when it starts. A client asks for one by its name. The first answer in
another voice than the last comes about 0.3 seconds later, and a full second with recordings of 14 seconds. The longest one also takes memory on
the card, 66 MB for every second. 30 seconds are the most.

## Talk with it

On the machine with your microphone, which has to be Linux with PipeWire:

```sh
goin talk http://127.0.0.1:11435
goin talk -camera /dev/video0 http://127.0.0.1:11435     # it sees you too; this needs ffmpeg
goin talk -voice ada http://127.0.0.1:11435              # in another voice; type a name and Enter to change it as you talk
```

Just speak. Enter cuts it short, and Ctrl-C ends the conversation. Wear headphones, or it hears itself; `-speakers` does without them, but then
it hears nothing while it speaks. The camera is off unless you ask for it. The sound and the pictures go to the server you name, and nowhere else.

## Only your voice

In a room with other people it answers them too. With [VoxLock](https://github.com/arbazsiddiqui/voxlock), by Arbaz Siddiqui, goin lets only one
person through. Put its weights, 109 MB, in the model's folder, and the server finds them when it starts:

```sh
mkdir MiniCPM-o-5_5.goin/lock
curl -L -o MiniCPM-o-5_5.goin/lock/model.safetensors https://huggingface.co/arbazsiddiqui/voxlock/resolve/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/model.safetensors
```

Then record yourself for about ten seconds, with nobody else talking, and name the recording:

```sh
pw-record --rate 16000 --channels 1 --format s16 me.wav     # Ctrl-C ends it
goin talk -only me.wav http://127.0.0.1:11435
```

It runs on the processor, takes about one core during a talk, and makes the answer come about a quarter of a second later. The server doesn't
keep the recording.

## From a program

**A spoken question and a spoken answer** go through `/v1/chat/completions`, in OpenAI's form. The question is a 16 kHz WAV file:

```python
import base64, json, urllib.request

question = base64.b64encode(open("question.wav", "rb").read()).decode()
body = {"model": "chat", "modalities": ["text", "audio"], "audio": {"voice": "default", "format": "wav"}, "messages": [
    {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": question, "format": "wav"}}]}]}
request = urllib.request.Request("http://127.0.0.1:11435/v1/chat/completions", json.dumps(body).encode())
answer = json.load(urllib.request.urlopen(request))["choices"][0]["message"]
print(answer["audio"]["transcript"])
open("answer.wav", "wb").write(base64.b64decode(answer["audio"]["data"]))
```

With `"stream": true` and `"format": "pcm16"` the sound comes in pieces while the rest is still being written, 24,000 samples a second. Leave out
`modalities` for an answer in writing. Pictures and video go in as for the other models.

**A live conversation** is a WebSocket at `/v1/realtime`, with a part of the events of OpenAI's Realtime API:

| Send | For |
|---|---|
| `session.update` | the instructions, the functions it may call, and 16,000 or 24,000 samples a second for what you send |
| `input_audio_buffer.append` | the microphone's sound, without a break: it keeps the time by that |
| `conversation.item.create` | a picture, what a function gave, or news in words |
| `response.cancel` | cutting it short |

**To have it hear one person only**, put a sample of their voice in `session.update`: `{"audio": {"input": {"speaker": {"sample": "..."}}}}`, three
seconds or more in base64, as 16-bit samples at the rate of the session's sound; ten are better. `null` lets everybody in again. The server
then sends `input_audio_buffer.speech_started` and `speech_stopped` for that person. In `session.created`, `speaker` is there only if the server can do this.

**To have it speak in another voice**, name it in `session.update`: `{"audio": {"output": {"voice": "ada"}}}`. That works in the middle of a conversation too, from
the next answer on; it reads the whole conversation again for that, which takes a moment after a long one. `session.created` lists them in
`audio.output.voices`. In `/v1/chat/completions` it is `"audio": {"voice": "ada"}`.

It answers with OpenAI's events for sound, transcript and function calls. There is no button to press and no pause to detect: when to speak is
the model's decision, taken once a second.

**To share a screen**, send a picture of it each second. A picture much larger than 448 by 448 is seen in slices, sharp enough to read, when it
has visibly changed: at most every 5 seconds, and small in between, or the conversation's memory would soon be full of pictures. OpenAI's `detail`
changes that: `"high"` always gives the slices, `"low"` never.

## What we measured

On two RTX 5060 Ti with 16 GB each, on 2026-12-31, in goin's 4-bit form:

| | |
|---|---|
| On the cards, with two conversations | 29.5 GB |
| Writing prose | 134 tokens a second |
| Writing JSON | 186 |
| Reading 16,000 tokens | 7,053 a second |
| First sound of a spoken answer | 0.5 s |
| Making 30.8 s of speech | 8.6 s |
| Live: starts to answer | within about a second of the question's end |
| Live: the model's work for one second, at worst | 0.1 to 0.5 s in short talks, 2.1 s once in a talk of 7 minutes |
| Live: three questions about small print on a shared screen of 1280 by 720 | 3 right with slices, none without (one try each) |
| Live, others talking all the time: a question asked over them | heard in 4 of 5 with a voice sample, in none of 2 without |
| Live, the same: answers to the others | none in 5 |

**Is it the same model?** We held each part to the makers' code or to Transformers:

| Part | Compared | Result |
|---|---|---|
| Language, full weights, on the CPU | 484 positions in two chats | the same first choice at every one |
| Ears | their vectors | cosine 0.99998 at worst |
| Eyes | their vectors | cosine 0.99995 at worst |
| Talker | four turns, always the likeliest token | the same tokens |
| Sound | | the first three seconds are the same; after that goin differs [on purpose](how-it-works.md) |

**What 4 bits lose:** in a small test, 161 places in answers, the 4-bit weights had the same first choice as the full ones at 98.1%, and a mean KL
divergence of 0.020.

**Is it good at work?** We gave it and Muse Glimmer the same jobs, one try each:

| | MiniCPM-o 5.5 | Muse Glimmer 1.5 30B |
|---|---|---|
| Claims about code, true or false | 20 of 21 | 20 of 21 |
| Tokens written for those | 37,586 | 5,870 |
| Tool calls | 6 of 8 | 8 of 8 |
| Small Go tasks, compiled and tested | 3 of 8 | 8 of 8 |

That is a small test. Still, we would take Muse Glimmer for code and agents, and MiniCPM-o for talking.

**Tried live, with sound from files:** it answered questions, named the shapes and colours in a picture it was shown, and called a calendar function
with the right date and time while it was speaking. It stopped when cancelled. In a talk of 7 minutes with a picture every second, sent faster
than real time, it held up.

**Then with a person,** a microphone and a camera, for 5 minutes and 20 seconds: it answered 21 times, said what it saw, and played a part when
asked to. The slowest second took 0.77 s of work, so it never fell behind. The longest talk took
13 and a half minutes, with a screen shared for part of it and 50 answers, and its slowest second 0.80 s.

## What it doesn't do

- **One live conversation at a time**, of an hour at most. It remembers its pictures for one to about six minutes, and what was said
  for 20 minutes or more. With `-talks 1` or a small `-size` it is less, and the talk stops for a moment each time it forgets.
- **No thinking and no `grammar` in a spoken answer.** In writing it thinks only when asked, with `reasoning_effort` or `enable_thinking`.
- **Sound in a chat:** 16 kHz WAV, up to 20 minutes. Only English and Chinese speech have been tried.
- **Chinese and Spanish need a closer look.** In one talk the words we heard weren't those in the transcript. We don't know why yet.
- **Tried little:** a room with other people in it, and not with somebody talking over the question.
