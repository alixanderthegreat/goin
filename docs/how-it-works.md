# How goin works

For whoever changes goin next: what the parts are, why they are as they are, and how to tell that a change is right. How to run
it is in the [README](../README.md), and what a new model takes in [Adding a chat model](adding-a-model.md).

There are two chat models, Qwen4-35B-A3B and Muse Glimmer 1.5 30B. Each has its own engine, and the server, the conversations and the
guessing around them are the same. The speeds here were measured on two RTX 5060 Ti (16 GB, PCIe 3.0 x8) with half the layers on
each, and are Qwen4's where no model is named (2026-12-23).

## The life of a request

1. **`serve.go`** (started by `start.go`) checks the request, and the model's **format** turns the conversation into tokens, as the
   model's own chat template would. Every request brings its whole conversation.
2. **`talks.go`** picks one of the conversations it holds (two by default): the one that leaves least to read and loses least.
   When all are in use, the request waits.
3. **`reuse.go`** compares the tokens with those already on the cards, goes back to where they part, and reads only the rest.
4. The model's **engine** reads those in batches, through all layers, one card after the other. **`pipe.go`** has every card at
   work on a batch of its own.
5. **`sample.go`** picks a token from the logits, among those that **`grammar.go`** allows if the request has a grammar. Something
   guesses what follows (**`draft.go`**, and the model's own guesser), and one pass checks all the guesses.
6. The format tells thoughts, calls and the answer apart, and `serve.go` streams them. It writes one line to the log: counts and
   times, never what was said.

Whisper (`speech.go`, `transcribe.go`, `whisper.go`, `sound.go`), the embedder and the reranker (`encoder.go`, `embed.go`,
`rerank.go`) are beside this path, each with its own kernels.

## Where things are

| | Qwen4 | Muse Glimmer | Both |
|---|---|---|---|
| Text, prompts and replies | `token.go`, `chat.go` | `muse_token.go`, `muse_prompt.go`, `muse_tools.go`, `muse_reply.go` | `sample.go`, `grammar.go` |
| The model on the CPU | `model.go`, `attention.go` | `muse.go`, `basalt.go`, `trellis.go` | `kernels.go`, `checkpoint.go` |
| On the cards | `gpu.go`, `batch.go`, `upload.go` | `muse_gpu.go`, `trellis_gpu.go` | `board.go`: a card's memory, uploads and f16 products |
| A conversation on the cards | `gpus.go` (`seq`) | `muse_seq.go`, `muse_ring.go`, `muse_park.go` | `pages.go`, `pipe.go`, `line.go`, `talks.go`, `reuse.go`, `shelf.go` |
| Guessing | `mtp.go` | `dflash.go`, `dflash_gpu.go` | `draft.go` |
| Pictures and video | `vision.go` | `muse_vision.go`, `muse_eyes.go`, `muse_tower.go` | `picture.go`, `video.go` |

**A model has two engines.** The one on the CPU is there to be right. `testdata/` has small random models with the logits that
the reference code gives for them, and this engine is held to those. The one on the cards is there to be fast. Its tests run small
random models too, and compare with the CPU engine. So a wrong kernel is caught without the real model, on any card.

`cuda/` calls the driver without cgo and loads kernels that were compiled beforehand (`.ptx`, with the source beside each as
`.cu`). Most come from our fork of goinfer, all but one unchanged ([NOTICE](../NOTICE) says who wrote which). After a change to a
`.cu`, its `.ptx` has to be compiled again: nothing does that for you. The first lines of a `.ptx` say with which compiler.

`exact` in the code means unquantized inputs and a 32-bit cache. Only tests use it.

## Qwen4

It has 40 layers. Each has a mixer of tokens and then a mixture of experts:

- **30 linear layers** keep a state of fixed size. It can't be cut short: to go back, you need a copy from before.
- **10 sparse attention layers** keep keys and values for every token. An index scores blocks of tokens, and only the best blocks
  are looked at, so a long conversation costs little more than a short one. These can be cut anywhere, since they are by position.
- **An n-gram table** of 41 GB is looked up once a token, by the last few tokens: 16 rows of 256 bytes. It stays on the disk.
- **One more layer** (`mtp`) was trained to guess the tokens after the next.

Weights are int4, with a 16-bit scale for every 32. The inputs of a product are int8, and keys and values 16-bit floats.

**The language half of MiniCPM-o 5.5** runs in this engine too. It is a Qwen3.5 model: the same linear
layers and experts, but one stream with a norm before each block, attention to every token, and no index, table or layer that
guesses. In the code such a model is `plain`. On the cards it takes Qwen4's kernels: a mixer that is only a norm, and a budget of
blocks that is never full, so that all are looked at. `goin pack` copies its eyes, ears and voice as they are, to
`parts.safetensors`.

**It hears** with a Whisper encoder (`ears.go`) that runs on the first card beside the language model. A place in the sound looks at
its own second and all before it, never ahead. Two layers and a mean over five places make ten tokens a second. In a prompt a sound is
like a picture of one row, with token ids made from its samples, but its tokens have the positions of text. Sounds longer than 30
seconds are heard 30 at a time. `tools/ears_fixtures.py` makes what the vectors are compared with.

**It sees** with a tower on the first card (`omni_eyes.go`). A picture becomes a view of the whole of about 448 pixels squared and, if it is
larger, up to nine slices (`scene.go`). After seven blocks every four patches become one, and behind the tower four of those a token, so a
view has about 64. All views of a picture lie on one canvas: they share a time, and a token's row and column say where on the canvas it
is. A video is a view of every frame, without slices. `tools/omni_eyes_fixtures.py` makes what all this is compared with.

**It speaks** in three steps, all on the last card, and only if a chat asks for `"modalities": ["text", "audio"]`:

1. The language model writes its reply. Its last state at every token is kept, as the voice reads that beside the token.
2. The talker (`talker.go`), a small Llama, reads ten tokens at a time and writes sound tokens, 25 for a second.
3. The sound model (`sound_flow.go`) turns noise into a spectrum in ten steps, a second at a time, in the voice of a sample. A vocoder
   (`sound_vocoder.go`) makes samples of that, 24,000 a second.

The three overlap (`voice.go`), so the first sound is out long before the last word is written. `tools/sound_pack.py` makes
`voice/sound.safetensors`, beside the pack, of the makers' files and a recording of the voice. Without it goin only writes. Other voices are
small files in the folder `voices`. The sound model has room for one sample, and reads another when a turn is in another voice.
One thing differs on purpose: the makers' flow slowly forgets the sample as it speaks, and goin keeps all of it, with the last two
seconds of speech. So the first three seconds are the same as theirs, and later ones only sound the same. No tokens
are guessed ahead while it speaks. `tools/talker_fixtures.py` makes what the talker is compared with.

**It talks live** over a WebSocket at `GET /v1/realtime`, with the events of OpenAI's live sessions (`realtime.go`), one conversation at a
time. The conversation goes on in units of a second (`live.go`). In each the model hears a second of sound, sees the last picture it was
sent, and reads what a function gave. Then it decides by itself whether to listen or to speak, writes the words for the next second, and
may write a part of a call. So nothing else has to tell when somebody has stopped talking. The ears remember up to 29 seconds
(`ears_live.go`). A large picture is seen in slices once it has changed, and as one small view in the seconds after (`live_frame.go`).

The model remembers up to 65,536 tokens of the talk (`live_memory.go`). A second of talk is about 20, and the picture beside it 110 or more.
So before that is full, the pictures from more than a minute ago go, and the first seconds only if there are still too many. This model
can't forget a part of what it read: the rest has to be read again, which takes seconds. If the server has another conversation free
(`-talks 2`), that one reads it while the talk goes on, and then takes over. If not, the talk stops for as long as it takes.

Send sound with `input_audio_buffer.append`, as 16-bit samples, 24,000 or 16,000 a second. Pictures, what a function gave, and news in words
go in `conversation.item.create`. `response.cancel` ends what it is saying. `input_audio_buffer.commit` and `response.create` do nothing,
as the model decides that. Whoever plays the sound through a speaker has to keep it out of the microphone.

**It can keep to one voice** (`voicelock.go`, `voicelock_load.go`, `voicelock_stream.go`), with VoxLock's weights in the folder `lock` of the model's. One
network learns the voice from three seconds of a sample. Another makes a mask for the spectrum every 8 ms, on the processor. It gives what the
original's ONNX files give, but for rounding (the difference is 119 dB below the sound). In that network six LSTMs remember what came before in each of 32
bands, and six pass on what the bands know. So many products share their weights, and `dot4x3` does twelve at a time: one by one, each would
fetch the weights again, and it took three times as long.

That alone only turns others down, by 10 to 40 dB, and the model still answers them. So a gate follows (`voicelock_gate.go`) that opens for the voice
and passes silence otherwise. It goes by how much the lock took away, which is nearly nothing from the voice and a lot from
others, and by how loud the voice usually is. After a pause to think, for a second and a half, the voice may go on more softly. A constant that some microphones add would count as somebody else, so a filter at 20 Hz takes it
away first. The model's work doesn't wait for any of this: it runs beside it.

`goin talk` is a client for it (`talk.go`), on Linux with PipeWire. It passes on the microphone and, if asked to, a picture a second from the
camera. A reply waits 0.3 seconds before it is heard, as its first piece is shorter than the wait for the second.

Its chats (`omni_prompt.go`) are Qwen's too, with other blank lines, results in a turn of the user's, and thinking only when asked for.
Tokens are compared with what the makers' `tokenizer.json` and `chat_template.jinja` give (`tools/omni_text_fixtures.py`). One thing
differs on purpose: a control token's name in a message stays text, so no message can end its own turn.

## Muse Glimmer

It has 52 layers, each attention with a gate and then a SwiGLU. Three in four look back only 2,048 tokens, and the fourth at
everything. goin
reads Meta's int4 weights as they are: a code of 4 bits each, and a scale and an offset for every 256.

**Going back is mostly free.** The model keeps nothing of a token but its keys and values, 1 KB in each layer. So to go back is only to
count fewer tokens, and a request reads only from the first token that differs.

**A layer with a window keeps little more than the window** (`muse_ring.go`). The 13 layers that look at everything have their keys and
values in the pool, 13 KB a token for all of them. For the other 39, each conversation has a ring of 8,192 tokens, 320 MB in all, in
which a new token takes the place of the oldest. So a conversation can go back about 6,000 tokens for nothing. For further back there
are marks: just before a mark's window is overwritten it is copied to the host, up to 80 MB, and going back to the mark puts it back.

**A token gets the same bits whatever batch it is read in.** Its attention goes over fixed stretches of 1,024 tokens, each on its
own, which are then put together in order. What limits a product of a few rows is only how fast the card reads the weights, if the
kernel reads whole cache lines of 128 bytes and fetches the next while it works: with half lines, it took 1.6 times as long.

### Weights in 3.5 bits

With `-trellis`, the layers come from one of Basalt's packs, with weights in **STQ-Trellis** form (PAIR1). `basalt.go` reads the file,
`trellis.go` has the form, and `cuda/kernels/trellis.cu` multiplies by it.

- **A tile of 16x16 weights is a ring of bits.** 128 windows of 16 bits look into it, each a few bits after the last: 7 in 3.5 bits, so
  neighbours share 9. A window, multiplied by a constant, gives two weights. So a weight costs 3.5 bits but is chosen by 16, and whoever
  makes the pack looks for the ring whose windows all fit best.
- **The weights in the tiles are mixed.** A Hadamard transform of every 128 inputs, and one of every 128 outputs, spread a large weight
  over many, which is easier to store. A product has to do the same to what goes in and comes out: `trellis_in`, `trellis_mul` and
  `trellis_out`.
- **Each matrix has a rate of its own**, from 1.5 to 4 bits. In the pack for 3.5 bits, attention has 4.
- **The products are in int8** (`trellis_bytes`), on the tensor cores where there are many rows. That loses about 1% of a product, and is
  what makes prompts faster than with Meta's int4.
- **A SwiGLU is one kernel between its products** (`trellis_glu`), as what it reads and writes on the way went through the card's memory
  four times. Long prompts take 5% less time.

goin can also **write** this form: see [below](#making-weights-in-35-bits). `trellis_write.go` finds a tile's bits by Viterbi's search
over the ring, 32 states at a time with their best kept in registers, by AVX-512 where the processor has it (`seek16`) and by AVX2 elsewhere, and `cuda/kernels/seek.cu` does the same on a card, at 29,000 tiles a second on an RTX 5060 Ti. `trellis_fit.go` makes a matrix,
and doesn't aim for the nearest weights but for the nearest products with the inputs that the matrix really gets: each tile makes up for the
errors of those before it, as GPTQ and QTIP do.

Of a batch's 100 ms, 60 are `trellis_mul`, 17 attention, and the rest small kernels. What didn't make `trellis_mul` faster on an RTX 5060 Ti
(2026-12-30): blocks of 256 outputs or of 256 rows, weights turned to int8 beforehand (the large matrices then no longer fit the card's
cache), and batches of 512 tokens (2%) or 1,024 (slower).

On a part of the conversations of `TestMuseQuality` (20,894 places), the mean KL divergence from the unquantized model is 0.0395, against 0.0932
with Meta's int4, and the likeliest token is the same at 94.0%, against 90.8% (2026-12-29).

The embeddings, the last matrix and the picture reader still come from the model's folder, and the drafter from its own.

### Making weights in 3.5 bits

`goin make` (`muse_make.go`) makes a whole pack, one layer after another:

1. **A sample of text goes through the int4 model**, 160 texts of 2,048 tokens, every other one made into a chat. What a layer's matrices
   get as inputs adds up to their gram matrices: which inputs are large, and which come together. The int4 model stands in for the
   original here, which doesn't fit on a card.
2. **Each of the five matrices is written from the original weights**, so that its products with those inputs are as near as they can be.
   The four that make attention's queries, gates, keys and values share their inputs, and are one matrix. On a card that is
   `trellis_card.go`; on the processor it is `trellis_fit.go`, with `products.go` for the large products.
3. **The layer becomes a file** in `DST.parts`, and the next layer gets the int4 model's output, not that of the new weights. So a layer
   doesn't depend on how the ones before it were written. `plan.json` there has the rates and the tokens, and goin refuses to go on with others.
4. **At the end the files are joined** into a `.basalt`, with the norms from the original.

With `-gpu -1` (`muse_make_slow.go`) what is between two layers is on disk too, in two files of 9 GB at most, so 10 GB of memory are enough.

It prints how far each matrix's products are off, as a part of their own squares: over all rows on the processor, but over the first 512 on
a card, so don't compare the two. That number finds mistakes. Whether a pack is any good, only `TestMuseQuality` says, over the whole model.

**Take texts that you may publish**, and none that you measure with: the weights are fitted to them.

### Messages have an address

A Qwen4 reply is a thought, then an answer or calls. Muse Glimmer writes messages, each with a head that says whom it is for:

| Head | What it is | What a caller gets |
|---|---|---|
| `to=self` | a thought | `reasoning_content` |
| `to=user` | the answer, which ends the turn | `content` |
| `to=commentary` | a word to the user before a call or between calls | `content` |
| `to=` and a tool's name | a call, in a form of its own (`parseAtem`) | `tool_calls` |

The model sometimes names somebody else, and writes its plans there, which would then be read as the answer. So `allows` in
`muse_reply.go` holds a head to those four, token by token, and to a tool that was offered.

The four files of its format are compared with what the `tokenizer.json` and `chat_template.jinja` that Meta ships give for the same
texts and chats (`tools/muse_text_fixtures.py`).

### Why it always thinks a little

Kept from thinking at all, it repeats the question, or makes up what it could have looked up. Told to think the least, it takes 20
to 140 tokens and then answers well. So `enable_thinking: false` means the least strength and at most 256 tokens of thought
(`format.least`). Neither those nor the heads count against `max_tokens`: whoever asks for 8 tokens means 8 tokens of answer.

### The drafter

Its guesses come from a second model, Meta's DFlash-2 drafter: `dflash.go` on the CPU, held to its authors' own code
(`tools/dflash_fixtures.py`), and `dflash_gpu.go` on the cards.

- **What it does:** it reads what five of the big model's layers made of each token. From that and the last token it guesses 15 more,
  all in one pass, with the best 16 for each place and how well each follows another.
- **The guesses part** where it isn't sure: of those 16 it takes the 15 likeliest lines' tokens, so that a check may hold two or three ways
  to go on. A token on one way doesn't see those on another (`stage_path` in `muse.cu`), so it gets the bits that it would have alone. What was
  right is then moved together (`muse_keep`). Of real replies that keeps a quarter more tokens a check than the best line alone does.
- **Where it is:** on the last card, beside the head, which both use. Every card makes its layers' part of what the drafter reads and
  passes on the sum, so that this costs no more than passing on the state itself.
- **What was given up:** it takes its inputs in int8, though it was made for f16. That costs about 2% of its right guesses, and spares
  a kernel. Its keys and values are in a ring of 4,160 tokens a conversation: after a longer way back it guesses worse for a while,
  and nothing else changes.
- **What it brings:** a guess takes 7 ms, and a check of 15 tokens 40, where one token alone takes 38. 2 to 16 tokens come of each, in
  prose 2.8. More guesses would keep a little more, but over 16 rows a check takes much longer.
- **Picking a token is the card's work too:** it gives the 64 likeliest after each token that it checked, and all 202,048 logits are only
  fetched for a head, a grammar or a larger `top_k`. A processor that waits for the cards runs slowly: with all logits a token took it 1.6 ms.

### Pictures

They go through a tower on the first card, 50 layers that see patches of 14x14 pixels. In most of them a patch looks only at its
window of 32x32 patches. The weights stay there in Meta's int4 and int8, 1.7 GB, and each product unpacks its own to f16 just
before, which takes a tenth of a millisecond. 10,560 patches take 1.4 seconds, near what the f16 tensor cores can do: attention over
all of them takes 16 ms a layer, and the products 20.

**The reference is wrong here.** transformers 5.26 follows Muse Glimmer 1.0, and ignores two keys of 1.5's `config.json`: where a patch
reads the table of places, and that a video's patches are averaged 2x2 first. Without them the places in a picture that isn't square
are mixed up, and a video's tokens aren't those the model was trained on. Meta's own code for ExecuTorch has both, so
`tools/muse_vision_fixtures.py` adds them to the reference.

## Same bits, or as good

This decides how a change is tested. **Muse Glimmer always gives the same bits**, in any batch and with any guesses, so its tests compare
bit for bit throughout. For Qwen4 it depends:

- **One token at a time, checks of guesses, and batches with `fast` unset** give the same bits. That is why guessing can't change
  a reply, and tests compare bit for bit.
- **Batches with `fast` set**, which is how the server reads prompts, use the tensor cores and add in another order. The result is
  as good, not the same. Where the batches begin and end changes the last bits too, so at temperature 0 the same prompt can get
  another reply when it is read in other pieces.

A change to the fast path is therefore measured by quality: the logits at many places in a long text, against those of the exact
path, or of the reference implementation. After the last such change, the chance goin gave each next token of six texts was as far
from the reference's as before it (0.466 and 0.464 on average, as logarithms), and it expected two texts of 40,000 tokens as well as
before.

## Why it is fast

This is about Qwen4, but for sharing the cards, which both do.

### Reading only what is new

At the end of the system prompt, and at the end of each request, goin saves a **mark**: a copy of all that can't be cut, 66 MB in
the host's memory. A conversation keeps up to 16. The next turn goes on from where the last ended; a changed one goes back to
the last mark before the change. Asking exactly the same again reads nothing.

### Reading new text

- **Both cards work at once.** While the second is at one batch, the first is at the next.
- **The table is read ahead.** 16 scattered reads a token, one after the other, kept the first card waiting 85 to 150 ms a batch. Now
  the system is told four batches early which pages will be wanted, and a batch is looked up together: 1.4 ms.
- **Almost every product runs on the tensor cores.** Attention takes 12 ms a batch there, where it was 111. The f32 products (mixing the
  streams, the router, the scores of the index) have their inputs rounded to f16 for it, and their sums stay f32.
- **The recurrence takes 16 rows at a time.** Each row changes the state that the next one reads. But what 16 rows do to each other
  follows from the products of their keys and queries, 16 by 32 numbers. So the big state is read once and changed once for all of
  them, both as products (`recall` in `long.cu` has the sums). That takes 0.34 ms for 1,024 rows, where row by row took 1.27.
- **What is only limited by the memory reads it once**: the step before the mixing, the convolution, the norm of an output.

Together these took fresh text from about 2,300 to 7,400 tokens a second. A batch takes some 135 ms on each card. The most of it, a
third, are the int4 products, then attention.

### Guessing

A pass over several tokens costs little more than one over a single token: 16 ms for 4, where one takes 10. So goin guesses what
comes next and checks it in one pass:

1. If the last tokens occurred before and at least five can be copied from there, it copies, up to nine.
2. Otherwise the model's own guesser gives up to five, and stops where the chance that all of them are right falls under 0.7. It is
   too sure of itself: of the guesses it gives 0.6 to 0.7, fewer than half are right. In prose, a lower bar costs more than it brings.
3. If that has none, a shorter copy will do.

Wrong guesses are taken back, state and all, so a check first copies the state. That and the rest of what only a check does
take 0.8 ms. Over four kinds of request the time a token went from 10.85 to 7.30 ms; code and
edits gain most, stories least.

### Sharing the cards

A reply needs a card for a moment, many times a second. A prompt wants it for long stretches. `line.go` is the lock between them:
first come, first served, but each says how much it has left to do. **Between two layers, a batch gives way to whoever has less.** A
reply counts as nothing, a short prompt as less than a long one, and a long one never makes a shorter one wait.

For that, each conversation has its own copy of what a batch carries from layer to layer. The rest of the work space is shared:
anything that has to outlive a layer must go in the conversation's own part (`batch.own`), or two conversations will spoil each
other. While someone else is replying or reading less, batches are of 256 tokens, not 1,024: with more, the reply lost more than
the prompt gained.

| Beside a long prompt | Before | Now |
|---|---|---|
| A reply | 17 tokens a second | 58 to 60 |
| Longest wait for a token | 637 ms | 56 ms |
| First token of an 824-token request | about 2 s | 0.6 s |

Alone, that reply runs at 106 and that first token takes 0.5 s. The prompt reads about a sixth slower while it shares. The table is
from before reading got faster.

## Room

All conversations take pages of 64 tokens from one pool (`-pool`), so one can be long while another is short. A conversation that no
request is using gives up its end when another needs the pages. If all wait for pages, one that has more than its share gives way,
and its reply ends with `length`.

### Conversations that lose their place

With `-park`, what a conversation of Muse Glimmer is about to lose is first copied to the host's memory, and a request that goes on from
it gets it back (`shelf.go`, and `muse_park.go` for the cards' side). Without it, it would be read again.

- **What is copied:** the keys and values of all its tokens in the layers that look at everything, 13 KB a token, the windows of the
  others before its end and its last marks, and what the drafter knows. Under 1,024 tokens it is quicker to read them again.
- **The same beginning is there once.** The memory is in chunks of a page of tokens in one layer. As a token gets the same bits whatever
  batch it is read in, conversations that begin alike share those chunks, and one that went on copies only what is new.
- **When it is full,** the conversation that nobody wanted for the longest goes.
- **It is pinned,** so that nothing else on the machine can use it. goin refuses more than is free, less 4 GB.
- **A restart empties it.**
- **What it brings,** on two RTX 5060 Ti and with conversations that push each other out: the first word after 50,000 tokens comes in 0.2 to
  0.3 s, where reading them takes 24. Another reply wrote 53 tokens a second while three came and went, and 55 alone (2027-01-01).

In the log, `returned` is how many of a request's `reused` tokens came back this way.

## The packed model

`goin pack` writes the weights as the cards want them, so a start takes half a minute. It doesn't copy the n-gram table:
`ngram.txt` has the way to it in the original checkpoint, relative to the packed folder. **Move both together.**

## When you change something

```sh
go vet ./... && go test ./...
GOIN_TEST_GPU=0 go test ./...   # with a card; it is GOIN_TEST_GPU, and without it the card's tests are skipped
```

- **Something shared between conversations:** `TestBeside` puts part of a reply between every two layers of a prompt and compares
  both bit for bit. Make it fail once, by sharing a buffer that must not be, to see that it looks where you changed.
- **Something in Muse Glimmer:** the tests on the real model are skipped unless `GOIN_TEST_MUSE` names its folder. `TestMuseReal`
  has it answer chats, and `tools/muse_check.py` compares every logit with the reference, a layer at a time. `TestDraftReal` expects the
  same replies with the drafter and without. `TestMuseTowerReal` does the pictures, with `tools/muse_vision_check.py`: the cosine
  was 0.99999. `TestMuseQuality` measures how far it is from the unquantized model, on the 417 conversations of Basalt's quality
  suite: a mean KL divergence of 0.0932, and the same likeliest token at 90.6% of 322,164 places (2026-12-28; 11 minutes). Each
  says at its top what else it wants to be told.
- **Something about speed:** measure on text the server hasn't seen, and that isn't one file repeated. Repetition kept the table's
  pages in memory, and hid the largest cost of reading for a day.
- **A kernel for the fast path:** measure quality, as above.

## Where the limits are

- A third request waits until one of two conversations is free. `-talks` holds more, if the cards have room.
- Between the cards everything goes through the host, about 5 ms each way for a full batch of Qwen4's.
- It runs the models in the README and no others. Sizes that the kernels can't take are refused at the start (`fits` in `upload.go`,
  and `newMuseCards`).
