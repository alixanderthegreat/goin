# How goin works

For whoever changes goin next: what the parts are, why they are as they are, and how to tell that a change is right. How to run
it is in the [README](../README.md). The speeds here were measured on 2026-12-23 with Qwen4-35B-A3B on two RTX 5060 Ti (16 GB,
PCIe 3.0 x8), 20 layers on each.

## The life of a request

1. **`serve.go`** (started by `start.go`) checks the request, and **`chat.go`** and **`token.go`** turn the conversation into
   tokens, as Qwen's own chat template would. Every request brings its whole conversation.
2. **`talks.go`** picks one of the conversations it holds (two by default): the one that leaves least to read and loses least.
   When all are in use, the request waits.
3. **`reuse.go`** compares the tokens with those already on the cards, goes back to where they part, and reads only the rest.
4. **`gpus.go`**, **`gpu.go`** and **`batch.go`** read those in batches of up to 1,024 tokens, through all layers,
   one card after the other.
5. **`sample.go`** picks a token from the logits, among those that **`grammar.go`** allows if the request has a grammar.
   **`draft.go`** and **`mtp.go`** guess what follows, and one pass checks all the guesses.
6. `serve.go` streams the text, and writes one line to the log: counts and times, never what was said.

Whisper (`speech.go`, `transcribe.go`, `whisper.go`, `sound.go`), the embedder and the reranker (`encoder.go`, `embed.go`,
`rerank.go`) and the picture tower (`vision.go`, `picture.go`, `video.go`) are beside this path, each with its own kernels. What they all need of a card, its
memory, uploads and f16 products, is in `board.go`.

## The model

Qwen4-35B-A3B has 40 layers. Each has a mixer of tokens and then a mixture of experts:

- **30 linear layers** keep a state of fixed size. It can't be cut short: to go back, you need a copy from before.
- **10 sparse attention layers** keep keys and values for every token. An index scores blocks of tokens, and only the best blocks
  are looked at, so a long conversation costs little more than a short one. These can be cut anywhere, since they are by position.
- **An n-gram table** of 41 GB is looked up once a token, by the last few tokens: 16 rows of 256 bytes. It stays on the disk.
- **One more layer** (`mtp`) was trained to guess the tokens after the next.

## Two engines

**The CPU engine** (`model.go`, `attention.go`, `kernels.go`) is there to be right. `testdata/` has small random models with the
logits that Hugging Face's own code gives for them, and this engine is held to those.

Muse Glimmer has an engine of its own, `muse.go`, and for the cards `muse_gpu.go` and `muse_seq.go`, its conversations. A token
gets the same bits there whatever batch it is read in: its attention goes over fixed stretches of 1,024 tokens, each on its own,
which are then put together in order. The engine reads Meta's int4 weights as they are: a code of 4 bits each, and a scale and an
offset for every 256. `tools/muse_fixtures.py` made its test models.
The model keeps nothing of a token but its keys and values. So a conversation can go back to any token without a mark, and a request
reads only from the first token that differs. All layers keep all keys and values, 53 KB a token, though three in four look back
only 2,048 tokens: that is what makes going back free.
Its guesses come from a second model, Meta's DFlash-2 drafter: `dflash.go` on the CPU, held to its authors' own code
(`tools/dflash_fixtures.py`), and `dflash_gpu.go` on the cards. It reads what five of the big model's layers made of each token, and
from that and the last token guesses 15 more in one pass, all at once and not one by one. Then it picks a path: for each place the
one of its best 16 that suits the token before it. It sits beside the head, which both use, on the last card. Every card
makes its layers' part of what the drafter reads and passes on the sum, so that this costs no more than the state itself. It takes its
inputs in int8, though it was made for f16: that costs it about 2% of its right guesses, and spares a kernel. Its keys and values are in a ring of
4,160 tokens a conversation. After a longer way back it guesses worse for a while, and nothing else changes.
On the 30B a check of 15 tokens takes 41 ms, where one alone takes 38, and a guess takes 10. 2 to 15 tokens come of each.
What limits a product of a few rows is only how fast the card reads the weights, if the kernel reads whole cache lines of 128 bytes
and fetches the next while it works: with half lines, it took 1.6 times as long.
Its words are in four files: `muse_token.go` cuts text into tokens, `muse_prompt.go` writes a chat as Meta's template does,
`muse_tools.go` has what the template says of tools and reads the calls, and `muse_reply.go` takes the model's messages apart. They
are compared with what the tokenizer.json and chat_template.jinja that Meta ships give for the same texts and chats
(`tools/muse_text_fixtures.py`).
Its pictures go through a tower of its own on the first card, `muse_vision.go`, 50 layers that see patches of 14x14 pixels. In most
of them a patch looks only at its window of 32x32 patches. The weights stay there in Meta's int4 and int8, 1.7 GB, and
each product unpacks its own to f16 just before, which takes a tenth of a millisecond. 10,560 patches take 1.4 seconds, near what
the f16 tensor cores can do: attention over all of them 16 ms a layer, and the products 20. transformers 5.26 follows Muse Glimmer 1.0 here, and ignores two keys of 1.5's config.json:
where a patch reads the table of places, and that a video's patches are averaged 2x2 first. Without them the
places in a picture that isn't square are mixed up, and a video's tokens aren't those the model was trained on. Meta's own code for ExecuTorch has both, so `tools/muse_vision_fixtures.py`
adds them to the reference. `TestMuseTowerReal` compares the real tower with it (`tools/muse_vision_check.py`): the cosine is 0.99999.
The server knows a model's way of writing as a `format`: how to write a prompt, how to read a reply, and what may come next where a
reply isn't answering.
`TestDraftReal` has the real model answer chats with the drafter and without, and expects the same replies.
`TestMuseReal` has it answer chats, and `tools/muse_check.py` compares every logit with the reference, a layer at a time.

**The GPU engine** (`gpus.go`, `gpu.go`, `batch.go`, `upload.go`) is there to be fast. Its tests make random models and compare with the CPU
engine. So a wrong kernel is caught without the 35B, on any card.

`cuda/` calls the driver without cgo and loads kernels that were compiled beforehand (`.ptx`, with the source beside each as `.cu`).
Most come from our fork of goinfer, all but one unchanged ([NOTICE](../NOTICE) says who wrote which). After a change to a `.cu`, its `.ptx` has to be compiled again: nothing does that for you.

**What is in which precision:** weights int4, with a 16-bit scale for every 32; inputs of a product int8; keys and values 16-bit
floats. `exact` in the code means unquantized inputs and a 32-bit cache. Only tests use it.

## Same bits, or as good

This decides how a change is tested:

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
- **Something about speed:** measure on text the server hasn't seen, and that isn't one file repeated. Repetition kept the table's
  pages in memory, and hid the largest cost of reading for a day.
- **A kernel for the fast path:** measure quality, as above.

## Where the limits are

- A third request waits until one of two conversations is free. `-talks` holds more, if the cards have room.
- Between the cards everything goes through the host, about 5 ms each way for a full batch.
- It runs the models in the README and no others. Sizes that the kernels can't take are refused at the start (`fits` in `upload.go`).
