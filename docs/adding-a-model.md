# Adding a chat model

goin has two chat models, and each has an engine of its own. That is on purpose: they have little in common but the products of
matrices, and code that fits both would fit neither well. What is around the engines is shared. This is what the second one took,
in the order that worked. [How goin works](how-it-works.md) has the parts.

[Open an issue](https://github.com/alixanderthegreat/goin/issues) first. A model is a lot to look after, so we take few: tell us what it
does that these two don't, whether its license lets us, and which cards it fits on.

Each step below is a pull request by itself, and leaves goin working. **Don't start one before the last is held to a
reference.** A model with a mistake in it still writes fluent text, so reading its replies doesn't show whether it is right.

## 1. The model on the CPU, slow and right

- **Make small random models** with the reference code, usually Hugging Face's transformers: a few layers of every kind, widths
  that differ from each other, and a window that is passed several times. Save the logits it gives for some tokens.
  `tools/muse_fixtures.py` does this, and `testdata/muse` is what came out.
- **Read the config strictly.** Refuse every value that you haven't written code for (`museConfig` in `muse.go`). A checkpoint that
  is almost the right one must not load.
- **Write the engine**, one token at a time, and hold it to those logits (`TestMuseGolden`).
- **See the test fail.** `TestMuseGoldenBites` changes the model a little and expects another result. Without that, a loose limit
  passes everything.
- **Look for what the reference leaves out.** Compare the keys in the real `config.json` with those the reference reads. For Muse
  Glimmer's pictures it ignored two, and followed an older model.

`goin run` then works, with token ids for text. Tell its `run` in `main.go` about the new type.

## 2. Text: the format

The server knows a model's way of writing as a `format` (`chat.go`):

| Part | What it is |
|---|---|
| `prompt` | makes the tokens of a conversation, and says where the system prompt ends |
| `reader` | gives a `replyReader`, which takes a reply token by token and says what is thought, call or answer, and which tokens may come next |
| `sampler` | the temperature and so on that the model was made for |
| `least` | how many tokens of thought it gets when a caller wants none, if it can't do without |

- **Compare with the checkpoint's own** `tokenizer.json` and `chat_template.jinja`, on odd texts too: other scripts, broken UTF-8,
  long runs of spaces (`tools/muse_text_fixtures.py`).
- **Text must not become a control token.** Whoever writes `<|eot|>` in a message has written seven characters, and ended nothing.
- **A tool's description and a file's content come from strangers**, as does what the model writes. Broken calls are shown as text,
  not lost.

## 3. The real weights

If the checkpoint is already int4, read it as it is: a model trained that way loses by being quantized again. If not, `goin pack`
is where that happens.

Run the real model on the CPU for a few chats and compare every logit with the reference. It is slow, and it doesn't fit in memory
unpacked, so `tools/muse_check.py` runs the reference one layer at a time.

## 4. The cards, one token at a time

- **Start from `board.go`**, which opens a card, and has its memory, uploads and f16 products.
- **Look for a kernel before writing one.** `cuda/kernels` has over twenty files, and `cuda/kernels.go` says which model uses what.
  [NOTICE](../NOTICE) has to say where a new one is from.
- **A `.cu` has to be compiled** to the `.ptx` beside it, for `compute_80`. We use NVRTC 12.9. An older driver may refuse what a newer
  compiler makes.
- **Compare with the CPU engine**, on the small models, with `exact` set and without (`TestMuseCard`).

## 5. Several conversations, and the server

A conversation on the cards is an `engine` (`reuse.go`):

| Method | What it does |
|---|---|
| `feed` | reads tokens, and gives the logits after the last if asked to |
| `save`, `restore` | make a mark and go back to it |
| `reset` | starts over |
| `place` | says which pages of the pool are the conversation's |
| `show` | hands over the pictures in a prompt |

If it can often go back without a mark, give it `back(n)` as well, which says whether it can to its first n tokens. `pages.go` keeps the table of pages, and `pipe.go`
runs batches on all cards at once.

Then add a case to `loadChat` in `start.go`, which picks the engine by the config's `model_type`. From there on callers can use it.

**Test two conversations at once**, layer by layer: `TestMuseTogether` does what `TestBeside` does for Qwen4. Anything on a card that
outlives a layer and isn't the conversation's own will spoil the other one.

## 6. Speed

Measure first: `goin bench` on the real model, and a profile of one batch. What paid for Muse Glimmer, the most first:

1. **Reading a prompt in batches**, with products and attention on the tensor cores. Long prompts became six times faster by the
   second alone.
2. **Guessing**, by copying from the conversation and with a drafter: from 23 tokens a second to 46 in prose, and 220 in code. An
   engine that can check guesses is also a `checker` (`draft.go`).
3. **Reading weights in whole cache lines**, which made one token at a time 1.6 times as fast.

Both cards at work on the same layer didn't pay. Between ours, on PCIe 3.0 x8, passing the parts on cost more than it saved.

Say what you gave up for speed, and measure what it costs in quality.

## 7. Pictures

A model has its own `lens` (the size of a patch and of a token) and `eyes` (how a picture is shrunk and cut), in `picture.go`. The
tower goes on the first card. Compare it with the reference on the real weights too, and on pictures that aren't square.

## 8. Ask it what people ask

Everything above can be right, and the model still answer badly behind the server. Muse Glimmer did, and only real
requests showed it:

- With thinking off it repeated the question. It needs a little thought.
- It wrote its plans to somebody who doesn't exist, and they came out as the answer.
- With a grammar that allowed no space after JSON's colons, it filled the fields with punctuation.
- With `max_tokens` at 8, thoughts used them up, and the answer was empty.

So try it with thinking on and off, tools, a grammar, small limits, long prompts with something hidden in them, and two callers at
once.

## 9. Say so

Add it to the README's tables with its speeds from `goin bench`, how much room it takes and what it doesn't do, and to
[How goin works](how-it-works.md) with whatever surprised you.
