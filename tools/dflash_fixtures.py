"""Makes testdata/muse-draft: a small random DFlash-2 drafter for the model in testdata/muse-int4, and what its authors' own code drafts.

    python dflash_fixtures.py TESTDATA DFLASH

DFLASH is a checkout of github.com/z-lab/dflash. The weights are stored as Meta's INT4 drafter has them.
"""
import importlib.util, json, os, sys
import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration, Qwen3Config
from muse_fixtures import GROUP, VISION, pack

torch.set_num_threads(4)
out, checkout = sys.argv[1:]
spec = importlib.util.spec_from_file_location("dflash_model", os.path.join(checkout, "dflash", "model.py"))
dflash = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dflash)

BLOCK, TAPS = 6, [0, 1]
CONFIG = dict(vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=4,
              head_dim=32, rms_norm_eps=1e-5, hidden_act="silu", attention_bias=False, tie_word_embeddings=False, is_causal=False,
              max_position_embeddings=4096, sliding_window=9, use_sliding_window=True, max_window_layers=3,
              layer_types=["sliding_attention"] * 3, rope_parameters=dict(rope_type="default", rope_theta=500000.0), num_target_layers=2,
              dflash_config=dict(block_size=BLOCK, mask_token_id=3, target_layer_ids=TAPS, conv_kernel_size=2, conv_group_size=16,
                                 selector_rank=32, selector_top_k=4))
ROUNDS = [1, 5, 6, 12, 23]  # how much of the ids is read before each draft


def target():
    """The model of testdata/muse-int4, from its files."""
    d = os.path.join(out, "muse-int4")
    with open(os.path.join(d, "config.json")) as f:
        text = json.load(f)["text_config"]
    cfg = MuseGlimmerConfig(text_config=text, vision_config=VISION, image_token_id=3, video_token_id=4)
    cfg._attn_implementation = "eager"
    model, stored = MuseGlimmerForConditionalGeneration(cfg).eval(), load_file(os.path.join(d, "model.safetensors"))
    for key, p in model.state_dict(keep_vars=True).items():
        if "vision" in key or not isinstance(p, torch.nn.Parameter):
            continue
        if key in stored:
            p.data = stored[key].float()
            continue
        q = stored[key + "_packed"]
        codes = torch.stack([q & 15, q >> 4], -1).view(q.shape[0], -1, GROUP).float()
        value = (codes + stored[key + "_offset"].float()[..., None]) * stored[key + "_scale"].float()[..., None]
        p.data = value.view(q.shape[0], -1).to(torch.bfloat16).float()
    return model


def main():
    big = target()
    with open(os.path.join(out, "muse-int4", "golden.json")) as f:
        ids = torch.tensor([json.load(f)["ids"]])
    embed, head = big.get_input_embeddings().weight, big.get_output_embeddings()
    with torch.no_grad():
        states = big(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
    if not torch.equal(states[0], big.get_input_embeddings()(ids)):
        sys.exit("the first hidden state isn't the embedding")
    # The last hidden state that transformers gives is after the final norm: the drafter's is before it.
    after = {}
    hooks = [y.register_forward_hook(lambda m, a, r, i=i: after.update({i: r[0] if isinstance(r, tuple) else r}))
             for i, y in enumerate(big.model.language_model.layers)]
    with torch.no_grad():
        big(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    context = torch.cat([after[i] for i in TAPS], -1)
    for seed in range(200):
        torch.manual_seed(seed)
        model, g, stored = dflash.DFlash2DraftModel(Qwen3Config(**CONFIG)).eval(), torch.Generator().manual_seed(seed), {}
        for key, p in model.state_dict(keep_vars=True).items():
            if not isinstance(p, torch.nn.Parameter):
                continue
            n = torch.randn(p.shape, generator=g)
            name = key.removesuffix(".weight") if "codebook" in key else key
            if "codebook" in key:
                w = 1.2 * n
            elif "base_kernel" in key:
                w = 0.4 * n + torch.tensor([1.0, 0.3]).view(1, 2, 1)
            elif p.dim() == 1:
                w = 1 + 0.3 * n
            else:
                w = n * (1.5 / p.shape[-1] ** 0.5)
            if p.dim() == 2 and "conv" not in key and "selector" not in key:
                parts, p.data = pack(w)
                stored.update({name + suffix: v.contiguous() for suffix, v in parts.items()})
            else:
                stored[name] = w.to(torch.bfloat16)
                p.data = stored[name].float()
        cache, rounds, gap, chosen, read = dflash._make_cache(model.config, BLOCK), [], 9.0, 0, 0
        with torch.no_grad():
            for start in ROUNDS:
                block = torch.full((1, BLOCK), 3)
                block[0, 0] = ids[0, start]
                hidden = model(target_hidden=context[:, read:start], noise_embedding=torch.nn.functional.embedding(block, embed),
                               position_ids=torch.arange(read, start + BLOCK)[None], past_key_values=cache, use_cache=True)[:, 1:]
                dflash._crop_to(cache, start)
                read = start
                logits = model.compute_logits(hidden, head)
                path = model.candidate_selector.select(hidden, logits, block[:, 0], 0.0)[0]
                s, before = model.candidate_selector, block[0, 0]
                for i in range(BLOCK - 1):
                    u, c = logits[0, i].topk(5)
                    score = u[:4] + (s.predecessor_codebook(before) * s.hidden_projection(hidden[0, i]) * s.successor_codebook(c[:4])).sum(-1)
                    two = score.topk(2).values
                    gap, before = min(gap, (two[0] - two[1]).item(), (u[3] - u[4]).item()), path[0, i]
                    chosen += int(path[0, i] != c[0])
                rounds.append(dict(start=start, path=path[0].tolist(), logits=[[float(f"{v:.8g}") for v in r] for r in logits[0].tolist()]))
        if gap > 1e-3 and 5 <= chosen <= 20:
            break
        print(f"seed {seed} skipped, closest choice {gap:.2g}, {chosen} not the drafter's first")
    else:
        sys.exit("no usable seed")
    d = os.path.join(out, "muse-draft")
    os.makedirs(d, exist_ok=True)
    save_file(stored, os.path.join(d, "model.safetensors"))
    conf = dict(architectures=["DFlash2DraftModel"], model_type="qwen3", **CONFIG,
                quantization_config=dict(quant_method="fractional_q4", group_size=GROUP))
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(conf, f, indent=1)
    with open(os.path.join(d, "golden.json"), "w") as f:
        json.dump(dict(made_by=f"tools/dflash_fixtures.py, transformers {transformers.__version__}, seed {seed}", rounds=rounds), f)
    print(f"seed {seed}, closest choice {gap:.2g}, {chosen} of {len(ROUNDS) * (BLOCK - 1)} not the drafter's first, "
          f"max |logit| {max(abs(v) for r in rounds for row in r['logits'] for v in row):.3g}")


main()
