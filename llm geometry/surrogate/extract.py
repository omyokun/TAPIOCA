"""
Phase 1: Extract (x, y) activation pairs at each target layer
while running the MATH500-fine-tuned Llama on MMLU prompts.

Hooks `model.model.layers[ℓ]`:
  - input[0]  -> x_i (hidden state entering block ℓ)
  - output[0] -> y_i (hidden state leaving block ℓ)
"""
import os
import gc
import random
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as C

os.environ["HF_DATASETS_CACHE"] = C.HF_DATASETS_CACHE
os.environ.setdefault("HF_DATASETS_OFFLINE", "1") if C.HF_DATASETS_OFFLINE else "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1") if C.HF_HUB_OFFLINE else "0"

from datasets import load_dataset


def format_mmlu_prompt(item):
    letters = ["A", "B", "C", "D"]
    choices = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(item["choices"]))
    return (
        f"The following is a multiple choice question. "
        f"Output the letter of the correct answer.\n\n"
        f"Question: {item['question']}\n{choices}\nAnswer:"
    )


def load_mmlu_prompts(n, seed):
    ds = load_dataset(
        "cais/mmlu",
        C.MMLU_CONFIG,
        split=C.MMLU_SPLIT,
        cache_dir=C.HF_DATASETS_CACHE,
    )
    ds = ds.shuffle(seed=seed)
    n = min(n, len(ds))
    return [format_mmlu_prompt(ds[i]) for i in range(n)]


class ActivationCollector:
    """Accumulates (x, y) pairs per layer, with a hard cap via reservoir-style trimming."""

    def __init__(self, layer_ids, cap_per_layer):
        self.layer_ids = layer_ids
        self.cap = cap_per_layer
        self.xs = {l: [] for l in layer_ids}
        self.ys = {l: [] for l in layer_ids}
        self.counts = {l: 0 for l in layer_ids}

    def make_hook(self, layer_id):
        def hook(module, inputs, output):
            # inputs is a tuple; first element is hidden_states (B, T, D)
            x = inputs[0].detach()
            # output is a tuple for Llama decoder layers; first element is hidden_states
            y = output[0].detach() if isinstance(output, tuple) else output.detach()
            # flatten batch + seq -> (N, D), move to cpu fp16 to save memory
            x = x.reshape(-1, x.shape[-1]).to(torch.float16).cpu()
            y = y.reshape(-1, y.shape[-1]).to(torch.float16).cpu()
            self.xs[layer_id].append(x)
            self.ys[layer_id].append(y)
            self.counts[layer_id] += x.shape[0]
        return hook

    def finalize_and_save(self, out_dir):
        for l in self.layer_ids:
            X = torch.cat(self.xs[l], dim=0)
            Y = torch.cat(self.ys[l], dim=0)
            # Cap uniformly at random
            if X.shape[0] > self.cap:
                idx = torch.randperm(X.shape[0])[: self.cap]
                X, Y = X[idx], Y[idx]
            path = out_dir / f"layer_{l}.pt"
            torch.save({"x": X, "y": Y}, path)
            print(f"[layer {l:2d}] saved {X.shape[0]:>8,} pairs  dim={X.shape[-1]}  -> {path}")
            # free
            self.xs[l] = []
            self.ys[l] = []


def main():
    random.seed(C.RANDOM_SEED)
    torch.manual_seed(C.RANDOM_SEED)

    print(f"HF_DATASETS_CACHE={os.environ['HF_DATASETS_CACHE']}")
    print(f"HF_DATASETS_OFFLINE={os.environ['HF_DATASETS_OFFLINE']}")
    print(f"HF_HUB_OFFLINE={os.environ['HF_HUB_OFFLINE']}")

    print(f"Loading tokenizer + model from {C.MODEL_PATH} ...")
    tok = AutoTokenizer.from_pretrained(C.MODEL_PATH)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        C.MODEL_PATH,
        torch_dtype=getattr(torch, C.MODEL_DTYPE),
        device_map=C.DEVICE,
    )
    model.eval()

    # Sanity check layer indices
    n_layers = len(model.model.layers)
    for l in C.TARGET_LAYERS:
        assert 0 <= l < n_layers, f"Layer {l} out of range (model has {n_layers})"

    print(f"Preparing {C.NUM_PROMPTS} MMLU prompts ({C.MMLU_CONFIG}/{C.MMLU_SPLIT}) ...")
    prompts = load_mmlu_prompts(C.NUM_PROMPTS, C.RANDOM_SEED)

    collector = ActivationCollector(C.TARGET_LAYERS, C.MAX_TOKENS_PER_LAYER * 2)
    # we collect extra then subsample at save time

    handles = []
    for l in C.TARGET_LAYERS:
        h = model.model.layers[l].register_forward_hook(collector.make_hook(l))
        handles.append(h)

    try:
        with torch.no_grad():
            for i, prompt in enumerate(tqdm(prompts, desc="forward passes")):
                enc = tok(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=C.MAX_SEQ_LEN,
                ).to(model.device)
                _ = model(**enc)

                # Early exit if we've got enough data everywhere
                if all(c >= C.MAX_TOKENS_PER_LAYER for c in collector.counts.values()):
                    print(f"Cap reached after {i+1} prompts.")
                    break
    finally:
        for h in handles:
            h.remove()

    print("\nTotal tokens collected per layer (before cap):")
    for l in C.TARGET_LAYERS:
        print(f"  layer {l:2d}: {collector.counts[l]:,}")

    # Move model off GPU before writing, to free RAM for the concatenation
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("\nConcatenating and saving ...")
    collector.cap = C.MAX_TOKENS_PER_LAYER  # final cap
    collector.finalize_and_save(C.ACTIVATIONS_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
