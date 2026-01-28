import os
import sys
import logging
import math

import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


MODEL_ID = os.environ.get("MODEL_ID", "qwen/qwen3-14b")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "100000"))
OUTFILE = os.environ.get("OUTFILE", "results.txt")
OUT_PLOT_ABLATED = os.environ.get("OUT_PLOT_ABLATED", "results_heatmap_ablated.png")
OUT_PLOT_RETRAINED = os.environ.get("OUT_PLOT_RETRAINED", "results_heatmap_retrained.png")
ABLATE_EVERY = int(os.environ.get("ABLATE_EVERY", "4"))
MAX_BLOCK_SIZE = int(os.environ.get("MAX_BLOCK_SIZE", "2048"))
SEED = int(os.environ.get("SEED", "1234"))
LR = float(os.environ.get("LR", "0.025"))
OBJECTS = ("mlp", "attn_up", "attn_down")


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError("Unable to locate transformer layers")


def get_mlp(layer):
    for attr in ("mlp", "ffn", "feed_forward"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    for name, module in layer.named_modules():
        lname = name.lower()
        if lname in ("mlp", "ffn", "feed_forward"):
            return module
    raise ValueError("Unable to locate MLP module in layer")


def get_attn(layer):
    for attr in ("self_attn", "attn", "attention"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    for name, module in layer.named_modules():
        if "attn" in name.lower():
            return module
    raise ValueError("Unable to locate attention module in layer")


def linear_weights(module):
    params = []
    for sub in module.modules():
        if isinstance(sub, torch.nn.Linear):
            params.append(sub.weight)
    if not params:
        raise ValueError("No linear weights found")
    return params


def attn_linear_weights(attn, kind, hidden_size):
    up_keys = ("q_proj", "k_proj", "v_proj", "qkv", "in_proj", "c_attn", "wq", "wk", "wv", "wqkv")
    down_keys = ("o_proj", "out_proj", "c_proj", "wo")
    by_name = {}
    for name, sub in attn.named_modules():
        if isinstance(sub, torch.nn.Linear):
            by_name[name.lower()] = sub

    def match(keys):
        return [m.weight for n, m in by_name.items() if any(k in n for k in keys)]

    up = match(up_keys)
    down = match(down_keys)
    if not up and not down and hidden_size is not None:
        for sub in by_name.values():
            if sub.out_features != hidden_size or sub.in_features != hidden_size:
                up.append(sub.weight)
            else:
                down.append(sub.weight)

    if kind == "attn_up":
        if not up:
            raise ValueError("No attention up-projection weights found")
        return up
    if kind == "attn_down":
        if not down:
            raise ValueError("No attention down-projection weights found")
        return down
    raise ValueError(f"Unknown attention kind: {kind}")


def params_for_object(layer, obj, hidden_size):
    if obj == "mlp":
        return linear_weights(get_mlp(layer))
    if obj in ("attn_up", "attn_down"):
        return attn_linear_weights(get_attn(layer), obj, hidden_size)
    raise ValueError(f"Unknown object: {obj}")


def randomize_half(params, seed):
    torch.manual_seed(seed)
    saved = []
    with torch.no_grad():
        for param in params:
            if param.dim() < 2:
                continue
            mask = torch.rand(param.shape, device=param.device) < 0.5
            orig = param[mask].detach().clone()
            mu = param.float().mean().item()
            sigma = param.float().std().item()
            if sigma == 0.0:
                sigma = 1e-6
            new_vals = torch.randn(orig.shape, device=param.device, dtype=param.dtype) * sigma + mu
            param[mask] = new_vals
            saved.append((param, mask, orig))
    return saved


def restore_params(saved):
    with torch.no_grad():
        for param, mask, orig in saved:
            param[mask] = orig


def load_wikitext_tokens(tokenizer, max_tokens):
    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-103-raw-v1",
        split="train",
        streaming=True,
    )
    ids = []
    for row in dataset:
        text = row.get("text", "")
        if not text or text.isspace():
            continue
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not tokens:
            continue
        remaining = max_tokens - len(ids)
        if remaining <= 0:
            break
        if len(tokens) > remaining:
            ids.extend(tokens[:remaining])
            break
        ids.extend(tokens)
    if len(ids) != max_tokens:
        raise ValueError(f"Only collected {len(ids)} tokens")
    # Keep tokens on CPU to avoid large GPU allocations for long sequences.
    return torch.tensor(ids[:max_tokens], dtype=torch.long)


def total_tokens_for_length(n, block_size):
    total = 0
    for start in range(0, n - 1, block_size):
        end = min(start + block_size, n)
        if end - start < 2:
            break
        total += (end - start - 1)
    return total


@torch.no_grad()
def compute_nll(model, input_ids, block_size):
    total_nll = 0.0
    n = input_ids.numel()
    for start in range(0, n - 1, block_size):
        end = min(start + block_size, n)
        if end - start < 2:
            break
        chunk = input_ids[start:end].unsqueeze(0).to(device)
        outputs = model(chunk, labels=chunk)
        n_tokens = chunk.size(1) - 1
        total_nll += outputs.loss.item() * n_tokens
    total_tokens = total_tokens_for_length(n, block_size)
    return total_nll / total_tokens


def compute_nll_and_grads(model, input_ids, block_size, params):
    total_nll = 0.0
    n = input_ids.numel()
    total_tokens = total_tokens_for_length(n, block_size)
    for param in params:
        param.grad = None
    for start in range(0, n - 1, block_size):
        end = min(start + block_size, n)
        if end - start < 2:
            break
        chunk = input_ids[start:end].unsqueeze(0).to(device)
        outputs = model(chunk, labels=chunk)
        n_tokens = chunk.size(1) - 1
        loss = outputs.loss
        total_nll += loss.item() * n_tokens
        scaled_loss = loss * (n_tokens / total_tokens)
        scaled_loss.backward()
    return total_nll / total_tokens


def set_requires_grad(model, train_params):
    train_ids = {id(p) for p in train_params}
    original = []
    for param in model.parameters():
        original.append((param, param.requires_grad))
        param.requires_grad = id(param) in train_ids
    return original


def restore_requires_grad(original):
    for param, requires_grad in original:
        param.requires_grad = requires_grad


def sgd_step_masked(saved, lr):
    with torch.no_grad():
        for param, mask, _orig in saved:
            if param.grad is None:
                continue
            param[mask] -= lr * param.grad[mask]

def nll_to_ppl(nll):
    return math.exp(nll)


def format_grid(results, objects, baseline_ppl):
    headers = ["layer", "baseline_ppl"]
    for obj in objects:
        headers.append(f"{obj}_ablated")
        headers.append(f"{obj}_retrained")
    rows = []
    for layer_idx in sorted(results.keys()):
        row = [str(layer_idx)]
        row.append(f"{baseline_ppl:.6f}")
        for obj in objects:
            row.append(f"{results[layer_idx][obj]['ablated']:.6f}")
            row.append(f"{results[layer_idx][obj]['retrained']:.6f}")
        rows.append(row)
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = []
    lines.append(" | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    lines.append("-+-".join("-" * w for w in widths))
    for row in rows:
        lines.append(" | ".join(row[i].ljust(widths[i]) for i in range(len(row))))
    return "\n".join(lines)


def load_model(model_id):
    kwargs = {"dtype": torch.bfloat16, "device_map": device}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.to(device)
    return model

def build_heatmaps(results, objects, baseline_ppl):
    rows = sorted(results.keys())
    col_labels = [obj for obj in objects]
    ablated_data = np.zeros((len(rows), len(col_labels)), dtype=np.float32)
    retrained_data = np.zeros((len(rows), len(col_labels)), dtype=np.float32)
    for i, layer_idx in enumerate(rows):
        for col, obj in enumerate(objects):
            ablated_ppl = results[layer_idx][obj]["ablated"]
            retrained_ppl = results[layer_idx][obj]["retrained"]
            ablated_pct = (ablated_ppl - baseline_ppl) / baseline_ppl * 100.0
            retrained_pct = (retrained_ppl - ablated_ppl) / ablated_ppl * 100.0
            ablated_data[i, col] = ablated_pct
            retrained_data[i, col] = retrained_pct
    return rows, col_labels, ablated_data, retrained_data


def plot_heatmap(rows, col_labels, data, outfile, title, cbar_label, cmap="plasma", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(col_labels)), max(4, 0.35 * len(rows))))
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([str(r) for r in rows])
    ax.set_xlabel("Ablation")
    ax.set_ylabel("Layer")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def main():
    try:
        logger.info(
            f"Starting process with MODEL_ID={MODEL_ID}, MAX_TOKENS={MAX_TOKENS}, SEED={SEED}, LR={LR}"
        )
        logger.info("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
        # Removed device argument, not supported for tokenizer

        logger.info("Loading model...")
        model = load_model(MODEL_ID)
        model.config.use_cache = False

        logger.info("Loading dataset...")
        input_ids = load_wikitext_tokens(tokenizer, MAX_TOKENS)
        logger.info(f"Loaded {len(input_ids)} tokens.")

        max_pos = getattr(model.config, "max_position_embeddings", 2048) or 2048
        default_block = min(max_pos, MAX_BLOCK_SIZE)
        block_size = int(os.environ.get("BLOCK_SIZE", default_block))
        block_size = max(2, min(block_size, MAX_BLOCK_SIZE, input_ids.numel()))

        layers = get_layers(model)
        hidden_size = getattr(model.config, "hidden_size", None) or getattr(model.config, "d_model", None)

        logger.info(f"Starting analysis on {len(layers)} layers (ablating every {ABLATE_EVERY}).")

        logger.info("Computing baseline (unmodified) NLL...")
        baseline_nll = compute_nll(model, input_ids, block_size)
        baseline_ppl = nll_to_ppl(baseline_nll)
        logger.info(f"baseline_nll={baseline_nll:.6f} baseline_ppl={baseline_ppl:.6f}")

        results = {i: {} for i in range(len(layers)) if i % ABLATE_EVERY == 0}
        for layer_idx, layer in enumerate(layers):
            if layer_idx % ABLATE_EVERY != 0:
                continue
            for obj_idx, obj in enumerate(OBJECTS):
                params = params_for_object(layer, obj, hidden_size)
                saved = randomize_half(params, SEED + layer_idx * 10 + obj_idx)
                orig_requires = set_requires_grad(model, params)
                ablated_nll = compute_nll_and_grads(model, input_ids, block_size, params)
                sgd_step_masked(saved, LR)
                restore_requires_grad(orig_requires)
                retrained_nll = compute_nll(model, input_ids, block_size)
                restore_params(saved)
                results[layer_idx][obj] = {
                    "ablated": nll_to_ppl(ablated_nll),
                    "retrained": nll_to_ppl(retrained_nll),
                }
                logger.info(
                    f"layer {layer_idx} {obj} ablated_ppl={results[layer_idx][obj]['ablated']:.6f} "
                    f"retrained_ppl={results[layer_idx][obj]['retrained']:.6f}"
                )

        output = []
        output.append(f"MODEL_ID={MODEL_ID}")
        output.append(f"MAX_TOKENS={MAX_TOKENS}")
        output.append(f"BLOCK_SIZE={block_size}")
        output.append(f"MAX_BLOCK_SIZE={MAX_BLOCK_SIZE}")
        output.append(f"SEED={SEED}")
        output.append(f"LR={LR}")
        output.append(f"ABLATE_EVERY={ABLATE_EVERY}")
        output.append(f"baseline_ppl={baseline_ppl:.6f}")
        output.append("")
        output.append(format_grid(results, OBJECTS, baseline_ppl))
        output_text = "\n".join(output)

        logger.info("Processing complete. Results:")
        print(output_text)
        with open(OUTFILE, "w", encoding="utf-8") as handle:
            handle.write(output_text + "\n")
        logger.info(f"Wrote results to {OUTFILE}")

        rows, col_labels, ablated_data, retrained_data = build_heatmaps(results, OBJECTS, baseline_ppl)
        plot_heatmap(
            rows,
            col_labels,
            ablated_data,
            OUT_PLOT_ABLATED,
            "Ablated vs Baseline",
            "% change in perplexity vs baseline",
        )
        logger.info(f"Wrote heatmap to {OUT_PLOT_ABLATED}")
        plot_heatmap(
            rows,
            col_labels,
            retrained_data,
            OUT_PLOT_RETRAINED,
            "Retrained vs Ablated",
            "% change in perplexity vs ablated",
        )
        logger.info(f"Wrote heatmap to {OUT_PLOT_RETRAINED}")

    except Exception:
        logger.exception("An unexpected error occurred")
        sys.exit(1)


if __name__ == "__main__":
    main()
