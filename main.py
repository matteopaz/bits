import os
import sys
import logging

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


MODEL_ID = os.environ.get("MODEL_ID", "qwen/qwen3-8b")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "100000"))
SEED = int(os.environ.get("SEED", "1234"))
LR = float(os.environ.get("LR", "0.001"))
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
        "wikitext",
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
    return torch.tensor(ids[:max_tokens], dtype=torch.long)


def get_input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def total_tokens_for_length(n, block_size):
    total = 0
    for start in range(0, n - 1, block_size):
        end = min(start + block_size, n)
        if end - start < 2:
            break
        total += (end - start - 1)
    return total


@torch.no_grad()
def compute_nll(model, input_ids, block_size, device):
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


def compute_nll_and_grads(model, input_ids, block_size, device, params):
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


def format_grid(results, objects):
    headers = ["layer"]
    for obj in objects:
        headers.append(f"{obj}_ablated")
        headers.append(f"{obj}_retrained")
    rows = []
    for layer_idx in range(len(results)):
        row = [str(layer_idx)]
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
    if device == "cuda":
        try:
            import accelerate  # noqa: F401

            return AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", **kwargs)
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model.to(device)


def main():
    try:
        logger.info(
            f"Starting process with MODEL_ID={MODEL_ID}, MAX_TOKENS={MAX_TOKENS}, SEED={SEED}, LR={LR}"
        )
        logger.info("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

        logger.info("Loading model...")
        model = load_model(MODEL_ID)
        model.eval()
        model.config.use_cache = False

        logger.info("Loading dataset...")
        input_ids = load_wikitext_tokens(tokenizer, MAX_TOKENS)
        logger.info(f"Loaded {len(input_ids)} tokens.")

        max_pos = getattr(model.config, "max_position_embeddings", 2048) or 2048
        block_size = int(os.environ.get("BLOCK_SIZE", max_pos))
        block_size = max(2, min(block_size, input_ids.numel()))
        device = get_input_device(model)

        layers = get_layers(model)
        hidden_size = getattr(model.config, "hidden_size", None) or getattr(model.config, "d_model", None)

        logger.info(f"Starting analysis on {len(layers)} layers...")

        results = {i: {} for i in range(len(layers))}
        for layer_idx, layer in enumerate(layers):
            for obj_idx, obj in enumerate(OBJECTS):
                params = params_for_object(layer, obj, hidden_size)
                saved = randomize_half(params, SEED + layer_idx * 10 + obj_idx)
                orig_requires = set_requires_grad(model, params)
                ablated_nll = compute_nll_and_grads(model, input_ids, block_size, device, params)
                sgd_step_masked(saved, LR)
                restore_requires_grad(orig_requires)
                retrained_nll = compute_nll(model, input_ids, block_size, device)
                restore_params(saved)
                results[layer_idx][obj] = {"ablated": ablated_nll, "retrained": retrained_nll}
                logger.info(
                    f"layer {layer_idx} {obj} ablated={ablated_nll:.6f} retrained={retrained_nll:.6f}"
                )

        logger.info("Processing complete. Results:")
        print(format_grid(results, OBJECTS))

    except Exception:
        logger.exception("An unexpected error occurred")
        sys.exit(1)


if __name__ == "__main__":
    main()
