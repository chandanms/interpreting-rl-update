"""The OLMo 2 1B checkpoints, pinned by commit, and helpers to load them."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before CUDA starts

import numpy as np
import torch
from huggingface_hub import snapshot_download

from .paths import DATA, MODELS

SFT, BEFORE, AFTER = "sft", "dpo", "rl1_step_2600"
CHECKPOINTS = {c["name"]: c for c in json.loads((DATA / "checkpoints.json").read_text())}

N_LAYERS, D_MLP, D_MODEL = 16, 8192, 2048
N_NEURONS = N_LAYERS * D_MLP  # a neuron's flat index is layer * D_MLP + neuron

WEIGHTS = ["*.json", "*.safetensors", "*.bin", "*.txt", "*.model", "tokenizer*"]
TOKENIZER = ["tokenizer*", "special_tokens_map.json", "vocab*", "merges.txt", "config.json",
             "generation_config.json", "chat_template*"]


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_determinism(seed: int = 0, threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(threads)


def path_of(name: str, tokenizer_only: bool = False) -> Path:
    """Local snapshot of a checkpoint, downloaded on first use."""
    c = CHECKPOINTS[name]
    return Path(snapshot_download(c["repo"], revision=c["commit"], cache_dir=MODELS / "hub",
                                  allow_patterns=TOKENIZER if tokenizer_only else WEIGHTS))


def load_tokenizer():
    """All checkpoints share one tokenizer and chat template; DPO's copy is used throughout."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path_of(BEFORE, tokenizer_only=True))


def load_model(name: str, dtype=torch.float32, to=None):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path_of(name), dtype=dtype, attn_implementation="eager").eval()
    cfg = model.config
    if (cfg.num_hidden_layers, cfg.intermediate_size, cfg.hidden_size) != (N_LAYERS, D_MLP, D_MODEL):
        raise RuntimeError(f"{name}: unexpected architecture")
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(to or device())


def load_state_dict(name: str) -> dict[str, torch.Tensor]:
    """The published bf16 tensors, unchanged."""
    d = path_of(name)
    if (d / "model.safetensors").exists():
        from safetensors.torch import load_file
        return load_file(d / "model.safetensors")
    return torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)


def mlps(model) -> list:
    return [layer.mlp for layer in model.model.layers]


def free_gpu() -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
