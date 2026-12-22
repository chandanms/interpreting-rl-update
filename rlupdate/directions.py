"""Singular directions of the weight update, and the random controls."""
from __future__ import annotations

import hashlib

import torch

from .checkpoints import D_MODEL, N_LAYERS
from .paths import RESULTS

ATTENTION = tuple(f"self_attn.{k}_proj" for k in "qkvo")
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
KINDS = {"mlp": MLP, "all": ATTENTION + MLP}
WRITES = ("self_attn.o_proj", "mlp.down_proj")  # these write to the residual stream; the others read from it
BASES = RESULTS / "directions" / "bases.pt"


def matrices(scope: str = "all"):
    return [(f"{l}.{kind}", f"model.layers.{l}.{kind}.weight") for l in range(N_LAYERS) for kind in KINDS[scope]]


def writes(tag: str) -> bool:
    return tag.split(".", 1)[1] in WRITES


def project(dw, q, tag):
    """Project an update onto the residual-stream directions in the columns of q."""
    return q @ (q.T @ dw) if writes(tag) else (dw @ q) @ q.T


def random_basis(tag: str, n: int, k: int) -> torch.Tensor:
    """k orthonormal random directions in n dimensions, seeded by name so every script draws the same ones."""
    seed = int(hashlib.md5(tag.encode()).hexdigest()[:8], 16)
    return torch.linalg.qr(torch.randn(n, k, generator=torch.Generator().manual_seed(seed)))[0]


def load_bases() -> dict:
    """tag -> Q (leading residual-stream singular vectors), s, k (directions kept), fro, fro_kept."""
    if not BASES.exists():
        raise SystemExit("The directions have not been selected yet. Run scripts/09_select_directions.py first.")
    return torch.load(BASES)


# ------------------------------------------------------------------ parts of an update
def selected(dw, b, tag):
    """The directions that stand out above the rounding baseline."""
    return project(dw, b["Q"][:, :b["k"]].to(dw.device), tag)


def rest(dw, b, tag):
    return dw - selected(dw, b, tag)


def top(k, rescale=False):
    """The k leading directions; optionally scaled up to the size of the full update."""
    def part(dw, b, tag):
        p = project(dw, b["Q"][:, :k].to(dw.device), tag)
        return p * (b["fro"] / float(p.norm())) if rescale else p
    return part


def random_subspace(k):
    """The update seen through k random residual-stream directions."""
    return lambda dw, b, tag: project(dw, random_basis(f"{tag}|{k}", D_MODEL, k).to(dw.device), tag)


def random_directions(seed=0):
    """Random input and output directions with the singular values of the selected ones."""
    def part(dw, b, tag):
        name, k = tag if seed == 0 else f"{tag}|s{seed}", b["k"]
        left = random_basis(f"{name}|L", dw.shape[0], k).to(dw.device)
        right = random_basis(f"{name}|R", dw.shape[1], k).to(dw.device)
        return (left * b["s"][:k].to(dw.device)) @ right.T
    return part


def scaled(dw, b, tag):
    """The whole update shrunk by the share of its squared size that the selected directions hold."""
    return dw * (round(D_MODEL * (b["fro_kept"] / b["fro"]) ** 2) / D_MODEL)
