"""Runbook corpus + in-process FAISS retrieval (lookup_runbook backend).

Runbooks are embedded at startup with a deterministic local embedder and
indexed with FAISS (inner product on L2-normalized vectors = cosine). The
embedder is deliberately dependency-light and deterministic so the eval can
run under record-replay in CI; swap in a real embedding model by
reimplementing Embedder.embed.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_RB_DIR = Path(__file__).resolve().parent / "runbooks"
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class Runbook:
    id: str
    failure_mode: str
    title: str
    body: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}"


def _parse(md: str) -> Runbook:
    lines = md.splitlines()
    meta, i = {}, 1  # line 0 is the opening '---'
    while i < len(lines) and lines[i].strip() != "---":
        k, _, v = lines[i].partition(":")
        meta[k.strip()] = v.strip()
        i += 1
    body = "\n".join(lines[i + 1:]).strip()
    return Runbook(meta["id"], meta["failure_mode"], meta["title"], body)


def load_runbooks():
    rbs = [_parse(p.read_text(encoding="utf-8")) for p in sorted(_RB_DIR.glob("*.md"))]
    if not rbs:
        raise RuntimeError(f"no runbooks found in {_RB_DIR}")
    return rbs


def _stable_hash(s: str, dim: int) -> int:
    return int.from_bytes(hashlib.md5(s.encode()).digest()[:8], "big") % dim


class Embedder:
    """Deterministic hashed TF over word tokens + char 3-grams, L2-normalized."""

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def _counts(self, text: str):
        counts = {}
        for w in _TOKEN_RE.findall(text.lower()):
            counts[("w", w)] = counts.get(("w", w), 0) + 1
            if len(w) >= 4:
                for j in range(len(w) - 2):
                    tri = ("c", w[j:j + 3])
                    counts[tri] = counts.get(tri, 0) + 1
        return counts

    def embed(self, texts):
        vecs = np.zeros((len(texts), self.dim), dtype="float32")
        for row, t in enumerate(texts):
            for (kind, tok), c in self._counts(t).items():
                weight = (1.0 if kind == "w" else 0.4) * (1.0 + math.log(c))
                vecs[row, _stable_hash(f"{kind}:{tok}", self.dim)] += weight
            norm = float(np.linalg.norm(vecs[row]))
            if norm > 0:
                vecs[row] /= norm
        return vecs


@dataclass
class Hit:
    id: str
    failure_mode: str
    title: str
    score: float
    snippet: str


class RunbookIndex:
    def __init__(self, runbooks=None, embedder=None):
        import faiss

        self.runbooks = runbooks or load_runbooks()
        self.embedder = embedder or Embedder()
        mat = self.embedder.embed([r.text for r in self.runbooks])
        self.index = faiss.IndexFlatIP(self.embedder.dim)
        self.index.add(mat)

    def search(self, query: str, k: int = 3):
        k = min(k, len(self.runbooks))
        scores, idxs = self.index.search(self.embedder.embed([query]), k)
        hits = []
        for rank, (score, i) in enumerate(zip(scores[0], idxs[0])):
            if i < 0:
                continue
            rb = self.runbooks[i]
            # Best match in full, so the model sees the safe actions and the Do NOT section.
            snippet = rb.body if rank == 0 else " ".join(rb.body.split())[:200]
            hits.append(Hit(rb.id, rb.failure_mode, rb.title, float(score), snippet))
        return hits