"""Stock ARIES (aries.ARIES, unchanged algorithm) with a per-sequence embedding cache.

Only `get_embeddings` is replaced: sequences are padded exactly as stock ARIES does
(polyX_paddings with pad_char and w), embedded once with the largest layer count needed, and every
layer setting slices the last h*D columns. Similarity + DTW run on the GPU; the column-assignment
loops get CPU tensors (they are Python loops). This is the same scheme as the earlier
sweep_hyperparams.CachedARIES, which was checked to reproduce stock ARIES alignments.
"""
import contextlib
import io
import os

import torch

from bench.common import GUIDETREES

import utils as _utils          # noqa: E402
import aries as aries_mod       # noqa: E402
import msa_tools as _msa_tools  # noqa: E402
import clustal as _clustal      # noqa: E402
from msa_tools import polyX_paddings  # noqa: E402
from pairwise import DTW  # noqa: E402


class FastDTW(DTW):
    """Stock DTW; only the backtrack reads DP from CPU memory instead of GPU (stock backtrack does a
    GPU->CPU sync per cell). Same recurrence, same argmax tie-breaking, identical paths."""

    def backtrack_batch(self, DP, M, L1, L2, **kwargs):
        return super().backtrack_batch(DP.cpu(), M.cpu(), L1, L2, **kwargs)


def use_guidetree_dir(path=GUIDETREES):
    """Point every ARIES module at the shared guide-tree directory (stock code uses ./tmp)."""
    os.makedirs(path, exist_ok=True)
    for m in (_utils, aries_mod, _msa_tools, _clustal):
        m.temp_dir = path


ARIES_FIXED = dict(aligner="aries", blur=3.0, pad_char="N", gap_fill_char="N", seqtype="rna",
                   medoid_mode="dnd", medoid_topk="ln", sim_metric="l2-gm")


class CachedARIES(aries_mod.ARIES):
    def __init__(self, embedder, cache, n_max, device, **kw):
        super().__init__(plm=None, **{**ARIES_FIXED, **kw})
        self.embedder, self.cache, self.n_max, self.dev = embedder, cache, n_max, device
        self.aligner = FastDTW(batch=True)

    def prefetch(self, seqs):
        missing = [s for s in dict.fromkeys(seqs) if s not in self.cache]
        if missing:
            padded = polyX_paddings(missing, pad_char=self.pad_char, w=self.w)
            for s, e in zip(missing, self.embedder.embed(padded, n_last=self.n_max)):
                self.cache[s] = e

    def get_embeddings(self, seqs, return_logits=False):
        self.prefetch(seqs)
        d = self.embedder.hidden
        return [self.cache[s][:, -self.h * d:].to(self.dev) for s in seqs]

    def build_msa(self, embeddings, seqs, consensus_embedding, verbose=False, paths=None, pairwise_scores=None):
        if paths is None:
            _, paths, pairwise_scores = self.aligner.align_embeddings(
                consensus_embedding, embeddings, w=self.w, reciprocal=self.r, blur=self.g,
                return_scores=True, sim_metric=self.sim_metric)
        pairwise_scores = [s.cpu() for s in pairwise_scores]
        return super().build_msa(None, seqs, consensus_embedding, verbose=False,
                                 paths=paths, pairwise_scores=pairwise_scores)


def run_aries(embedder, cache, n_max, device, seqs, msa_name, layers, w, r, batch=32):
    a = CachedARIES(embedder, cache, n_max, device, num_hidden_states=int(layers), window=int(w),
                    reciprocal=float(r), batch=batch)
    with contextlib.redirect_stdout(io.StringIO()), torch.no_grad():
        alns, _ = a.align(seqs=seqs, msa_name=msa_name)
    return alns
