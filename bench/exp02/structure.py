"""Base-pair probabilities for every unique BRAliBase sequence, from three sources.

    python -m bench.exp02.structure rnafold [--procs 96]   # ViennaRNA McCaskill (same input as mLocARNA)
    python -m bench.exp02.structure sshead                 # RiNALMo-SS secondary-structure head (GPU 1)

Cache: results/exp02/bpp/<source>.pkl = {sequence: (i, j, p) arrays, i < j, p >= 0.01}.
'oracle' is not cached per sequence: it maps the reference consensus structure (RNAalifold on the
reference alignment) onto each sequence. It uses the answer, so it is an upper bound (dev only).
"""
import argparse
import os
import pickle
import subprocess
import tempfile

import numpy as np

from bench.common import DATA, REPO, load_alignment, load_manifest, read_fasta

BPP_DIR = os.path.join(REPO, "results", "exp02", "bpp")
PMIN = 0.01


def _sparse(B):
    i, j = np.nonzero(np.triu(B, 1) >= PMIN)
    return i.astype(np.int16), j.astype(np.int16), B[i, j].astype(np.float32)


def _dense(sp, L):
    i, j, p = sp
    B = np.zeros((L, L))
    B[i, j] = p
    B[j, i] = p
    return B


def rnafold_one(seq):
    import RNA
    fc = RNA.fold_compound(seq)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    B = np.array(fc.bpp())[1:, 1:]  # ViennaRNA matrices are 1-based
    B = B + B.T
    return seq, _sparse(B)


def build_rnafold(procs):
    from multiprocessing import Pool
    seqs = sorted({s for r in load_manifest() for s in load_alignment(r)[1]}, key=len, reverse=True)
    with Pool(procs) as p:
        out = dict(p.imap_unordered(rnafold_one, seqs, chunksize=4))
    return out


def build_sshead():
    import torch
    import multimolecule  # noqa: F401
    from transformers import AutoTokenizer
    from multimolecule import RiNALMoForSecondaryStructurePrediction
    repo = "multimolecule/rinalmo-giga-ss"
    tok = AutoTokenizer.from_pretrained(repo)
    model = RiNALMoForSecondaryStructurePrediction.from_pretrained(repo).cuda().eval()
    seqs = sorted({s for r in load_manifest() for s in load_alignment(r)[1]}, key=len)
    out = {}
    with torch.no_grad():
        for n, s in enumerate(seqs):
            enc = tok(s, return_tensors="pt")
            o = model(**{k: v.cuda() for k, v in enc.items()})
            logits = o.logits.squeeze().float()
            if logits.dim() == 3:  # (L, L, 2) style heads
                logits = logits[..., -1]
            P = torch.sigmoid(logits).cpu().numpy()
            assert P.shape == (len(s), len(s)), (P.shape, len(s))
            P = 0.5 * (P + P.T)
            np.fill_diagonal(P, 0)
            out[s] = _sparse(P)
            if n % 1000 == 0:
                print(f"  {n}/{len(seqs)}", flush=True)
    return out


class Source:
    """'rnafold', 'sshead', 'oracle', or 'avg' (mean of rnafold and sshead probabilities)."""

    def __init__(self, name):
        self.name = name
        parts = {"avg": ["rnafold", "sshead"], "oracle": []}.get(name, [name])
        self.caches = [pickle.load(open(os.path.join(BPP_DIR, f"{n}.pkl"), "rb")) for n in parts]

    def get(self, row, seqs):
        if self.name == "oracle":
            return oracle(row, seqs)
        return [sum(_dense(c[s], len(s)) for c in self.caches) / len(self.caches) for s in seqs]


def oracle(row, seqs):
    """Reference consensus structure (RNAalifold on the reference) mapped onto each input sequence."""
    ref_path = os.path.join(DATA, row["k"], "reference", f"{row['id']}.fasta")
    p = subprocess.run(["RNAalifold", "--noPS", ref_path], capture_output=True, text=True, cwd=tempfile.gettempdir())
    db = p.stdout.splitlines()[1].split()[0]
    stack, pairs = [], []
    for c, ch in enumerate(db):
        if ch == "(":
            stack.append(c)
        elif ch == ")":
            pairs.append((stack.pop(), c))
    ref = [s for _, s in read_fasta(ref_path)]
    norm = lambda s: "".join(ch for ch in s if ch.isalpha()).upper().replace("T", "U")
    out = []
    used = set()
    for s in seqs:
        r = next(i for i, x in enumerate(ref) if i not in used and norm(x) == s)
        used.add(r)
        col2res, n = {}, 0
        for c, ch in enumerate(ref[r]):
            if ch.isalpha():
                col2res[c] = n
                n += 1
        B = np.zeros((len(s), len(s)))
        for c1, c2 in pairs:
            if c1 in col2res and c2 in col2res:
                B[col2res[c1], col2res[c2]] = B[col2res[c2], col2res[c1]] = 1.0
        out.append(B)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["rnafold", "sshead"])
    ap.add_argument("--procs", type=int, default=96)
    a = ap.parse_args()
    os.makedirs(BPP_DIR, exist_ok=True)
    out = build_rnafold(a.procs) if a.source == "rnafold" else build_sshead()
    pickle.dump(out, open(os.path.join(BPP_DIR, f"{a.source}.pkl"), "wb"))
    print(f"wrote {len(out)} sequences to {BPP_DIR}/{a.source}.pkl", flush=True)


if __name__ == "__main__":
    main()
