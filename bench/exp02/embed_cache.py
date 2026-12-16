"""Embed every unique BRAliBase sequence once and store it on disk (shared, read-only memmap).

    python -m bench.exp02.embed_cache --model rinalmo_ss --layers 1 --w 7

Each sequence is padded with w 'N' on both sides (exactly like Exp01 ARIES), embedded, and the last
`layers` hidden states are concatenated. Output: results/exp02/emb/<model>_L<layers>_w<w>.{f16,json}
  .f16  : float16 matrix (total_rows x dim), rows of all sequences back to back
  .json : {"dim": d, "index": {sequence: [row_offset, n_rows]}}
Workers open the .f16 as a numpy memmap, so all processes share one copy in the page cache.
"""
import argparse
import json
import os

import numpy as np
import torch

from bench.common import REPO, load_alignment, load_manifest
from bench.models.registry import get_model

EMB_DIR = os.path.join(REPO, "results", "exp02", "emb")


def paths(model, layers, w):
    p = os.path.join(EMB_DIR, f"{model}_L{layers}_w{w}")
    return p + ".f16", p + ".json"


class EmbStore:
    def __init__(self, model, layers, w):
        f, j = paths(model, layers, w)
        meta = json.load(open(j))
        self.dim, self.index, self.w = meta["dim"], meta["index"], w
        self.mat = np.memmap(f, dtype=np.float16, mode="r").reshape(-1, self.dim)

    def get(self, seq):
        o, n = self.index[seq]
        return torch.from_numpy(np.asarray(self.mat[o:o + n], dtype=np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rinalmo_ss")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--w", type=int, default=7)
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args()
    seqs = sorted({s for r in load_manifest() for s in load_alignment(r)[1]}, key=len)
    print(f"{len(seqs)} unique sequences", flush=True)
    emb = get_model(a.model, device="cuda")
    f, j = paths(a.model, a.layers, a.w)
    os.makedirs(EMB_DIR, exist_ok=True)
    pad = "N" * a.w
    index, off = {}, 0
    with open(f, "wb") as fh, torch.no_grad():
        for i in range(0, len(seqs), a.chunk):
            part = seqs[i:i + a.chunk]
            for s, e in zip(part, emb.embed([pad + s + pad for s in part], n_last=a.layers)):
                e = e.float().cpu().numpy().astype(np.float16)
                assert e.shape[0] == len(s) + 2 * a.w, (len(s), e.shape)
                fh.write(e.tobytes())
                index[s] = [off, e.shape[0]]
                off += e.shape[0]
                dim = e.shape[1]
            print(f"  {min(i + a.chunk, len(seqs))}/{len(seqs)}", flush=True)
    json.dump({"dim": dim, "index": index, "model": a.model, "layers": a.layers, "w": a.w,
               "revision": emb.revision}, open(j, "w"))
    print(f"wrote {f} ({off} rows x {dim})", flush=True)


if __name__ == "__main__":
    main()
