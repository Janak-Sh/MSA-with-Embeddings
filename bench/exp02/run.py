"""Run Exp02 engine configurations on a set of BRAliBase alignments (CPU, parallel, resumable).

    python -m bench.exp02.run --stage p1 --set devlow --emb rinalmo_ss_L1_w7 --configs configs/exp02_p1.json --procs 96

--set  devlow (dev, identity < 60%) | dev | test | testlow
--configs  JSON list of parameter dicts (see bench.exp02.engine.DEFAULT); each gets a name from its
           non-default values. Optional key "struct" selects a structure source (Phase 2).
Writes results/exp02/runs/<stage>/<emb>/main.{csv,jsonl.gz}: one row per (alignment, config) with
SP, TC (compare_to_reference), BRALI_SPS (official compalignp6) and SCI (RNAalifold).
"""
import argparse
import glob
import json
import os
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool  # noqa: E402

import torch  # noqa: E402

from bench import rescore  # noqa: E402
from bench.common import GUIDETREES, REPO, Writer, load_alignment, load_manifest, read_rows, score  # noqa: E402
from bench.exp02 import engine  # noqa: E402
from bench.exp02.embed_cache import EmbStore  # noqa: E402

OUT = os.path.join(REPO, "results", "exp02", "runs")
FIELDS = ["id", "k", "family", "apsi", "apsi_bin", "split", "stage", "emb", "config", "params", "n_seqs",
          "SP", "TC", "BRALI_SPS", "SCI", "seconds", "status", "error"]
LOW = {"0-40", "40-50", "50-60"}
G = {}


def cfg_name(p):
    d = engine.DEFAULT
    parts = [f"{k}={p[k]}" for k in sorted(p) if k not in d or p[k] != d[k]]
    return ",".join(parts) or "default"


def select(set_name, man):
    if set_name == "devlow":
        return [r for r in man if r["split"] == "dev" and r["apsi_bin"] in LOW]
    if set_name == "testlow":
        return [r for r in man if r["split"] == "test" and r["apsi_bin"] in LOW]
    return [r for r in man if r["split"] == set_name]


class LetterStore:
    """Ablation: no language model. Each nucleotide is a one-hot vector (A, C, G, U); the w padding
    positions (N) are zero vectors. Same interface as EmbStore, so the engine is unchanged."""

    def __init__(self, w):
        self.w = w

    def get(self, seq):
        idx = {"A": 0, "C": 1, "G": 2, "U": 3}
        e = torch.zeros(len(seq) + 2 * self.w, 4)
        for n, ch in enumerate(seq):
            if ch in idx:
                e[self.w + n, idx[ch]] = 1.0
        return e


def init(emb_name):
    torch.set_num_threads(1)
    model, L, w = emb_name.rsplit("_", 2)
    G["store"] = LetterStore(int(w[1:])) if model == "letters" else EmbStore(model, int(L[1:]), int(w[1:]))
    G["struct"] = {}
    rescore._init()


def get_struct(name):
    if name not in G["struct"]:
        from bench.exp02 import structure
        G["struct"][name] = structure.Source(name)
    return G["struct"][name]


def task(args):
    row, p, name = args
    t = time.time()
    rec = {k: row[k] for k in ("id", "k", "family", "apsi", "apsi_bin", "split")}
    rec.update(config=name, params=json.dumps(p, sort_keys=True), n_seqs=row["n_seqs"])
    aln = None
    try:
        names, seqs, refs = load_alignment(row)
        store = G["store"]
        assert store.w == p.get("w", engine.DEFAULT["w"]), "embedding cache window != config window"
        embs = [store.get(s) for s in seqs]
        bpp = get_struct(p["struct"]).get(row, seqs) if p.get("struct") else None
        eng_p = {k: v for k, v in p.items() if k in engine.DEFAULT}
        rows = engine.align(seqs, embs, eng_p, dnd_path=os.path.join(GUIDETREES, f"{row['id']}_clustalo.dnd"),
                            bpp=bpp)
        rec["seconds"] = f"{time.time() - t:.3f}"
        sp, tc = score(refs, rows)
        rec.update(SP=f"{sp:.5f}", TC=f"{tc:.5f}")
        aln = {"id": row["id"], "config": name, "names": names, "rows": rows}
        s = rescore.score_one((aln, True))
        rec.update(BRALI_SPS=s["BRALI_SPS"], SCI=s["SCI"], status="ok" if not s["error"] else "error",
                   error=s["error"])
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}"[:300], seconds=f"{time.time() - t:.3f}")
        traceback.print_exc()
    return rec, aln


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--set", default="devlow")
    ap.add_argument("--emb", default="rinalmo_ss_L1_w7")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--procs", type=int, default=96)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    configs = json.load(open(a.configs))
    rows = select(a.set, load_manifest())[: a.limit]
    prefix = os.path.join(OUT, a.stage, a.emb, "main")
    done = {(r["id"], r["config"]) for f in glob.glob(os.path.join(OUT, a.stage, a.emb, "*.csv"))
            for r in read_rows(f) if r["status"] == "ok"}
    # biggest alignments first (better load balance)
    tasks = [(r, p, cfg_name(p)) for p in configs for r in rows if (r["id"], cfg_name(p)) not in done]
    tasks.sort(key=lambda t: -int(t[0]["n_seqs"]) * float(t[0]["mean_len"]) ** 2)
    print(f"{a.stage}: {len(rows)} alignments x {len(configs)} configs, {len(tasks)} to do", flush=True)
    w = Writer(prefix, FIELDS)
    t0, n_err = time.time(), 0
    with Pool(a.procs, initializer=init, initargs=(a.emb,)) as pool:
        for n, (rec, aln) in enumerate(pool.imap_unordered(task, tasks, chunksize=1), 1):
            rec.update(stage=a.stage, emb=a.emb)
            n_err += rec["status"] != "ok"
            w.write(rec, aln)
            if n % 500 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)}  {time.time() - t0:.0f}s  errors={n_err}", flush=True)
    w.close()


if __name__ == "__main__":
    main()
