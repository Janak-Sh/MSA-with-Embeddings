"""Exp02 Phase 0: where do ARIES alignments lose against mLocARNA? Uses SAVED Exp01 alignments only.

    python -m bench.exp02.diagnostics [--model rinalmo_ss] [--split test] [--procs 64]

Per alignment, every reference residue pair (seq a pos i, seq b pos j, same reference column) is
classified, and we count how many of them each method reproduces (pair recall = SP):
  D1  column paired / unpaired in the reference consensus structure (RNAalifold on the reference)
  D3  column gap-free / gapped in the reference (gapped = insertion/deletion region, mostly loops)
  D4  pair involves the ARIES template medoid(s) / two non-medoid sequences (k >= 3)
Plus, from Exp01 rescore tables:
  D2  BRAliBase SPS difference ARIES - mLocARNA by identity bin x k
  D5  runtime per alignment by k
Outputs: results/exp02/diagnostics/{pairs.csv, summary.txt}
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics as st
import subprocess
import tempfile
from collections import defaultdict
from multiprocessing import Pool

from bench.common import DATA, GUIDETREES, REPO, iter_jsonl_gz, load_manifest, read_fasta

EXP01 = os.path.join(REPO, "results", "exp01")
OUT = os.path.join(REPO, "results", "exp02", "diagnostics")
BINS = ["0-40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-100"]
KS = ["k2", "k3", "k5", "k7", "k15"]


def is_res(c):
    return c.isalpha()


def col_maps(rows):
    """rows -> per row list: column -> residue index (or None)."""
    out = []
    for r in rows:
        m, n = [], 0
        for c in r:
            if is_res(c):
                m.append(n)
                n += 1
            else:
                m.append(None)
        out.append(m)
    return out


def ungap(s):
    return "".join(c for c in s if is_res(c)).upper().replace("T", "U")


def consensus_pairs(ref_path):
    """Set of paired reference columns from RNAalifold's consensus structure."""
    p = subprocess.run(["RNAalifold", "--noPS", ref_path], capture_output=True, text=True, cwd=tempfile.gettempdir())
    s = p.stdout.splitlines()[1].split()[0] if p.stdout else ""
    return {i for i, c in enumerate(s) if c in "()"}


def medoids(aid, n):
    from msa_tools import topk_medoids_from_dnd
    k = min(n, math.ceil(math.log(n)))
    return topk_medoids_from_dnd(os.path.join(GUIDETREES, f"{aid}_clustalo.dnd"), k)


def aligned_pairs(rows, order):
    """rows of a test alignment (order[t] = reference row index of test row t) -> set of (a,i,b,j)."""
    maps = col_maps(rows)
    s = set()
    for c in range(len(rows[0])):
        col = [(order[t], maps[t][c]) for t in range(len(rows)) if maps[t][c] is not None]
        for x in range(len(col)):
            for y in range(x + 1, len(col)):
                (a, i), (b, j) = sorted([col[x], col[y]])
                s.add((a, i, b, j))
    return s


def match_order(test_rows, ref_rows):
    """test row t -> reference row index, matched by ungapped sequence (handles duplicates)."""
    pool = defaultdict(list)
    for r, s in enumerate(ref_rows):
        pool[ungap(s)].append(r)
    return [pool[ungap(s)].pop(0) for s in test_rows]


def analyse(args):
    aid, man, aries_rows, mloc_rows = args
    ref = [s for _, s in read_fasta(os.path.join(DATA, man["k"], "reference", f"{aid}.fasta"))]
    ref_path = os.path.join(DATA, man["k"], "reference", f"{aid}.fasta")
    n = len(ref)
    paired = consensus_pairs(ref_path)
    maps = col_maps(ref)
    gapped = {c for c in range(len(ref[0])) if any(maps[r][c] is None for r in range(n))}
    # input order == order of rows in the run records; medoid indices refer to input order
    inp = [ungap(s) for _, s in read_fasta(os.path.join(DATA, man["k"], "inputs", f"{aid}.fasta"))]
    pool = defaultdict(list)
    for r, s in enumerate(ref):
        pool[ungap(s)].append(r)
    inp2ref = [pool[s].pop(0) for s in inp]
    med_ref = {inp2ref[m] for m in medoids(aid, n)}
    got = {}
    for name, rows in (("aries", aries_rows), ("mloc", mloc_rows)):
        got[name] = aligned_pairs(rows, match_order(rows, ref)) if rows else None
    cnt = defaultdict(int)  # (category, method) -> correct ; (category, 'n') -> total
    for c in range(len(ref[0])):
        col = [(r, maps[r][c]) for r in range(n) if maps[r][c] is not None]
        cats = ["all", "paired" if c in paired else "unpaired", "gapped" if c in gapped else "gapfree"]
        for x in range(len(col)):
            for y in range(x + 1, len(col)):
                (a, i), (b, j) = sorted([col[x], col[y]])
                med = "med_pair" if (a in med_ref or b in med_ref) else "nonmed_pair"
                for cat in cats + ([med] if n >= 3 else []):
                    cnt[(cat, "n")] += 1
                    for m in got:
                        if got[m] is not None and (a, i, b, j) in got[m]:
                            cnt[(cat, m)] += 1
    row = {"id": aid, "k": man["k"], "apsi_bin": man["apsi_bin"], "family": man["family"]}
    for (cat, m), v in cnt.items():
        row[f"{cat}:{m}"] = v
    return row


def load_runs(model, cfg, split_ids):
    rows = {}
    for f in glob.glob(os.path.join(EXP01, "runs", "final", model, "*.jsonl.gz")):
        for rec in iter_jsonl_gz(f):
            if rec.get("config") == cfg and rec["id"] in split_ids and rec.get("rows"):
                rows[rec["id"]] = rec["rows"]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rinalmo_ss")
    ap.add_argument("--split", default="test")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    man = {r["id"]: r for r in load_manifest(a.split)}
    cfg = "L%d_w%d_r%g" % tuple(json.load(open(os.path.join(EXP01, "selected", f"{a.model}.json")))["overall"])
    ar = load_runs(a.model, cfg, man)
    ml = {rec["id"]: rec["rows"] for rec in iter_jsonl_gz(os.path.join(EXP01, "runs", "baseline", "mlocarna", "all.jsonl.gz"))
          if rec["id"] in man and rec.get("rows")}
    ids = sorted(i for i in man if i in ar and i in ml)[: a.limit]
    print(f"{a.model} {cfg}: {len(ids)} {a.split} alignments with both ARIES and mLocARNA", flush=True)
    with Pool(a.procs) as p:
        res = p.map(analyse, [(i, man[i], ar[i], ml[i]) for i in ids], chunksize=20)
    keys = sorted({k for r in res for k in r})
    with open(os.path.join(OUT, f"pairs_{a.model}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(res)
    report(res, a.model, cfg, man)


def recall(rows, cat, m):
    """Mean per-alignment pair recall in a category (alignments without such pairs skipped)."""
    v = [r.get(f"{cat}:{m}", 0) / r[f"{cat}:n"] for r in rows if r.get(f"{cat}:n", 0) > 0]
    return (st.mean(v), len(v)) if v else (float("nan"), 0)


def report(res, model, cfg, man):
    L = []
    P = L.append
    P(f"Exp02 Phase 0 diagnostics: ARIES + {model} ({cfg}) vs mLocARNA, test split, saved Exp01 alignments")
    P("Pair recall = fraction of reference residue pairs reproduced (mean over alignments).\n")
    groups = [("all identities", lambda r: True), ("< 60% identity", lambda r: r["apsi_bin"] in BINS[:3]),
              ("< 40% identity", lambda r: r["apsi_bin"] == "0-40"), (">= 60% identity", lambda r: r["apsi_bin"] in BINS[3:])]
    for title, cats in [("D1 paired vs unpaired reference columns", ["paired", "unpaired"]),
                        ("D3 gap-free vs gapped (indel) reference columns", ["gapfree", "gapped"]),
                        ("D4 pairs with a template medoid vs two non-medoids (k >= 3)", ["med_pair", "nonmed_pair"])]:
        P(f"== {title}")
        P(f"{'subset':16s} {'category':12s} {'n_aln':>6s} {'ARIES':>7s} {'mLocARNA':>9s} {'diff':>7s}")
        for g, f in groups:
            sub = [r for r in res if f(r)]
            for c in cats:
                ra, n = recall(sub, c, "aries")
                rm, _ = recall(sub, c, "mloc")
                P(f"{g:16s} {c:12s} {n:6d} {ra:7.3f} {rm:9.3f} {ra - rm:+7.3f}")
        P("")
    # share of the total pair-recall gap located in each category (< 60% identity)
    sub = [r for r in res if r["apsi_bin"] in BINS[:3]]
    P("== Where the lost pairs are (< 60% identity): share of all reference pairs ARIES misses but mLocARNA gets, net")
    tot = sum(r.get("all:mloc", 0) - r.get("all:aries", 0) for r in sub)
    for c in ["paired", "unpaired", "gapfree", "gapped"]:
        lost = sum(r.get(f"{c}:mloc", 0) - r.get(f"{c}:aries", 0) for r in sub)
        share_pairs = sum(r.get(f"{c}:n", 0) for r in sub) / sum(r["all:n"] for r in sub)
        P(f"  {c:10s} {100 * lost / tot:5.1f}% of the net gap   ({100 * share_pairs:4.1f}% of all reference pairs)")
    P("")
    # D2 by k x identity (BRAliBase SPS from Exp01 rescore)
    P("== D2 BRAliBase SPS, ARIES - mLocARNA, by identity bin (rows) and k (columns), test")
    ar = {}
    for f in glob.glob(os.path.join(EXP01, "rescore", "final", model, "*.csv")):
        for r in csv.DictReader(open(f)):
            if r["config"] == cfg and not r["error"]:
                ar[r["id"]] = float(r["BRALI_SPS"])
    ml = {r["id"]: float(r["BRALI_SPS"]) for r in csv.DictReader(open(os.path.join(EXP01, "rescore", "baseline", "mlocarna", "all.csv")))
          if not r["error"]}
    P(f"{'identity':9s} " + " ".join(f"{k:>14s}" for k in KS))
    for b in BINS:
        cells = []
        for k in KS:
            ids = [i for i in man if man[i]["apsi_bin"] == b and man[i]["k"] == k and i in ar and i in ml]
            cells.append(f"{st.mean(ar[i] - ml[i] for i in ids):+.3f} (n={len(ids):4d})" if ids else f"{'-':>14s}")
        P(f"{b:9s} " + " ".join(cells))
    P("")
    # D5 runtime
    P("== D5 seconds per alignment (wall time per job as logged; ARIES ran many workers sharing 1 GPU with cached embeddings)")
    rt = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(os.path.join(EXP01, "runs", "final", model, "*.csv")):
        for r in csv.DictReader(open(f)):
            if r["config"] == cfg and r["status"] == "ok" and r["id"] in man:
                rt["ARIES"][r["k"]].append(float(r["seconds"]))
    for r in csv.DictReader(open(os.path.join(EXP01, "runs", "baseline", "mlocarna", "all.csv"))):
        if r["status"] == "ok" and r["id"] in man:
            rt["mLocARNA"][r["k"]].append(float(r["seconds"]))
    P(f"{'method':9s} " + " ".join(f"{k:>8s}" for k in KS))
    for m in rt:
        P(f"{m:9s} " + " ".join(f"{st.median(rt[m][k]):8.2f}" if rt[m][k] else f"{'-':>8s}" for k in KS) + "   (median s)")
    txt = "\n".join(L)
    open(os.path.join(OUT, f"summary_{model}.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
