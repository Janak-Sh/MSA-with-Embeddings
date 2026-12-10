"""Experiment driver (exp01: which RNA foundation model works best inside ARIES vs mLocARNA).

    python -m bench.run guidetrees [--procs 24]
    python -m bench.run stage --model rnafm --stage gridA|gridB|final [--workers N] [--limit N]
    python -m bench.run model --model rnafm            # gridA -> gridB -> final
    python -m bench.run select --model rnafm           # print chosen configs

Stages (see EXPERIMENT_PLAN.md section 1):
  gridA  dev   every layer setting x every window w, r=200, plus the untuned ARIES default
  gridB  dev   every layer setting x every r, at that layer setting's best w from gridA
  final  test  per layer setting its best (w, r) over gridA+gridB, plus the untuned default
Selection: highest dev mean SPS; ties within 0.005 broken by higher mean TC.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

from bench.common import GUIDETREES, RESULTS, load_alignment, load_manifest, read_rows
from bench.models.registry import load_specs
from bench.worker import cfg_key

WINDOWS = [0, 1, 2, 3, 5, 7, 10]
RECIPROCALS = [0, 10, 30, 100, 200, 500]
DEFAULT_W, DEFAULT_R = 5, 200.0
STAGE_SPLIT = {"gridA": "dev", "gridB": "dev", "final": "test"}


def default_cfg(spec):
    return (min(9, spec["n_states"]), DEFAULT_W, DEFAULT_R)


def stage_dir(stage, model):
    return os.path.join(RESULTS, "runs", stage, model)


def stage_rows(stage, model):
    d = stage_dir(stage, model)
    if not os.path.isdir(d):
        return []
    rows = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".csv"):
            rows += read_rows(os.path.join(d, f))
    return rows


def mean_scores(rows):
    agg = defaultdict(lambda: ([], []))
    for r in rows:
        if r["status"] != "ok":
            continue
        agg[(int(r["layers"]), int(r["w"]), float(r["r"]))][0].append(float(r["SPS"]))
        agg[(int(r["layers"]), int(r["w"]), float(r["r"]))][1].append(float(r["TC"]))
    return {c: (statistics.mean(s), statistics.mean(t), len(s)) for c, (s, t) in agg.items()}


def best(cands, means):
    """Highest mean SPS; ties within 0.005 broken by higher mean TC."""
    cands = [c for c in cands if c in means]
    top = max(means[c][0] for c in cands)
    near = [c for c in cands if means[c][0] >= top - 0.005]
    return max(near, key=lambda c: (means[c][1], means[c][0]))


def configs_for(stage, model, spec):
    layers = spec["layer_settings"]
    if stage == "gridA":
        cfgs = [(L, w, DEFAULT_R) for L in layers for w in WINDOWS]
        return cfgs + [default_cfg(spec)]
    n_dev = len(load_manifest("dev"))
    means_a = mean_scores(stage_rows("gridA", model))
    if stage == "gridB":
        cfgs = []
        for L in layers:
            cands = [(L, w, DEFAULT_R) for w in WINDOWS]
            _check_complete(cands, means_a, n_dev, "gridA", model)
            bw = best(cands, means_a)[1]
            cfgs += [(L, bw, r) for r in RECIPROCALS if r != DEFAULT_R]
        return cfgs
    if stage == "final":
        sel = select(model, spec)
        cfgs = list(dict.fromkeys(tuple(c) for c in sel["per_layer"].values()))
        return cfgs + [default_cfg(spec)]
    raise ValueError(stage)


def _check_complete(cands, means, n_expected, stage, model):
    for c in cands:
        n = means.get(c, (0, 0, 0))[2]
        if n < 0.99 * n_expected:
            raise SystemExit(f"{stage} for {model} incomplete for config {c}: {n}/{n_expected} ok rows")


def select(model, spec):
    means = mean_scores(stage_rows("gridA", model) + stage_rows("gridB", model))
    per_layer = {}
    for L in spec["layer_settings"]:
        cands = [(L, w, DEFAULT_R) for w in WINDOWS]
        bw = best(cands, means)[1]
        cands += [(L, bw, r) for r in RECIPROCALS]
        per_layer[L] = best(cands, means)
    overall = best(list(per_layer.values()), means)
    sel = {"per_layer": {str(L): list(c) for L, c in per_layer.items()}, "overall": list(overall),
           "default": list(default_cfg(spec)),
           "dev_means": {cfg_key(*c): {"SPS": m[0], "TC": m[1], "n": m[2]} for c, m in sorted(means.items())}}
    os.makedirs(os.path.join(RESULTS, "selected"), exist_ok=True)
    with open(os.path.join(RESULTS, "selected", f"{model}.json"), "w") as fh:
        json.dump(sel, fh, indent=1)
    return sel


def run_stage(model, stage, workers=None, limit=None):
    spec = load_specs()[model]
    cfgs = configs_for(stage, model, spec)
    rows = load_manifest(STAGE_SPLIT[stage])
    rows.sort(key=lambda r: (r["family"], r["id"]))
    if limit:
        rows = rows[:limit]
    n_w = min(workers or spec.get("workers", 4), len(rows))
    d = stage_dir(stage, model)
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(RESULTS, "logs"), exist_ok=True)
    with open(os.path.join(d, "configs.json"), "w") as fh:
        json.dump(cfgs, fh)
    # Contiguous chunks of the family-sorted list keep each family's sequences in one worker's cache.
    # Chunks are cut at equal estimated COST (n_seqs * mean_len^2 ~ DTW work), not equal counts, so
    # workers holding long-sequence families do not become stragglers.
    cost = [int(r["n_seqs"]) * float(r["mean_len"]) ** 2 for r in rows]
    total, target = sum(cost), sum(cost) / n_w
    chunks, cur, acc = [], [], 0.0
    for r, c in zip(rows, cost):
        cur.append(r["id"]); acc += c
        if acc >= target * (len(chunks) + 1) and len(chunks) < n_w - 1:
            chunks.append(cur); cur = []
    chunks.append(cur)
    chunks = [c for c in chunks if c]
    n_w = len(chunks)
    procs = []
    print(f"{model} {stage}: {len(rows)} alignments x {len(cfgs)} configs = {len(rows)*len(cfgs)} runs, "
          f"{n_w} workers (cost-balanced)", flush=True)
    for i in range(n_w):
        ids_path = os.path.join(d, f"w{i}.ids")
        with open(ids_path, "w") as fh:
            fh.write("\n".join(chunks[i]) + "\n")
        log = open(os.path.join(RESULTS, "logs", f"{stage}_{model}_w{i}.log"), "a")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "bench.worker", "--model", model, "--stage", stage, "--ids", ids_path,
             "--configs", os.path.join(d, "configs.json"), "--out", os.path.join(d, f"w{i}")],
            stdout=log, stderr=subprocess.STDOUT))
    rc = [p.wait() for p in procs]
    if any(rc):
        raise SystemExit(f"{model} {stage}: worker exit codes {rc}; see results/exp01/logs/")
    got = stage_rows(stage, model)
    bad = sum(r["status"] != "ok" for r in got)
    print(f"{model} {stage}: {len(got)} rows, {bad} errors", flush=True)


def _guidetree(row):
    import contextlib, io
    from bench.aries_runner import use_guidetree_dir
    import clustal
    use_guidetree_dir()
    path = os.path.join(GUIDETREES, f"{row['id']}_clustalo.dnd")
    if not os.path.exists(path):
        _, seqs, _ = load_alignment(row)
        with contextlib.redirect_stdout(io.StringIO()):
            clustal.run_clustalo(seqs, row["id"], guidetree_only=True, seqtype="rna")
        fa = os.path.join(GUIDETREES, f"{row['id']}.fasta")
        if os.path.exists(fa):
            os.remove(fa)
    return os.path.exists(path)


def guidetrees(procs):
    rows = load_manifest()
    t = time.time()
    with Pool(procs) as pool:
        ok = pool.map(_guidetree, rows, chunksize=20)
    print(f"guide trees: {sum(ok)}/{len(rows)} present in {GUIDETREES} ({time.time()-t:.0f}s)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["guidetrees", "stage", "model", "select"])
    p.add_argument("--model")
    p.add_argument("--stage", choices=list(STAGE_SPLIT))
    p.add_argument("--workers", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--procs", type=int, default=24)
    a = p.parse_args()
    if a.cmd == "guidetrees":
        guidetrees(a.procs)
    elif a.cmd == "stage":
        run_stage(a.model, a.stage, a.workers, a.limit)
    elif a.cmd == "model":
        for st in ("gridA", "gridB", "final"):
            run_stage(a.model, st, a.workers, a.limit)
        print(json.dumps({k: v for k, v in select(a.model, load_specs()[a.model]).items() if k != "dev_means"}))
    elif a.cmd == "select":
        print(json.dumps({k: v for k, v in select(a.model, load_specs()[a.model]).items() if k != "dev_means"}, indent=1))


if __name__ == "__main__":
    main()
