"""mLocARNA baseline on every BRAliBase 2.1 alignment (CPU, parallel, resumable).

    python -m bench.baselines.mlocarna [--procs 48] [--split all|dev|test] [--limit N] [--timeout 7200]

mLocARNA runs with default parameters (`mlocarna in.fa --tgtdir DIR`). Sequence names are replaced
by s0..sN (input order) so its Clustal output can be mapped back without name truncation issues.
Kept per alignment: results/exp01/mlocarna_raw/<k>/<id>/{result.aln,stdout.txt}; the scored
alignment also goes to results/exp01/runs/baseline/mlocarna/all.{csv,jsonl.gz}.
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import time
from multiprocessing import Pool

from bench.common import RESULTS, Writer, load_alignment, load_manifest, read_rows, score

FIELDS = ["id", "k", "family", "apsi", "apsi_bin", "split", "stage", "method", "model", "model_rev",
          "layers", "w", "r", "config", "n_seqs", "SPS", "TC", "seconds", "status", "error"]
WORK = os.path.join(tempfile.gettempdir(), os.environ.get("USER", "u"), "mloc_work")


def parse_clustal(path):
    rows = {}
    for line in open(path):
        if not line.strip() or line.startswith("CLUSTAL") or line[0].isspace():
            continue
        parts = line.split()
        if len(parts) >= 2:
            rows[parts[0]] = rows.get(parts[0], "") + parts[1]
    return rows


def version():
    return subprocess.run(["mlocarna", "--version"], capture_output=True, text=True).stdout.strip()


def run_one(args):
    row, timeout = args
    names, seqs, refs = load_alignment(row)
    t = time.time()
    rec = {k: row[k] for k in ("id", "k", "family", "apsi", "apsi_bin", "split")}
    rec.update(stage="baseline", method="mlocarna", model="mlocarna", model_rev=VERSION, layers="", w="", r="",
               config="default", n_seqs=len(seqs), SPS="", TC="", status="ok", error="")
    work = os.path.join(WORK, row["id"])
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    fa = os.path.join(work, "in.fa")
    with open(fa, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">s{i}\n{s}\n")
    aln = None
    try:
        p = subprocess.run(["mlocarna", fa, "--tgtdir", os.path.join(work, "out")],
                           capture_output=True, text=True, timeout=timeout)
        res = os.path.join(work, "out", "results", "result.aln")
        raw = os.path.join(RESULTS, "mlocarna_raw", row["k"], row["id"])
        os.makedirs(raw, exist_ok=True)
        with open(os.path.join(raw, "stdout.txt"), "w") as fh:
            fh.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
        if p.returncode != 0 or not os.path.exists(res):
            raise RuntimeError(f"mlocarna exit {p.returncode}: {p.stderr.strip()[-200:]}")
        shutil.copy(res, os.path.join(raw, "result.aln"))
        got = parse_clustal(res)
        aln = [got[f"s{i}"] for i in range(len(seqs))]
        sp, tc = score(refs, aln)
        rec["SPS"], rec["TC"] = f"{sp:.5f}", f"{tc:.5f}"
    except subprocess.TimeoutExpired:
        rec["status"], rec["error"] = "error", f"timeout after {timeout}s"
    except Exception as e:
        rec["status"], rec["error"] = "error", f"{type(e).__name__}: {e}"[:300]
    rec["seconds"] = f"{time.time() - t:.3f}"
    shutil.rmtree(work, ignore_errors=True)
    aln_rec = {"id": row["id"], "model": "mlocarna", "config": "default", "names": names, "rows": aln} if aln else None
    return rec, aln_rec


VERSION = version()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--procs", type=int, default=48)
    p.add_argument("--split", default="all")
    p.add_argument("--limit", type=int)
    p.add_argument("--timeout", type=int, default=7200)
    a = p.parse_args()
    prefix = os.path.join(RESULTS, "runs", "baseline", "mlocarna", "all")
    done = {r["id"] for r in read_rows(prefix + ".csv")}
    rows = [r for r in load_manifest(a.split) if r["id"] not in done]
    # longest jobs first so the tail of the run is not one slow k15 alignment
    rows.sort(key=lambda r: -int(r["n_seqs"]) * float(r["mean_len"]) ** 2)
    if a.limit:
        rows = rows[:a.limit]
    print(f"mLocARNA ({VERSION}): {len(rows)} alignments to do, {len(done)} already done, {a.procs} procs", flush=True)
    out = Writer(prefix, FIELDS)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, (rec, aln) in enumerate(pool.imap_unordered(run_one, [(r, a.timeout) for r in rows]), 1):
            out.write(rec, aln)
            if i % 500 == 0 or i == len(rows):
                el = time.time() - t0
                print(f"  {i}/{len(rows)} done, {el/60:.1f} min, ~{el/i*(len(rows)-i)/60:.0f} min left", flush=True)
    out.close()


if __name__ == "__main__":
    main()
