"""Re-score SAVED alignments with the benchmark's own metrics (no model is run).

    python -m bench.rescore [--stages gridA gridB final baseline] [--models ...] [--procs 32] [--sci-stages final baseline]

Metrics added per alignment (written to results/exp01/rescore/<stage>/<model>/<shard>.csv):
  BRALI_SPS  BRAliBase "SPS": the official compalignp (A. Wilm, BRAliBase 2.1; squid's
             CompareMultAlignments, averaged pairwise identity incl. gap-aligned residues),
             compiled from the archived source with the output precision raised from %0.2f to %0.6f.
  SCI        structure conservation index of the test alignment (RNAalifold --sci, ViennaRNA 2.7).
             Computed for the stages in --sci-stages, and for every reference alignment
             (results/exp01/rescore/reference_sci.csv), so SCI can also be reported relative to it.
Test rows are written with the reference's own residue letters (same order, same names), so the
scorer's sequence-identity check compares like with like (aligners saw upper-case, T->U input).
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import tempfile
from multiprocessing import Pool

from bench.common import DATA, RESULTS, GAPS, iter_jsonl_gz, load_manifest, read_fasta, read_rows

COMPALIGN = os.environ.get("COMPALIGNP6", os.path.expanduser("~/tools/compalignp6/compalignp6"))
RNAALIFOLD = "RNAalifold"
SCI_RE = re.compile(r"sci\s*=\s*(-?[0-9.]+)")
MAN = {}


def _init():
    global MAN
    MAN = {r["id"]: r for r in load_manifest()}


def ref_path(aid):
    return os.path.join(DATA, MAN[aid]["k"], "reference", f"{aid}.fasta")


def restore_letters(names, rows, ref):
    """Replace residues in each test row by the reference's original letters (same name, same order)."""
    pool = {}
    for n, s in ref:
        pool.setdefault(n, []).append("".join(c for c in s if c not in GAPS))
    out = []
    for n, row in zip(names, rows):
        src = iter(pool[n].pop(0))
        out.append("".join(c if c in GAPS else next(src) for c in row))
    return out


def sci_of(fasta_path):
    p = subprocess.run([RNAALIFOLD, "--sci", "--noPS", "-f", "F", fasta_path], capture_output=True, text=True)
    m = SCI_RE.search(p.stdout)
    if not m:  # older/other format: try auto-detect
        p = subprocess.run([RNAALIFOLD, "--sci", "--noPS", fasta_path], capture_output=True, text=True)
        m = SCI_RE.search(p.stdout)
    return float(m.group(1)) if m else float("nan")


def score_one(args):
    rec, want_sci = args
    aid = rec["id"]
    ref = read_fasta(ref_path(aid))
    out = {"id": aid, "config": rec["config"], "BRALI_SPS": "", "SCI": "", "error": ""}
    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fh:
        try:
            rows = restore_letters(rec["names"], rec["rows"], ref)
            for n, r in zip(rec["names"], rows):
                fh.write(f">{n}\n{r}\n")
            fh.close()
            p = subprocess.run([COMPALIGN, "-r", ref_path(aid), "-t", fh.name], capture_output=True, text=True)
            out["BRALI_SPS"] = f"{float(p.stdout.strip().splitlines()[-1]):.6f}"
            if want_sci:
                out["SCI"] = f"{sci_of(fh.name):.4f}"
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"[:200]
        finally:
            os.unlink(fh.name)
    return out


def ref_sci(aid):
    return {"id": aid, "SCI": f"{sci_of(ref_path(aid)):.4f}"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stages", nargs="+", default=["baseline", "final", "gridA", "gridB"])
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--sci-stages", nargs="*", default=["final", "baseline"])
    p.add_argument("--procs", type=int, default=32)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    _init()
    out_root = os.path.join(RESULTS, "rescore")
    with Pool(a.procs, initializer=_init) as pool:
        # SCI of every reference alignment
        rp = os.path.join(out_root, "reference_sci.csv")
        done = {r["id"] for r in read_rows(rp)}
        todo = [i for i in MAN if i not in done][: a.limit]
        if todo:
            os.makedirs(out_root, exist_ok=True)
            new = not os.path.exists(rp)
            with open(rp, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["id", "SCI"])
                if new:
                    w.writeheader()
                for row in pool.imap_unordered(ref_sci, todo, chunksize=50):
                    w.writerow(row)
            print(f"reference SCI: {len(todo)} alignments", flush=True)
        for stage in a.stages:
            for src in sorted(glob.glob(os.path.join(RESULTS, "runs", stage, "*", "*.jsonl.gz"))):
                model = os.path.basename(os.path.dirname(src))
                if a.models and model not in a.models:
                    continue
                dst = os.path.join(out_root, stage, model, os.path.basename(src).replace(".jsonl.gz", ".csv"))
                done = {(r["id"], r["config"]) for r in read_rows(dst) if not r["error"]}
                recs = {}
                for rec in iter_jsonl_gz(src):
                    if rec.get("rows"):
                        recs[(rec["id"], rec["config"])] = rec  # last copy wins (resume duplicates)
                todo = [r for k, r in recs.items() if k not in done][: a.limit]
                if not todo:
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                new = not os.path.exists(dst)
                n_err = 0
                with open(dst, "a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=["id", "config", "BRALI_SPS", "SCI", "error"])
                    if new:
                        w.writeheader()
                    want = stage in a.sci_stages
                    for row in pool.imap_unordered(score_one, [(r, want) for r in todo], chunksize=20):
                        n_err += bool(row["error"])
                        w.writerow(row)
                print(f"{stage}/{model}/{os.path.basename(src)}: {len(todo)} rescored, {n_err} errors", flush=True)


if __name__ == "__main__":
    main()
