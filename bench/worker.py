"""One GPU worker: runs a list of ARIES configurations on a shard of alignments for one model.

    python -m bench.worker --model rnafm --stage gridA --ids IDS.txt --configs CFG.json --out PREFIX

Loop order: window w (outer) -> alignments grouped by family -> (layers, r) configs.
The embedding cache is cleared on every family/window change, so memory stays bounded while
sequences shared between alignments of one family are embedded only once.
Writes PREFIX.csv (scores; the resume record) and PREFIX.jsonl.gz (every alignment produced).
"""
import argparse
import json
import time
import traceback
from collections import defaultdict

import torch

from bench.common import Writer, load_alignment, load_manifest, read_rows, score
from bench.aries_runner import run_aries, use_guidetree_dir
from bench.models.registry import get_model

FIELDS = ["id", "k", "family", "apsi", "apsi_bin", "split", "stage", "method", "model", "model_rev",
          "layers", "w", "r", "config", "n_seqs", "SPS", "TC", "seconds", "status", "error"]


def cfg_key(layers, w, r):
    return f"L{int(layers)}_w{int(w)}_r{float(r):g}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--configs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda", help="device for the foundation model")
    p.add_argument("--dtw-device", default="cpu",
                   help="device for similarity + DTW (stock ARIES uses CPU; also faster for short RNAs)")
    p.add_argument("--threads", type=int, default=2, help="torch CPU threads per worker")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    use_guidetree_dir()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    configs = [tuple(c) for c in json.load(open(a.configs))]
    man = {r["id"]: r for r in load_manifest()}
    # resume: a run counts as done if ANY shard of this stage recorded it (shards may be re-cut)
    import glob, os
    done = {(r["id"], r["config"]) for f in glob.glob(os.path.join(os.path.dirname(a.out), "*.csv"))
            for r in read_rows(f) if r["status"] == "ok"}
    todo = [(i, c) for i in ids for c in configs if (i, cfg_key(*c)) not in done]
    if not todo:
        print("nothing to do", flush=True)
        return

    emb = get_model(a.model, device=a.device)
    out = Writer(a.out, FIELDS)
    by_w = defaultdict(list)
    for c in configs:
        by_w[int(c[1])].append(c)
    ids_sorted = sorted(ids, key=lambda i: (man[i]["family"], i))
    n_done, t0 = 0, time.time()
    for w in sorted(by_w):
        cfgs = by_w[w]
        n_max = max(int(c[0]) for c in cfgs)
        cache, fam = {}, None
        for aid in ids_sorted:
            row = man[aid]
            pending = [c for c in cfgs if (aid, cfg_key(*c)) not in done]
            if not pending:
                continue
            if row["family"] != fam:
                cache.clear()
                fam = row["family"]
                torch.cuda.empty_cache()
            names, seqs, refs = load_alignment(row)
            for layers, w_, r in pending:
                t = time.time()
                rec = {k: row[k] for k in ("id", "k", "family", "apsi", "apsi_bin", "split")}
                rec.update(stage=a.stage, method="aries", model=a.model, model_rev=emb.revision,
                           layers=int(layers), w=int(w_), r=float(r), config=cfg_key(layers, w_, r),
                           n_seqs=len(seqs), SPS="", TC="", status="ok", error="")
                aln_rec = None
                try:
                    alns = run_aries(emb, cache, n_max, a.dtw_device, seqs, aid, layers, w_, r)
                    sp, tc = score(refs, alns)
                    rec["SPS"], rec["TC"] = f"{sp:.5f}", f"{tc:.5f}"
                    aln_rec = {"id": aid, "model": a.model, "config": rec["config"], "names": names,
                               "rows": alns}
                except Exception as e:  # recorded, never silently dropped
                    rec["status"], rec["error"] = "error", f"{type(e).__name__}: {e}"[:300]
                    traceback.print_exc()
                rec["seconds"] = f"{time.time() - t:.3f}"
                out.write(rec, aln_rec)
                n_done += 1
                if n_done % 200 == 0:
                    el = time.time() - t0
                    print(f"[{a.model} {a.stage}] {n_done}/{len(todo)} done, {el/60:.1f} min, "
                          f"~{el/n_done*(len(todo)-n_done)/60:.0f} min left", flush=True)
    out.close()
    print(f"[{a.model} {a.stage}] finished {n_done} runs in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
