"""Exp02 final statistics (BRAliBase SPS, compalignp6), on the FULL benchmark by default.

    python -m bench.exp02.final_stats [all|test|dev] > results/exp02/summaries/final_stats_all.txt

For each final configuration (both backbones): mean, difference vs mLocARNA and vs Exp01 ARIES of the
same backbone, paired Wilcoxon vs mLocARNA (Holm over all tests in a table), win/tie/loss (|diff| <= 0.005
is a tie), per identity bin; SCI per bin vs mLocARNA and the reference; the bpRNA leakage-free subset
(test alignments with no sequence in the RiNALMo-SS fine-tuning data); runtime.
"""
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

from scipy.stats import wilcoxon

from bench.common import REPO, load_manifest

EXP01 = os.path.join(REPO, "results", "exp01")
EXP02 = os.path.join(REPO, "results", "exp02")
BINS = ["0-40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-100"]
GROUPS = [("all", lambda r: True), ("< 60%", lambda r: r["apsi_bin"] in BINS[:3])] + \
         [(b, (lambda b: lambda r: r["apsi_bin"] == b)(b)) for b in BINS]
LABEL = {"T=2.0": "engine, no structure", "T=3.0,mu=2.0,struct=rnafold": "engine + RNAfold",
         "T=3.0,mu=2.0,struct=sshead": "engine + SS head", "T=3.0,mu=3.0,struct=avg": "engine + RNAfold & SS head (final)"}


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def exp01(model, col="BRALI_SPS"):
    cfg = "L%d_w%d_r%g" % tuple(json.load(open(os.path.join(EXP01, "selected", f"{model}.json")))["overall"])
    d = {}
    for stage in ("gridA", "gridB", "final"):  # dev rows live in the grid stages, test rows in final
        for fn in glob.glob(os.path.join(EXP01, "rescore", stage, model, "*.csv")):
            for r in csv.DictReader(open(fn)):
                if r["config"] == cfg and not r["error"] and fl(r[col]) is not None:
                    d[r["id"]] = fl(r[col])
    return d


def main():
    import sys
    split = sys.argv[1] if len(sys.argv) > 1 else "all"   # all (full benchmark, default) | test | dev
    man = {r["id"]: r for r in load_manifest(split)}
    print(f"BRAliBase 2.1, split = {split}: {len(man)} alignments")
    ml_rows = {r["id"]: r for r in csv.DictReader(open(os.path.join(EXP01, "rescore", "baseline", "mlocarna", "all.csv")))
               if not r["error"] and r["id"] in man}
    ml = {i: fl(r["BRALI_SPS"]) for i, r in ml_rows.items()}
    ml_sci = {i: fl(r["SCI"]) for i, r in ml_rows.items()}
    ref_sci = {r["id"]: fl(r["SCI"]) for r in csv.DictReader(open(os.path.join(EXP01, "rescore", "reference_sci.csv")))}
    ov = {r["id"]: r for r in csv.DictReader(open(os.path.join(EXP01, "bprna_overlap_alignments.csv")))}
    clean = {i for i in man if i in ov and ov[i]["n_in_spot_trainval"] == "0"}
    ml_sec = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(EXP01, "runs", "baseline", "mlocarna", "all.csv"))):
        if r["status"] == "ok" and r["id"] in man:
            ml_sec[r["k"]].append(float(r["seconds"]))

    for emb, b0name in [("rinalmo_ss_L1_w7", "rinalmo_ss"), ("rinalmo_L4_w7", "rinalmo")]:
        runs = defaultdict(dict)
        for fn in glob.glob(os.path.join(EXP02, "runs", "final", emb, "*.csv")):
            for r in csv.DictReader(open(fn)):
                if r["status"] == "ok" and r["id"] in man:
                    runs[r["config"]][r["id"]] = r
        if not runs:
            continue
        b0 = exp01(b0name)
        b0_sci = exp01(b0name, "SCI")
        ids = sorted(set(ml) & set(b0) & set.intersection(*[set(v) for v in runs.values()]))
        print(f"\n######## backbone {emb}  (Exp01 ARIES {b0name})  alignments: {len(ids)}")
        meths = [("mLocARNA", ml), (f"Exp01 ARIES {b0name}", b0)] + \
                [(LABEL.get(c, c), {i: fl(runs[c][i]["BRALI_SPS"]) for i in ids}) for c in sorted(runs, key=lambda c: c)]
        # table 1: mean by group
        print("\nBRAliBase SPS by identity bin")
        print(f"{'method':40s} " + " ".join(f"{g:>7s}" for g, _ in GROUPS))
        print(f"{'n':40s} " + " ".join(f"{sum(1 for i in ids if f(man[i])):7d}" for g, f in GROUPS))
        for name, v in meths:
            print(f"{name[:40]:40s} " + " ".join(f"{st.mean(v[i] for i in ids if f(man[i])):7.4f}" for g, f in GROUPS))
        # table 2: vs mLocARNA, significance, win/tie/loss
        print("\nvs mLocARNA: diff / Holm p (paired Wilcoxon) / win-tie-loss %")
        tests = []
        for name, v in meths[1:]:
            for g, f in GROUPS:
                sub = [i for i in ids if f(man[i])]
                d = [v[i] - ml[i] for i in sub]
                p = wilcoxon(d).pvalue if any(d) else 1.0
                w = sum(x > 0.005 for x in d) / len(d)
                lo = sum(x < -0.005 for x in d) / len(d)
                tests.append((name, g, st.mean(d), p, w, 1 - w - lo, lo))
        adj = holm([t[3] for t in tests])
        cur = None
        for t, pa in zip(tests, adj):
            if t[0] != cur:
                cur = t[0]
                print(f"  {cur}")
            mark = "▲" if (pa < 0.05 and t[2] > 0) else ("▼" if pa < 0.05 else " ")
            print(f"    {t[1]:7s} {t[2]:+.4f} {mark} p={pa:8.1e}   win {100*t[4]:4.1f}  tie {100*t[5]:4.1f}  loss {100*t[6]:4.1f}")
        # table 3: SCI
        print("\nSCI (RNAalifold) by identity bin: reference / mLocARNA / Exp01 / configs")
        print(f"{'method':40s} " + " ".join(f"{b:>7s}" for b in BINS))
        sci_meths = [("reference", ref_sci), ("mLocARNA", ml_sci), (f"Exp01 ARIES {b0name}", b0_sci)] + \
                    [(LABEL.get(c, c), {i: fl(runs[c][i]["SCI"]) for i in ids}) for c in sorted(runs)]
        for name, v in sci_meths:
            cells = []
            for b in BINS:
                xs = [v[i] for i in ids if man[i]["apsi_bin"] == b and v.get(i) is not None]
                cells.append(f"{st.mean(xs):7.3f}" if xs else f"{'-':>7s}")
            print(f"{name[:40]:40s} " + " ".join(cells))
        # table 4: leakage-free subset
        cl = [i for i in ids if i in clean]
        print(f"\nleakage-free subset (no sequence in RiNALMo-SS fine-tuning data): {len(cl)} alignments")
        print(f"{'method':40s} " + " ".join(f"{g:>7s}" for g, _ in GROUPS[:5]))
        for name, v in meths:
            print(f"{name[:40]:40s} " + " ".join(f"{st.mean(v[i] for i in cl if f(man[i])):7.4f}" for g, f in GROUPS[:5]))
        # table 5: runtime
        print("\nmedian seconds per alignment (engine: 1 CPU core; embeddings and base-pair probabilities cached, see note)")
        print(f"{'method':40s} " + " ".join(f"{k:>6s}" for k in ["k2", "k3", "k5", "k7", "k15"]))
        print(f"{'mLocARNA':40s} " + " ".join(f"{st.median(ml_sec[k]):6.2f}" for k in ["k2", "k3", "k5", "k7", "k15"]))
        for c in sorted(runs):
            secs = defaultdict(list)
            for i in ids:
                secs[man[i]["k"]].append(float(runs[c][i]["seconds"]))
            print(f"{LABEL.get(c, c)[:40]:40s} " + " ".join(f"{st.median(secs[k]):6.2f}" for k in ["k2", "k3", "k5", "k7", "k15"]))


if __name__ == "__main__":
    main()
