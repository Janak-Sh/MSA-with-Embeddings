#!/usr/bin/env python
"""Compare alignments against expert reference alignments, per family, per sequence and per column.

Batch mode (all families from a run; the normal way to use this):
  python compare_to_reference.py --batch rfam

  Expects the layout produced by fetch_rfam_benchmark.sh plus an `aries --compare clustalo` run
  started from inside rfam/:
    rfam/reference_outputs/<FAM>.fasta   expert reference (Rfam seed)
    rfam/out/<FAM>.fasta                 ARIES output
    rfam/tmp/<FAM>_clustalo.aln          Clustal Omega output (ARIES writes it there)
    rfam/structure/<FAM>.ss              optional consensus structure line
  Families missing an ARIES or ClustalO file are reported and skipped.
  Writes rfam/comparison/<FAM>.png + per-sequence/per-column CSVs for every family, and
  rfam/comparison/summary.csv + summary.png across families.

Single-family mode:
  python compare_to_reference.py REF.fasta NAME=ALN.fasta [NAME=ALN.fasta ...]
         [--ss STRUCT.ss | --stockholm REF.sto] [--out PREFIX]

Rows are matched to the reference by their ungapped sequence, not by name, so ClustalO's
temporary files (rows renamed seq0, seq1, ...) work as-is.

Scores, all against the expert reference (reference = 1.0 by definition):
  SP          fraction of reference residue pairs reproduced (sum-of-pairs)
  TC          fraction of reference columns reproduced exactly
  per-seq SP  SP counting only pairs that involve that sequence
  column acc  per reference column: fraction of its residues kept together in the test
              alignment's most common column for them
  paired / unpaired acc   mean column acc over well-occupied columns (>= --min-occupancy)
              that are base-paired / unpaired in the consensus structure
  APSI        average pairwise sequence identity of the reference (how divergent the family is)
SP/TC may differ slightly from ARIES's printed numbers if ARIES excludes some columns.
"""
import argparse
import csv
import glob
import os
import statistics
import sys
from collections import Counter, defaultdict

GAPS = set("-.~")
PAIRED = set("<>()[]{}")
COLORS = ["#2a6fdb", "#e0782b", "#3a9a5b", "#9b59b6"]


# ---------------------------------------------------------------- io
def read_fasta(path):
    recs, name, buf = [], None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    recs.append((name, "".join(buf)))
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line)
    if name is not None:
        recs.append((name, "".join(buf)))
    return [(n, s.upper().replace("*", "")) for n, s in recs]


def read_ss(path):
    """A structure line from a .ss file (one line) or the SS_cons of a Stockholm file."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as fh:
        text = fh.read()
    if text.startswith("# STOCKHOLM"):
        parts = [l.split(None, 2)[2].strip() for l in text.splitlines() if l.startswith("#=GC SS_cons")]
        return "".join(parts) or None
    return text.strip() or None


def ungap(s):
    return "".join(c for c in s if c not in GAPS)


# ---------------------------------------------------------------- scoring
def column_map(aligned):
    return [j for j, c in enumerate(aligned) if c not in GAPS]


def match_rows(ref, test, label):
    pool = defaultdict(list)
    for i, (_, s) in enumerate(test):
        pool[ungap(s)].append(i)
    out = []
    for name, s in ref:
        key = ungap(s)
        if not pool[key]:
            raise ValueError(f"{label}: no row matches reference sequence {name}. "
                             "Are both alignments of the same input?")
        out.append(test[pool[key].pop(0)][1])
    return out


def score(ref_rows, test_rows):
    n = len(ref_rows)
    ref_maps = [column_map(s) for s in ref_rows]
    test_maps = [column_map(s) for s in test_rows]
    ncol = len(ref_rows[0])
    members = defaultdict(list)
    for i in range(n):
        for k, c in enumerate(ref_maps[i]):
            members[c].append((i, test_maps[i][k]))
    seq_good, seq_total = [0] * n, [0] * n
    good = total = tc_hits = tc_cols = 0
    col_acc = [None] * ncol
    for c in range(ncol):
        mem = members.get(c, [])
        m = len(mem)
        if m == 0:
            continue
        groups = Counter(tc for _, tc in mem)
        col_acc[c] = max(groups.values()) / m
        if m < 2:
            continue
        tc_cols += 1
        tc_hits += len(groups) == 1
        total += m * (m - 1) // 2
        good += sum(g * (g - 1) // 2 for g in groups.values())
        for i, tcol in mem:
            seq_total[i] += m - 1
            seq_good[i] += groups[tcol] - 1
    return {
        "sp": good / total if total else float("nan"),
        "tc": tc_hits / tc_cols if tc_cols else float("nan"),
        "per_seq": [g / t if t else float("nan") for g, t in zip(seq_good, seq_total)],
        "col_acc": col_acc,
        "occupancy": [len(members.get(c, [])) / n for c in range(ncol)],
    }


def apsi(ref_rows):
    """Average pairwise identity over aligned (non-gap in both) positions of the reference."""
    num = den = 0.0
    n = len(ref_rows)
    for a in range(n):
        ra = ref_rows[a]
        for b in range(a + 1, n):
            rb = ref_rows[b]
            same = aligned = 0
            for x, y in zip(ra, rb):
                if x in GAPS or y in GAPS:
                    continue
                aligned += 1
                same += (x == y) or (x in "TU" and y in "TU")
            if aligned:
                num += same / aligned
                den += 1
    return num / den if den else float("nan")


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return v


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


# ---------------------------------------------------------------- one family
def compare_family(ref_path, tests, ss, out_prefix, min_occ=0.5, verbose=True):
    """tests: {label: path}. Returns a summary dict. Writes PNG + two CSVs at out_prefix."""
    ref = read_fasta(ref_path)
    if len({len(s) for _, s in ref}) != 1:
        raise ValueError(f"{ref_path}: reference rows have different lengths")
    ref_rows = [s for _, s in ref]
    if ss is not None and len(ss) != len(ref_rows[0]):
        print(f"  note: structure length {len(ss)} != reference length {len(ref_rows[0])}; ignoring it")
        ss = None

    results = {label: score(ref_rows, match_rows(ref, read_fasta(path), label))
               for label, path in tests.items()}
    labels = list(results)
    names = [n for n, _ in ref]
    occ = results[labels[0]]["occupancy"]
    core = [c for c in range(len(occ)) if occ[c] >= min_occ]

    summary = {
        "n_seqs": len(ref),
        "mean_len": mean([len(ungap(s)) for s in ref_rows]),
        "apsi": apsi(ref_rows),
    }
    for l in labels:
        r = results[l]
        summary[f"{l}_SP"] = r["sp"]
        summary[f"{l}_TC"] = r["tc"]
        if ss:
            summary[f"{l}_paired_acc"] = mean([r["col_acc"][c] for c in core if ss[c] in PAIRED])
            summary[f"{l}_unpaired_acc"] = mean([r["col_acc"][c] for c in core if ss[c] not in PAIRED])
        if verbose:
            print(f"  {l:>10}: SP={r['sp']:.3f} TC={r['tc']:.3f}")

    with open(f"{out_prefix}_per_sequence.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "length"] + [f"{l}_SP" for l in labels])
        for i, (n, s) in enumerate(ref):
            w.writerow([n, len(ungap(s))] + [f"{results[l]['per_seq'][i]:.4f}" for l in labels])
    with open(f"{out_prefix}_per_column.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ref_column", "occupancy"] + (["SS_cons"] if ss else []) + [f"{l}_acc" for l in labels])
        for c in range(len(occ)):
            row = [c + 1, f"{occ[c]:.3f}"] + ([ss[c]] if ss else [])
            row += ["" if results[l]["col_acc"][c] is None else f"{results[l]['col_acc'][c]:.4f}" for l in labels]
            w.writerow(row)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return summary
    first = results[labels[0]]["per_seq"]
    order = sorted(range(len(names)), key=lambda i: first[i])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.5), gridspec_kw={"height_ratios": [1, 1.2]})
    for k, l in enumerate(labels):
        ax1.plot(range(len(order)), [results[l]["per_seq"][i] for i in order], ".", ms=5,
                 color=COLORS[k % 4], label=f"{l} (SP {results[l]['sp']:.3f})")
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel(f"sequences, sorted by {labels[0]} per-sequence SP")
    ax1.set_ylabel("per-sequence SP")
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(labels), frameon=False)
    ax1.grid(axis="y", alpha=0.3)
    xs = list(range(len(core)))
    for k, l in enumerate(labels):
        ax2.plot(xs, [results[l]["col_acc"][c] for c in core], "-", lw=1.2, color=COLORS[k % 4], label=l)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("column accuracy")
    ax2.set_xlabel(f"reference columns with ≥{min_occ:.0%} occupancy")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=len(labels), frameon=False)
    if ss:
        for x, c in zip(xs, core):
            if ss[c] in PAIRED:
                ax2.axvspan(x - 0.5, x + 0.5, color="0.85", lw=0, zorder=0)
        ax2.text(0.0, 1.03, "grey bands = base-paired columns (Rfam SS_cons)",
                 transform=ax2.transAxes, fontsize=9, color="0.35")
    fig.suptitle(os.path.basename(out_prefix), fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}.png", dpi=150)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------- batch
def run_batch(root, aries_dir, clustalo_dir, out_dir, min_occ):
    ref_dir = os.path.join(root, "reference_outputs")
    refs = sorted(glob.glob(os.path.join(ref_dir, "*.fasta")))
    if not refs:
        sys.exit(f"No reference alignments in {ref_dir}")
    os.makedirs(out_dir, exist_ok=True)
    names = {}
    manifest = os.path.join(root, "manifest.tsv")
    if os.path.exists(manifest):
        with open(manifest) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                names[row["accession"]] = row.get("rfam_id", "")

    rows, skipped = [], []
    for ref_path in refs:
        fam = os.path.splitext(os.path.basename(ref_path))[0]
        a = os.path.join(aries_dir, f"{fam}.fasta")
        c = os.path.join(clustalo_dir, f"{fam}_clustalo.aln")
        missing = [p for p in (a, c) if not os.path.exists(p)]
        if missing:
            skipped.append((fam, "missing " + ", ".join(os.path.relpath(p, root) for p in missing)))
            continue
        # guard against outputs left over from an older run of the same family
        if min(os.path.getmtime(a), os.path.getmtime(c)) < os.path.getmtime(ref_path):
            skipped.append((fam, "ARIES/ClustalO output is older than the reference; rerun aries"))
            continue
        print(f"{fam} {names.get(fam, '')}")
        try:
            s = compare_family(ref_path, {"ARIES": a, "ClustalO": c},
                               read_ss(os.path.join(root, "structure", f"{fam}.ss")),
                               os.path.join(out_dir, fam), min_occ)
        except ValueError as e:
            skipped.append((fam, str(e)))
            continue
        s = {"family": fam, "rfam_id": names.get(fam, ""), **s}
        s["delta_SP"] = s["ARIES_SP"] - s["ClustalO_SP"]
        s["delta_TC"] = s["ARIES_TC"] - s["ClustalO_TC"]
        rows.append(s)

    for fam, why in skipped:
        print(f"skipped {fam}: {why}")
    if not rows:
        sys.exit("No families could be scored.")

    cols = ["family", "rfam_id", "n_seqs", "mean_len", "apsi",
            "ARIES_SP", "ClustalO_SP", "delta_SP", "ARIES_TC", "ClustalO_TC", "delta_TC",
            "ARIES_paired_acc", "ClustalO_paired_acc", "ARIES_unpaired_acc", "ClustalO_unpaired_acc"]
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in sorted(rows, key=lambda r: r["apsi"]):
            w.writerow([fmt(r.get(k)) for k in cols])

    # ---- aggregate
    n = len(rows)
    print("\n" + "=" * 78)
    print(f"SUMMARY over {n} families (scores vs expert reference; reference = 1.000)")
    print("=" * 78)
    print(f"{'family':<10}{'id':<20}{'n':>4}{'APSI':>6} | {'ARIES SP':>8}{'CO SP':>7}{'ΔSP':>7} | "
          f"{'ARIES TC':>8}{'CO TC':>7}")
    for r in sorted(rows, key=lambda r: r["apsi"]):
        print(f"{r['family']:<10}{r['rfam_id'][:19]:<20}{r['n_seqs']:>4}{r['apsi']:>6.2f} | "
              f"{r['ARIES_SP']:>8.3f}{r['ClustalO_SP']:>7.3f}{r['delta_SP']:>+7.3f} | "
              f"{r['ARIES_TC']:>8.3f}{r['ClustalO_TC']:>7.3f}")
    print("-" * 78)
    for metric in ("SP", "TC"):
        a = [r[f"ARIES_{metric}"] for r in rows]
        c = [r[f"ClustalO_{metric}"] for r in rows]
        d = [x - y for x, y in zip(a, c)]
        wins = sum(x > 0 for x in d)
        ties = sum(x == 0 for x in d)
        line = (f"{metric}: mean ARIES {mean(a):.3f} vs ClustalO {mean(c):.3f} "
                f"(mean Δ {mean(d):+.3f}, median Δ {statistics.median(d):+.3f}); "
                f"ARIES wins {wins}/{n}" + (f", ties {ties}" if ties else ""))
        try:
            from scipy.stats import wilcoxon
            if n >= 6 and any(d):
                line += f"; Wilcoxon signed-rank p = {wilcoxon(a, c).pvalue:.3g}"
        except Exception:
            pass
        print(line)
    with_ss = [r for r in rows if "ARIES_paired_acc" in r]
    if with_ss:
        print(f"Column accuracy, {len(with_ss)} families with structure (columns ≥{min_occ:.0%} occupied):")
        for kind in ("paired", "unpaired"):
            print(f"  {kind:<9} ARIES {mean([r[f'ARIES_{kind}_acc'] for r in with_ss]):.3f}"
                  f"   ClustalO {mean([r[f'ClustalO_{kind}_acc'] for r in with_ss]):.3f}")
    apsis = [r["apsi"] for r in rows]
    if n >= 4:
        d = [r["delta_SP"] for r in rows]
        ma, md = mean(apsis), mean(d)
        cov = sum((x - ma) * (y - md) for x, y in zip(apsis, d))
        sx = sum((x - ma) ** 2 for x in apsis) ** 0.5
        sy = sum((y - md) ** 2 for y in d) ** 0.5
        if sx and sy:
            print(f"Correlation of ΔSP with family APSI: r = {cov / (sx * sy):+.2f} "
                  "(negative = ARIES gains more on divergent families)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    srt = sorted(rows, key=lambda r: r["apsi"])
    labels = [f"{r['family']}\n{r['rfam_id'][:12]}" for r in srt]
    x = list(range(len(srt)))
    fig = plt.figure(figsize=(max(12, 0.75 * len(srt) + 4), 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], width_ratios=[2.2, 1])
    ax1 = fig.add_subplot(gs[0, :])
    w = 0.38
    for k, (lab, key) in enumerate((("ARIES", "ARIES_SP"), ("ClustalO", "ClustalO_SP"))):
        ax1.bar([i + (k - 0.5) * w for i in x], [r[key] for r in srt], w, color=COLORS[k], label=lab)
    ax1.axhline(1.0, color="0.3", ls="--", lw=1)
    ax1.text(len(srt) - 0.5, 1.01, "expert reference = 1.0", ha="right", va="bottom", fontsize=9, color="0.3")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("SP vs reference")
    ax1.set_title("Sum-of-pairs per family (sorted by reference APSI, most divergent left)", fontsize=10, loc="right")
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2)
    ax1.grid(axis="y", alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.scatter(apsis, [r["delta_SP"] for r in rows], color=COLORS[0], label="ΔSP")
    ax2.scatter(apsis, [r["delta_TC"] for r in rows], color=COLORS[1], marker="x", label="ΔTC")
    for r in rows:
        ax2.annotate(r["family"].replace("RF", ""), (r["apsi"], r["delta_SP"]), fontsize=7,
                     xytext=(3, 3), textcoords="offset points", color="0.35")
    ax2.axhline(0, color="0.3", lw=1)
    ax2.set_xlabel("reference APSI (average pairwise identity)")
    ax2.set_ylabel("ARIES − ClustalO")
    ax2.set_title("Where does ARIES gain or lose?", fontsize=10)
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(gs[1, 1])
    a = [r["ARIES_SP"] for r in rows]
    c = [r["ClustalO_SP"] for r in rows]
    ax3.scatter(c, a, color=COLORS[0])
    lo = min(a + c) - 0.05
    ax3.plot([lo, 1], [lo, 1], color="0.3", ls="--", lw=1)
    ax3.set_xlim(lo, 1)
    ax3.set_ylim(lo, 1)
    ax3.set_xlabel("ClustalO SP")
    ax3.set_ylabel("ARIES SP")
    wins = sum(x > y for x, y in zip(a, c))
    ax3.set_title(f"ARIES above diagonal in {wins}/{n}", fontsize=10)
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "summary.png"), dpi=150)
    plt.close(fig)
    print(f"\nWrote {os.path.join(out_dir, 'summary.csv')}, summary.png and per-family files in {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", nargs="?", help="single-family mode: reference alignment")
    p.add_argument("tests", nargs="*", help="single-family mode: NAME=path/to/alignment.fasta")
    p.add_argument("--batch", metavar="ROOT", help="score every family under ROOT (e.g. rfam)")
    p.add_argument("--aries-dir", help="batch: ARIES outputs (default ROOT/out)")
    p.add_argument("--clustalo-dir", help="batch: ClustalO outputs (default ROOT/tmp)")
    p.add_argument("--out-dir", help="batch: where to write results (default ROOT/comparison)")
    p.add_argument("--ss", help="single mode: structure file (.ss line or Stockholm)")
    p.add_argument("--stockholm", help="single mode: alias for --ss with a Stockholm file")
    p.add_argument("--out", default="comparison", help="single mode: output prefix")
    p.add_argument("--min-occupancy", type=float, default=0.5,
                   help="columns with at least this fraction of residues count as core (default 0.5)")
    args = p.parse_args()

    if args.batch:
        root = os.path.abspath(os.path.expanduser(args.batch))
        run_batch(root,
                  args.aries_dir or os.path.join(root, "out"),
                  args.clustalo_dir or os.path.join(root, "tmp"),
                  args.out_dir or os.path.join(root, "comparison"),
                  args.min_occupancy)
        return
    if not args.reference or not args.tests:
        p.error("give --batch ROOT, or REF.fasta NAME=ALN.fasta ...")
    tests = {}
    for spec in args.tests:
        if "=" not in spec:
            p.error(f"expected NAME=path, got {spec}")
        k, v = spec.split("=", 1)
        tests[k] = v
    try:
        compare_family(args.reference, tests, read_ss(args.ss or args.stockholm), args.out, args.min_occupancy)
    except ValueError as e:
        sys.exit(str(e))
    print(f"Wrote {args.out}.png, {args.out}_per_sequence.csv, {args.out}_per_column.csv")


if __name__ == "__main__":
    main()
