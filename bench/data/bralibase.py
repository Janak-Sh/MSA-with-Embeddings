"""Normalise BRAliBase 2.1 into a flat layout, build manifest.csv and the dev/test split.

    python -m bench.data.bralibase RAW_DIR OUT_DIR [--dev-frac 0.1 --seed 1]

RAW_DIR: extracted archive, containing <k>/<k>/<family>/<family>.apsi-NN.sci-NN.no-N.{raw,ref}.fa
OUT_DIR layout:
    <k>/inputs/<id>.fasta      unaligned sequences (as distributed, lowercase RNA)
    <k>/reference/<id>.fasta   reference alignment
    manifest.csv               id,k,family,n_seqs,mean_len,max_len,apsi,sci,apsi_bin,split
id = "<k>__<family>.apsi-NN.sci-NN.no-N" (unique across the whole benchmark).
Split: within every (k, family, APSI-bin) group, a seeded shuffle; a fraction dev_frac goes to
'dev' (with randomised rounding, so small groups still contribute on average) and the rest to 'test'.
"""
import argparse, csv, os, random, re, shutil, statistics
from collections import defaultdict

NAME_RE = re.compile(r"^(?P<fam>.+)\.apsi-(?P<apsi>\d+)\.sci-(?P<sci>\d+)\.no-(?P<no>\d+)\.(?P<kind>raw|ref)\.fa$")
APSI_BINS = [(0, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 101)]


def read_fasta(path):
    recs, name, buf = [], None, []
    for line in open(path):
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
    return recs


def write_fasta(recs, path):
    with open(path, "w") as fh:
        for n, s in recs:
            fh.write(f">{n}\n{s}\n")


def apsi_bin(apsi):
    for lo, hi in APSI_BINS:
        if lo <= apsi < hi:
            return f"{lo}-{min(hi, 100)}"
    raise ValueError(apsi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw_dir")
    p.add_argument("out_dir")
    p.add_argument("--dev-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    rows = []
    for k in sorted(os.listdir(a.raw_dir), key=lambda x: int(x[1:]) if x[1:].isdigit() else 999):
        if not re.fullmatch(r"k\d+", k):
            continue
        os.makedirs(os.path.join(a.out_dir, k, "inputs"), exist_ok=True)
        os.makedirs(os.path.join(a.out_dir, k, "reference"), exist_ok=True)
        for dp, _, fs in os.walk(os.path.join(a.raw_dir, k)):
            for f in sorted(fs):
                m = NAME_RE.match(f)
                if not m or m["kind"] != "raw":
                    continue
                stem = f[: -len(".raw.fa")]
                ref_path = os.path.join(dp, stem + ".ref.fa")
                raw = read_fasta(os.path.join(dp, f))
                ref = read_fasta(ref_path)
                # sanity: same multiset of ungapped sequences
                ung = lambda s: re.sub(r"[-.~]", "", s).upper()
                assert sorted(ung(s) for _, s in raw) == sorted(ung(s) for _, s in ref), stem
                assert len({len(s) for _, s in ref}) == 1, f"ragged reference {stem}"
                aid = f"{k}__{stem}"
                write_fasta(raw, os.path.join(a.out_dir, k, "inputs", aid + ".fasta"))
                write_fasta(ref, os.path.join(a.out_dir, k, "reference", aid + ".fasta"))
                lens = [len(s) for _, s in raw]
                apsi = int(m["apsi"])
                rows.append({"id": aid, "k": k, "family": m["fam"], "n_seqs": len(raw),
                             "mean_len": round(statistics.mean(lens), 1), "max_len": max(lens),
                             "apsi": apsi, "sci": int(m["sci"]), "apsi_bin": apsi_bin(apsi)})

    groups = defaultdict(list)
    for r in rows:
        groups[(r["k"], r["family"], r["apsi_bin"])].append(r)
    rng = random.Random(a.seed)
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: r["id"])
        rng.shuffle(g)
        x = a.dev_frac * len(g)
        n_dev = int(x) + (1 if rng.random() < x - int(x) else 0)
        for i, r in enumerate(g):
            r["split"] = "dev" if i < n_dev else "test"

    rows.sort(key=lambda r: (int(r["k"][1:]), r["id"]))
    with open(os.path.join(a.out_dir, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["k"]][r["split"] == "dev"] += 1
    for k, (t, d) in sorted(by.items(), key=lambda x: int(x[0][1:])):
        print(f"{k}: {t + d} alignments  dev={d}  test={t}")
    print(f"total {len(rows)}  dev={sum(v[1] for v in by.values())}  test={sum(v[0] for v in by.values())}")


if __name__ == "__main__":
    main()
