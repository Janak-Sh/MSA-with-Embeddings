"""Do BRAliBase 2.1 sequences appear in bpRNA (the structure data RiNALMo-SS was fine-tuned on)?

    python -m bench.check_bprna_overlap <path-to-bprna> > results/exp01/bprna_overlap.txt

Sequences are compared after normalisation (upper case, T->U, gaps removed).
  exact     : identical sequence
  substring : the BRAliBase sequence occurs inside a longer bpRNA sequence (extra context)
Reported against bpRNA-SPOT train / validation / test (the fine-tuning data named on the
rinalmo-giga-ss model card) and against the full bpRNA-1m.
Writes per-sequence and per-alignment tables to results/exp01/bprna_overlap_*.csv.
"""
import csv
import os
import sys
from collections import defaultdict

import pandas as pd

from bench.common import DATA, GAPS, RESULTS, load_manifest, read_fasta


def norm(s):
    return "".join(c for c in str(s).upper().replace("T", "U") if c not in GAPS)


root = os.path.expanduser(sys.argv[1])
sets = {
    "spot_train": os.path.join(root, "bprna-spot", "train.parquet"),
    "spot_validation": os.path.join(root, "bprna-spot", "validation.parquet"),
    "spot_test": os.path.join(root, "bprna-spot", "test.parquet"),
    "bprna_1m": os.path.join(root, "bprna-1m", "data.parquet"),
}
bp = {}
for name, path in sets.items():
    df = pd.read_parquet(path, columns=["id", "sequence"])
    bp[name] = {"seqs": set(norm(s) for s in df["sequence"]), "list": [norm(s) for s in df["sequence"]], "n": len(df)}
    print(f"{name:16s} {len(df):7d} sequences ({len(bp[name]['seqs'])} unique)")

# BRAliBase sequences (unique), with the families / alignments / splits they occur in
man = load_manifest()
seq_info = defaultdict(lambda: {"families": set(), "alignments": set(), "splits": set()})
aln_seqs = {}
for r in man:
    seqs = [norm(s) for _, s in read_fasta(os.path.join(DATA, r["k"], "inputs", f"{r['id']}.fasta"))]
    aln_seqs[r["id"]] = seqs
    for s in seqs:
        seq_info[s]["families"].add(r["family"])
        seq_info[s]["alignments"].add(r["id"])
        seq_info[s]["splits"].add(r["split"])
uniq = list(seq_info)
print(f"\nBRAliBase 2.1: {len(uniq)} unique sequences in {len(man)} alignments\n")

# exact + substring matches
exact = {name: {s for s in uniq if s in b["seqs"]} for name, b in bp.items()}
sub = {}
for name, b in bp.items():
    big = "\x00".join(b["list"])  # one string; a BRAliBase sequence cannot span the separator
    sub[name] = {s for s in uniq if s in big}

print("Unique BRAliBase sequences found in bpRNA:")
print(f"{'dataset':16s} {'exact':>14s} {'exact or substring':>20s}")
for name in sets:
    print(f"{name:16s} {len(exact[name]):6d} ({100*len(exact[name])/len(uniq):5.1f}%) "
          f"{len(sub[name]):10d} ({100*len(sub[name])/len(uniq):5.1f}%)")
train_like = exact["spot_train"] | exact["spot_validation"]
print(f"\nIn the fine-tuning data (SPOT train + validation), exact: {len(train_like)} "
      f"({100*len(train_like)/len(uniq):.1f}% of unique BRAliBase sequences)")

# per-family
fam_tot, fam_hit = defaultdict(int), defaultdict(int)
for s, info in seq_info.items():
    for f in info["families"]:
        fam_tot[f] += 1
        fam_hit[f] += s in train_like
print("\nPer family: unique sequences exactly in SPOT train+validation")
for f in sorted(fam_tot, key=lambda f: -fam_hit[f] / fam_tot[f]):
    print(f"  {f:22s} {fam_hit[f]:5d} / {fam_tot[f]:5d} ({100*fam_hit[f]/fam_tot[f]:5.1f}%)")

# per-alignment (test split): how many of its sequences were in the fine-tuning data
rows = []
for r in man:
    seqs = aln_seqs[r["id"]]
    n_hit = sum(s in train_like for s in seqs)
    rows.append({"id": r["id"], "k": r["k"], "family": r["family"], "split": r["split"], "apsi_bin": r["apsi_bin"],
                 "n_seqs": len(seqs), "n_in_spot_trainval": n_hit,
                 "n_in_bprna_1m": sum(s in exact["bprna_1m"] for s in seqs)})
test = [r for r in rows if r["split"] == "test"]
none_ = sum(r["n_in_spot_trainval"] == 0 for r in test)
some = sum(0 < r["n_in_spot_trainval"] < r["n_seqs"] for r in test)
all_ = sum(r["n_in_spot_trainval"] == r["n_seqs"] for r in test)
print(f"\nTest alignments ({len(test)}) by how many of their sequences are exactly in SPOT train+validation:")
print(f"  none: {none_}   some: {some}   all: {all_}")

os.makedirs(RESULTS, exist_ok=True)
with open(os.path.join(RESULTS, "bprna_overlap_alignments.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(RESULTS, "bprna_overlap_sequences.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["sequence", "families", "n_alignments"] + [f"exact_{n}" for n in sets] + [f"substr_{n}" for n in sets])
    for s in uniq:
        i = seq_info[s]
        w.writerow([s, ";".join(sorted(i["families"])), len(i["alignments"])]
                   + [int(s in exact[n]) for n in sets] + [int(s in sub[n]) for n in sets])
print("\nwrote results/exp01/bprna_overlap_{alignments,sequences}.csv")
