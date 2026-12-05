"""Shared paths, data loading, sequence normalisation and SPS/TC scoring."""
import csv
import gzip
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "data", "bralibase21")
MANIFEST = os.path.join(DATA, "manifest.csv")
GUIDETREES = os.path.join(REPO, "data", "guidetrees")   # shared ClustalO guide trees, one per alignment
RESULTS = os.environ.get("EXP_RESULTS", os.path.join(REPO, "results", "exp01"))  # override for smoke tests

import compare_to_reference as _cmp  # noqa: E402  (repo-root module; SP/TC implementation)

GAPS = set("-.~")


def norm(s):
    """Upper-case, T->U. Used for every sequence fed to an aligner and for references."""
    return s.upper().replace("T", "U")


def read_fasta(path):
    return _cmp.read_fasta(path)


def load_manifest(split=None):
    with open(MANIFEST) as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if split in (None, "all") or r["split"] == split]


def load_alignment(row):
    """-> (names, unaligned normalised seqs in input order, normalised reference rows)."""
    k, aid = row["k"], row["id"]
    inp = read_fasta(os.path.join(DATA, k, "inputs", f"{aid}.fasta"))
    ref = read_fasta(os.path.join(DATA, k, "reference", f"{aid}.fasta"))
    names = [n for n, _ in inp]
    seqs = [norm("".join(c for c in s if c not in GAPS)) for _, s in inp]
    refs = [norm(s) for _, s in ref]
    return names, seqs, refs


def score(ref_rows, test_rows):
    """SPS and TC of a test alignment against the reference (rows matched by ungapped sequence)."""
    ref = [(f"r{i}", r) for i, r in enumerate(ref_rows)]
    test = [(f"t{i}", norm(r)) for i, r in enumerate(test_rows)]
    matched = _cmp.match_rows(ref, test, "aln")
    s = _cmp.score([r for _, r in ref], matched)
    return s["sp"], s["tc"]


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


class Writer:
    """Append-only CSV + gzipped JSONL writer (resumable; the CSV is the record of what is done)."""

    def __init__(self, prefix, fields):
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        self.csv_path, self.jsonl_path, self.fields = prefix + ".csv", prefix + ".jsonl.gz", fields
        new = not os.path.exists(self.csv_path)
        self.fh = open(self.csv_path, "a", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=fields)
        if new:
            self.w.writeheader()
        self.gz = gzip.open(self.jsonl_path, "at")

    def write(self, row, aln_record=None):
        if aln_record is not None:
            self.gz.write(json.dumps(aln_record) + "\n")
            self.gz.flush()
        self.w.writerow(row)
        self.fh.flush()

    def close(self):
        self.gz.close()
        self.fh.close()


def iter_jsonl_gz(path):
    """Read a (possibly multi-member, possibly truncated-at-end) gzipped JSONL file."""
    try:
        with gzip.open(path, "rt") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        return
    except (EOFError, OSError):
        return
