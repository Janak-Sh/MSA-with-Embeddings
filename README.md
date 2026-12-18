# Embedding-based RNA Multiple Sequence Alignment

RNA multiple sequence alignment with RNA language-model embeddings, evaluated on BRAliBase 2.1 against mLocARNA.

This work is inspired by ARIES [1], which aligns protein sequences using the similarity of protein language-model embeddings. We apply the same idea, embeddings for multiple sequence alignment, to RNA.

- **Experiment 1** runs ARIES with RNA language models in place of protein models. The ARIES code is from Singh Lab, MIT licence; we added RNA support.
- **Experiment 2** is our proposed aligner. It keeps the RNA embeddings (RiNALMo) and adds:
  - a pair-HMM
  - an RNAfold stem bonus
  - consistency
  - progressive MEA alignment

## Layout

| Path | Contents |
|---|---|
| `aries.py`, `plm_wrapper.py`, `pairwise.py`, `msa_tools.py`, `scoring.py`, `clustal.py`, `utils.py` | ARIES, with RNA support added (RNA models, nucleotide tokenisation) |
| `compare_to_reference.py` | SP / TC scoring against a reference alignment |
| `bench/data/bralibase.py` | BRAliBase 2.1 preparation and the dev/test split |
| `bench/models/registry.py`, `configs/models.yaml` | Loaders for the RNA language models |
| `bench/run.py`, `bench/worker.py`, `bench/aries_runner.py` | Experiment 1: ARIES tuning (layers, window, reciprocal weight) and the final test runs |
| `bench/baselines/mlocarna.py` | mLocARNA baseline (LocARNA 2.0.1, default parameters) |
| `bench/rescore.py` | BRAliBase SPS (official compalignp) and SCI (RNAalifold) |
| `bench/check_bprna_overlap.py` | Leakage check against the bpRNA training data |
| `bench/exp02/engine.py` | **The proposed aligner** (Steps 1–6) |
| `bench/exp02/embed_cache.py`, `bench/exp02/structure.py` | RiNALMo embeddings and RNAfold base-pair probabilities, computed once per sequence |
| `bench/exp02/run.py`, `bench/exp02/final_stats.py` | Experiment 2 runs and final statistics (paired Wilcoxon, Holm) |
| `bench/exp02/diagnostics.py` | Stem vs loop diagnostic of ARIES |
| `configs/exp02_final.json` | Final setting: T = 4, μ = 2, ν = 1, RNAfold |
| `configs/exp02_ablation_letters.json` | Ablation: one-hot nucleotides in place of embeddings |

## Setup

```bash
conda env create -f environment.yml && conda activate aries-rna
```

The scorer `compalignp` comes from the BRAliBase 2.1 distribution. Set `COMPALIGNP6` to the path of its binary.

## Running

```bash
# data
python -m bench.data.bralibase <bralibase_raw_dir> data/bralibase21

# baseline
python -m bench.baselines.mlocarna --procs 32

# Experiment 1 (example: RiNALMo); GPU for embeddings
python -m bench.run guidetrees
python -m bench.run model --model rinalmo
python -m bench.rescore --models rinalmo

# Experiment 2
python -m bench.exp02.embed_cache --model rinalmo --layers 4 --w 7      # GPU, once
python -m bench.exp02.structure rnafold                                 # CPU, once
for s in dev test; do                                                   # CPU; dev + test = all 18,145
  python -m bench.exp02.run --stage final --set $s --emb rinalmo_L4_w7 \
         --configs configs/exp02_final.json --procs 64
done
python -m bench.exp02.final_stats all
```

## Results (all 18,145 BRAliBase 2.1 alignments, BRAliBase SPS)

| Method | All | Identity < 60% | Identity < 40% |
|---|---|---|---|
| ARIES + RiNALMo (Exp 1) | 0.888 | 0.784 | 0.696 |
| mLocARNA | 0.896 | 0.802 | 0.744 |
| **Proposed aligner (Exp 2)** | **0.910** | **0.834** | **0.767** |

## Reference

[1] M. Hoang, I. Armour-Garb and M. Singh. ARIES: Reciprocal-weighted Similarity of Language Model Embeddings for Multiple Sequence Alignment. RECOMB 2026. Code: https://github.com/Singh-Lab/ARIES
