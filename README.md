# Bifocal

[![Benchmark data DOI: 10.5281/zenodo.25674073](https://zenodo.org/badge/DOI/10.5281/zenodo.25674073.svg)](https://doi.org/10.5281/zenodo.25674073)

**Bifocal: Sequence-Only Protein Homology Search with Global Embeddings and Factorized Residue Alphabets**

Bifocal performs sequence-only remote homology retrieval, domain localization, and residue-level alignment from a single forward pass through a frozen protein language model (PLM):

- **Global Protein Embedding**: Mean-pooled PLM features projected to a unit-norm 256-d vector trained via Smooth-L1 regression against TM-score.
- **Factorized Residue Alphabets (H1 & H2)**: Two parallel 32-letter (5-bit) convolutional encoders (13-residue receptive field, 10 bits / 1.25 bytes per residue):
  - **H1 (Local Geometry)**: Supervised through a learned emission matrix to Foldseek's 3Di states.
  - **H2 (Structural Correspondence)**: Trained via bidirectional InfoNCE over structurally aligned residue pairs with in-batch and local-neighbor ($r=6$) negatives, plus an H1–H2 mutual information penalty.
- **Multi-Scale Retrieval & Adaptive Ranking**: Combines coupled-seed inverted indexing (`joint2_g3`, $M=32$ neighbor expansion, posting-list pruning $B^*$) with whole-protein cosine retrieval, aligns the candidate union with **Dual+AA** (H1 + $w_2$ H2 + BLOSUM62) Smith–Waterman, and ranks hits via **Length-Adaptive Fusion (LAF)**.

---

## Repository Structure

```text
Bifocal/
├── bifocal/
│   ├── backbones.py          # Frozen PLM runners (ProstT5, ProtT5-XL, ESM-2-650M, ESM-1b)
│   ├── blosum62.py           # Bit-scale BLOSUM62 matrix for Dual+AA alignment
│   ├── data.py               # SCOPe40 pair, 3Di, and GTalign correspondence loaders
│   ├── fusion.py             # Length-Adaptive Fusion (LAF) and equal-weight baseline
│   ├── io_utils.py           # FASTA I/O, atomic writers, and 10-bit token bitpacking
│   ├── log_odds.py           # Symmetric 32x32 log-odds substitution matrix estimation
│   ├── models.py             # Global projector, H1 (geometry), and H2 (correspondence)
│   ├── prefilter.py          # Coupled-seed index, multi-scale search, and LAF ranking
│   ├── sw_engine.py          # Exhaustive FP32 Dual / Dual+AA SW and traceback wrappers
│   └── csrc/
│       ├── build.sh          # C++17 build script (AVX-512F/BW + OpenMP, portable fallback)
│       ├── prefilter.cpp     # Coupled-seed index, candidate union, and INT16/FP32 SW
│       ├── sw_batch.cpp      # Exhaustive 2-channel / 3-channel FP32 Smith-Waterman
│       └── sw_traceback.cpp  # Exact affine-gap Smith-Waterman traceback
├── checkpoints/              # Pretrained heads, log-odds matrices, and calibration configs
│   ├── prostt5_s42/          # Default ProstT5 checkpoint (seeds 42, 43, 44 included)
│   ├── prostt5_s43/
│   ├── prostt5_s44/
│   ├── prott5_s42/
│   ├── esm2_s42/
│   └── esm1b_s42/
├── configs/                  # Backbone-specific training and encoding YAML configs
├── scripts/
│   ├── prepare_*.py          # SCOPe40, CATH, Swiss-Prot, manual alignments and probes
│   ├── evaluate_*.py         # Retrieval, localization, structural and residue-level metrics
│   ├── compare_retrieval.py  # Paired cluster intervals and CATH Avg6
│   ├── encode_database.py    # Single-pass streaming FASTA -> Bifocal index builder
│   ├── search.py             # Multi-scale search & optional Top-k traceback CLI
│   ├── train_global.py       # Train global projection head
│   ├── train_head1.py        # Train H1 (local geometry)
│   ├── train_head2_and_calibrate.py  # Train H2 (correspondence) & calibrate SW parameters
│   └── run_train_pipeline.sh # End-to-end 3-stage training script
└── tests/
    ├── test_bifocal_cpu.py   # Kernels, checkpoints and search CLI
    └── test_*.py             # Data and evaluation edge cases
```

---

## Installation

Python 3.9+ and a C++17 compiler (`g++` or `clang++`) are required. For best search throughput, build on a Linux x86-64 CPU with AVX-512F/BW and OpenMP; non-AVX-512 platforms (including Apple Silicon macOS) automatically use exact portable C++ fallbacks.

```bash
pip install -e .
# Optional: install PLM dependencies for encoding raw FASTA sequences
pip install -e ".[plm]"

# Build the C++17 search and alignment kernels
bash bifocal/csrc/build.sh

# Verify installation and bundled checkpoints on CPU (no GPU or downloads required)
python3 tests/test_bifocal_cpu.py
```

---

## Quickstart

Before encoding raw FASTA sequences, download the corresponding frozen PLM (by default `Rostlab/ProstT5`) into `models/prostt5` or pass `--model-path /path/to/model`. For ESM-1b (`configs/esm1b.yaml`), only the main checkpoint file (`esm1b_t33_650M_UR50S.pt`) is required; no contact-regression file is needed.

### 1. Encode a FASTA Database

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/encode_database.py \
    --config configs/prostt5.yaml \
    --ckpt-dir checkpoints/prostt5_s42 \
    --fasta /path/to/database.fasta \
    --out-dir /path/to/bifocal_db_index \
    --shard-size 2000
```

`encode_database.py` streams each unique sequence once through the frozen PLM and saves a compact index (`global_fp16.npy`, `local_10bit.bin`, `aa_u8.bin`, `offsets_u64.npy`, and `index_meta.json`), with pausable/resumable sharding. Each seed index supports up to `1,048,576` ($2^{20}$) target sequences and indexes seed starts up to residue `4096` (global cosine retrieval and full-length Smith–Waterman alignment still span complete sequences).

### 2. Search and Optional Residue Alignment / Localization

```bash
python3 scripts/search.py \
    --db-index /path/to/bifocal_db_index \
    --ckpt-dir checkpoints/prostt5_s42 \
    --query-fasta /path/to/queries.fasta \
    --config configs/prostt5.yaml \
    --output-tsv results/hits.tsv \
    --k-local 1000 --k-global 500 --top-m 32 --top-out 50 \
    --traceback-topk 10 --threads 32
```

- Alignment parameters (`w2`, `gap_open`, `gap_extend`, `aa_weight`) are loaded automatically from `<ckpt-dir>/calibration.json` and can be overridden with `--w2`, `--gap-open`, `--gap-extend`, or `--aa-weight`.
- Pass `--query-index /path/to/query_index` instead of `--query-fasta` to search pre-encoded queries directly on CPU.
- Pass `--no-aa` to score with `Dual` alone (without BLOSUM62), and `--fusion equal` for the equal-weight baseline instead of `--fusion laf`.
- Queries are processed in batches (`--query-batch-size 512` by default) to bound peak RAM on large target databases.

---

## Data Availability

The [Bifocal benchmark data (v1.0)](https://doi.org/10.5281/zenodo.25674073) are available on Zenodo. Use this version to reproduce the paper's benchmark splits, sequence order, and exclusion masks. Preparing the data from newer upstream snapshots can change benchmark membership.

Download all eight files from the [Zenodo record](https://zenodo.org/records/25674073#record-files) to `raw/bifocal-v1.0/`, separate from this repository's README. From the repository root, verify the checksums and extract into a **new** `data/` directory:

```bash
(
    set -e
    release=raw/bifocal-v1.0
    (cd "$release" && shasum -a 256 -c SHA256SUMS)
    mkdir data
    for archive in scope40_splits cath_benchmarks swissprot_benchmark alignment_splits; do
        unzip -q "$release/$archive.zip" -d data
    done
)
```

| Archive | Contents and evaluation entry point |
| --- | --- |
| `scope40_splits.zip` | Ordered SCOPe40 sequences, hierarchy labels, H1/H2 partitions and Global validation pairs. Set `scope=data/scope40` instead of `data/prostt5` in the evaluation examples. |
| `cath_benchmarks.zip` | Use `data/cath/{chain_filtered,nr95,domain_filtered}` for retrieval and localization. Domain-Filtered also includes the open-set split. |
| `swissprot_benchmark.zip` | `data/swiss/` contains 280,971 targets, two 100-query panels, exclusions and groups. Structural scoring still requires coordinates or query-normalized TM scores. |
| `alignment_splits.zip` | `data/alignment/` contains indexes for 241 MALIDUP and 130 MALISAM pairs and `rebuild.py`, **not** the fragments or manual alignments. |

For retrieval, these files replace the corresponding data preparation steps, not sequence encoding. Training still requires the external supervision described below. For manual alignment F1, extract `alignment_benchmark/` from [PLMAlign v1.0.0](https://doi.org/10.5281/zenodo.11480660) and run:

```bash
python3 data/alignment/rebuild.py --alignment-dir raw/alignment_benchmark --out-dir data/manual
```

Use `data/manual/malidup/` or `data/manual/malisam/` in the [alignment examples](#manual-alignments-functional-sites-and-structural-probes). Functional-site evaluation requires separate annotations. See the archive's `DATA_LICENSES.md` and `THIRD_PARTY_NOTICES.md` for source-specific terms and citations.

---

## Training

Run from the repository root. Use `pip install -e '.[plm,benchmark]'` and build the kernels as above. Raw data, frozen PLMs and external binaries are not distributed here. Keep each input snapshot and use new output directories. For example, with the default ProstT5 config:

1. Extract `plmsearch_data.tar.gz` from [PLMSearch v1.0.0](https://zenodo.org/records/11480660) to `raw/plmsearch_data/`. Keep `train/scope40_train` and `scope_test` intact. The TM matrix has no IDs; `split` checks the FASTA hashes, not just sequence counts.
2. Extract [SCOPe](https://scop.berkeley.edu/downloads/) `pdbstyle-sel-gs-bib-40-2.01.tgz` to `raw/pdbstyle-2.01/`. Install Foldseek (training revision `ef4e960ab84fc502665eb7b84573dfff9c2aa89d`) and GTalign 1.1.2. The supervised stages use training structures only.
3. Run `split` first. It writes the ordered FASTAs, held-out labels, TM matrix, Global development ordinals and fold-disjoint H1/H2 partitions. **Only `split` is needed to evaluate a bundled checkpoint on SCOPe40.** The remaining stages write H1 labels, H2 anchors and frozen PLM features to the paths consumed by training.

```bash
python scripts/prepare_scope.py split --plmsearch-dir raw/plmsearch_data --out-dir data/prostt5
python scripts/prepare_scope.py 3di --structures raw/pdbstyle-2.01 --threads 16 --out-dir data/prostt5
python scripts/prepare_scope.py gtalign --structures raw/pdbstyle-2.01 --out-dir data/prostt5
python scripts/prepare_scope.py embed --config configs/prostt5.yaml --device cuda --out-dir data/prostt5
```

For a different backbone, change both `--config` and `--out-dir` to match `configs/<backbone>.yaml`. Reuse the split and structural supervision, not the embeddings.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_train_pipeline.sh \
    configs/prostt5.yaml runs/prostt5_s42 42 32
```

---

## Evaluation

The following Bash examples share a checkpoint and an encoding helper. Keep the encoder's `shards/` for full-database accuracy: the evaluator projects the pooled features again in FP32. Indexed retrieval and CPU timing use stored FP16 vectors with FP32 dot products. Index accessions, sequence hashes and checkpoint fingerprints must match.

```bash
ckpt=checkpoints/prostt5_s42
scope=data/prostt5
encode() {
    python scripts/encode_database.py --config configs/prostt5.yaml --ckpt-dir "$ckpt" \
        --fasta "$1" --out-dir "$2"
}
encode "$scope/test.fasta" indexes/scope
python scripts/evaluate_retrieval.py --benchmark scope --data-dir "$scope" \
    --db-index indexes/scope --ckpt-dir "$ckpt" --out-dir results/scope
```

`summary.json` records inputs, scoring settings, means and support. `per_query.tsv` retains the contributions and resampling groups. `hits.tsv` contains the first 50 ranked IDs **for export only**. AP uses the full positive denominator, including unreturned positives. SCOPe40 groups tied scores, removes nearer relatives after scoring, and reports family, cross-family superfamily and cross-superfamily fold MAP plus ROC1. Full unfiltered runs also report PLMSearch weighted AUPR through observed recall, without an artificial endpoint.

### CATH retrieval and localization

Use [CATH v4.3.0](https://download.cathdb.info/cath/releases/all-releases/v4_3_0/) classification and sequence files, [wwPDB SEQRES](https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz), [SIFTS](https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz) and MMseqs2. SEQRES and SIFTS are rolling sources: the paper used November 2026 SEQRES and 2026-11-15 SIFTS. New snapshots can change membership.

```bash
python scripts/prepare_cath.py \
    --domain-list raw/cath-domain-list-v4_3_0.txt --domall raw/cath-domain-boundaries-v4_3_0.txt \
    --unclassified raw/cath-unclassified-list-v4_3_0.txt --domain-fasta raw/cath-domain-seqs-v4_3_0.fa \
    --seqres raw/pdb_seqres.txt.gz --sifts raw/pdb_chain_uniprot.tsv.gz \
    --scope-train "$scope/scope_train.fasta" --threads 8 --out-dir data/cath

for split in chain_filtered nr95 domain_filtered; do
    d=data/cath/$split
    encode "$d/queries.fasta" "indexes/$split/domains"
    encode "$d/targets.fasta" "indexes/$split/chains"
    for direction in forward reverse; do
        q=domains; t=chains
        if [ "$direction" = reverse ]; then q=chains; t=domains; fi
        python scripts/evaluate_retrieval.py --benchmark cath --data-dir "$d" --direction "$direction" \
            --query-index "indexes/$split/$q" --db-index "indexes/$split/$t" --ckpt-dir "$ckpt" \
            --out-dir "results/${split}_${direction}"
    done
done
```

Each split stores packed positive and excluded masks (`labels.npz`), ordered FASTAs and one-based inclusive domain segments (`domains.tsv.gz`). Reverse search uses the full chain index but evaluates only chains with eligible positives. For the paper's Domain-Filtered split, check for 5,374 domains, 29,081 chains, 21,546 reverse queries and 1,150,727 positive pairs.

- Add `--regions` to a full Local or fused run for exact FP32 traceback over **every** positive pair, Region F1 and LocalizedHit@1. Add `--strata` in Forward for precision at original positive ranks by copy, domain share, continuity, position and sequence identity.
- For open-set confidence, use Domain-Filtered Reverse with `--mode indexed --open-set --open-draws 3000`. This restores orphan chains and fits thresholds on disjoint calibration groups. `joint_neg` uses calibration orphans only; `joint_supervised` is a separate labeled control. Omit `--open-draws` for point estimates.
- For `--mode indexed` the defaults are `--k-local 1000 --k-global 500`. SCOPe40 and CATH apply masks after the union, normalize eligible candidates, then append the remaining Global ranking for fused search. Indexed `--method local` uses only seeds, with no tail; `--method union-local` keeps the union and tail but ranks its head by SW. `--candidate-only` selects eligible CATH candidates before both quotas and omits the tail.
- `--method global`, `--method equal`, `--no-aa` and `--alphabet h1|h2` select controls. Single-alphabet runs without AA need both development-selected gap penalties. `--scores` accepts headerless `query target signed_score` rows (optionally `.gz`), keeping the best score per pair. Use `--method local` for a standalone ranker (no index needed) or `laf`/`equal` for a Global hybrid (missing local scores become zero). For fixed PfamClan candidates supply `--clans` (`id clan`) and `--ss-scores` (`query target score` for sole matches), both headerless.
- Add `--timing search --threads 32` instead of computing metrics for one warmup and three timed searches (512 CATH queries per direction, seed 53; all Swiss-Prot queries). `--timing end-to-end` on indexed CATH LAF includes fresh encoding of 128 queries with resident models. Timing excludes index construction and output. Control affinity, BLAS threads and host load separately.

Paired comparison: give run folders in matched seed order, or a single folder for a fixed predictor. Repeat `--a ... --b ...` six times for CATH Avg6; use both directions of each split. Differences are A minus B in fractions, with paired cluster intervals (3,000 draws, seed 53). Avg6 averages the six Bonferroni-adjusted endpoints.

```bash
python scripts/evaluate_retrieval.py --benchmark scope --data-dir "$scope" --db-index indexes/scope \
    --ckpt-dir "$ckpt" --method local --out-dir results/scope_local
python scripts/compare_retrieval.py --metric sf_map --a results/scope --b results/scope_local \
    --output results/paired.json
```

### Swiss-Prot

Use the uncompressed [AFDB v6 Swiss-Prot archive](https://alphafold.ebi.ac.uk/download), [Swiss-Prot](https://www.uniprot.org/help/downloads) release `2026_04`, MMseqs2 supporting `--prefilter-mode 2` and TM-align. `--scope-labels` also builds NR95 groups for paired intervals. The model offsets in `models.tsv` refer to this exact tar file.

```bash
python scripts/prepare_swiss.py --afdb raw/swissprot_pdb_v6.tar --uniprot raw/uniprot_sprot.fasta.gz \
    --scope-train "$scope/scope_train.fasta" --scope-test "$scope/test.fasta" \
    --scope-labels "$scope/test.tsv" --out-dir data/swiss --threads 8
encode data/swiss/targets.fasta indexes/swiss/targets
for panel in domains chains; do
    encode "data/swiss/$panel.fasta" "indexes/swiss/$panel"
    python scripts/evaluate_retrieval.py --benchmark swiss --queries "$panel" --data-dir data/swiss \
        --mode indexed --query-index "indexes/swiss/$panel" --db-index indexes/swiss/targets \
        --ckpt-dir "$ckpt" --out-dir "results/swiss_$panel"
    python scripts/evaluate_swiss.py --queries "$panel" --data-dir data/swiss \
        --hits "results/swiss_$panel/hits.tsv" --afdb raw/swissprot_pdb_v6.tar \
        --scope-structures raw/plmsearch_data/scope_test/structure --threads 8 \
        --output "results/swiss_$panel/tm.json"
done
```

Unlike CATH, Swiss-Prot masks apply before both indexed quotas. For another ranker use `query_id`, `rank` (one-based), `target_id` TSV columns. Replace coordinate inputs with `--tm-scores` (`query_id`, `target_id`, `tm_q` TSV) for cached, **query-normalized** TM-align scores. Missing ranks score zero; missing scores for returned pairs are errors. `--compare-with` subtracts a previous score JSON on the same panel.

### Manual alignments, functional sites and structural probes

Use the PLMAlign `alignment_benchmark/` tree with `pdblistdup.csv`, `pdblistsam.csv`, fragment PDBs and `*.manual.ali`. For manual F1 only use `--skip-functional` in place of the annotation, download and split flags. For functional endpoints, retain the public PDB, PDBe, UniProt and M-CSA cache; omit `--download` to replay offline. Repeat with `malisam` instead of `malidup`.

```bash
python scripts/prepare_alignment.py --alignment-dir raw/alignment_benchmark --benchmark malidup \
    --annotations-dir sources --download --split-dir "$scope" --out-dir data/malidup
encode data/malidup/fragments.fasta indexes/malidup
python scripts/evaluate_alignment.py --pairs data/malidup/pairs.json --index indexes/malidup \
    --ckpt-dir "$ckpt" --ablations --output results/malidup.json
```

For probes, use Biopython 1.86, Foldseek 10.941cd33 and conda-forge `dssp=4.6.1` with the `mkdssp` Python binding. To match the common Pearson support, run the [ProstT5 predictor](https://github.com/mheinzinger/ProstT5/blob/main/scripts/predict_3Di_encoderOnly.py) and supply its predictions. Without this reference the set of defined folds can differ.

```bash
python ProstT5/scripts/predict_3Di_encoderOnly.py --input "$scope/test.fasta" --output data/test_3di.fasta \
    --model models/prostt5 --half 1 --output_probs 0
python scripts/prepare_probes.py --fasta "$scope/test.fasta" --labels "$scope/test.tsv" \
    --structures raw/plmsearch_data/scope_test/structure --predicted-3di data/test_3di.fasta --out-dir data/probes
python scripts/evaluate_probes.py --data data/probes/sites.npz --index indexes/scope --output results/probes.json
```

---

## Bundled Checkpoints

Six stripped checkpoints (model weights, symmetric $32\times 32$ log-odds matrices, and calibrated alignment parameters) are included under `checkpoints/`:

| Checkpoint | Backbone | $D$ | Dual $(w_2, \text{open}, \text{ext})$ | Dual+AA $(w_2, \text{open}, \text{ext})$ |
|---|---|---:|---|---|
| `prostt5_s42` (default) | ProstT5 | 1024 | $(0.75, 6.0, 1.0)$ | $(0.75, 6.0, 1.0)$ |
| `prostt5_s43`, `prostt5_s44` | ProstT5 | 1024 | $(0.75, 6.0, 1.0)$ | $(0.75, 6.0, 1.0)$ |
| `prott5_s42` | ProtT5-XL | 1024 | $(0.50, 8.0, 1.0)$ | $(0.50, 6.0, 1.0)$ |
| `esm2_s42` | ESM-2-650M | 1280 | $(0.75, 10.0, 1.0)$ | $(0.75, 8.0, 1.0)$ |
| `esm1b_s42` | ESM-1b | 1280 | $(0.50, 6.0, 1.0)$ | $(0.50, 6.0, 1.0)$ |

---

## License

The Bifocal code is released under the [MIT License](LICENSE). The [benchmark data](#data-availability) retain their component-specific licenses.
