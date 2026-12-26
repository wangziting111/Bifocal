# Bifocal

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
│   ├── encode_database.py    # Single-pass streaming FASTA -> Bifocal index builder
│   ├── search.py             # Multi-scale search & optional Top-k traceback CLI
│   ├── train_global.py       # Train global projection head
│   ├── train_head1.py        # Train H1 (local geometry)
│   ├── train_head2_and_calibrate.py  # Train H2 (correspondence) & calibrate SW parameters
│   └── run_train_pipeline.sh # End-to-end 3-stage training script
└── tests/
    └── test_bifocal_cpu.py   # Pure-CPU verification suite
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

## Training

Training requires separately prepared SCOPe40-train sequences, frozen PLM residue/pooled embeddings, pairwise TM-scores, Foldseek 3Di labels, and GTalign residue correspondences configured in `configs/<backbone>.yaml`.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_train_pipeline.sh \
    configs/prostt5.yaml runs/prostt5_s42 42 32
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

This project is released under the [MIT License](LICENSE).
