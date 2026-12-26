"""Bifocal: Sequence-Only Protein Homology Search with Global Embeddings and Factorized Residue Alphabets."""
from __future__ import annotations

from .blosum62 import AA_ALPHABET, AA_TO_INDEX, blosum62_matrix, sequence_to_aa_indices
from .fusion import (
    DEFAULT_FUSION,
    FUSION_MODES,
    fuse_equal,
    fuse_laf,
    fuse_matrix_equal,
    fuse_matrix_laf,
)
from .io_utils import (
    atomic_save_json,
    atomic_save_npy,
    atomic_save_npz,
    atomic_save_torch,
    atomic_write_bytes,
    checkpoint_fingerprint,
    clean_aa,
    fasta_fingerprint,
    load_pooled_pkl,
    pack_10bit_tokens,
    read_fasta,
    unpack_10bit_tokens,
)
from .log_odds import fit_log_odds, load_matrix, matrix_from_counts, save_matrix
from .models import (
    CorrespondenceTokenizer,
    GuidedTokenizer,
    LinearCosineProjector,
    load_global_checkpoint,
    load_head1_checkpoint,
    load_head2_checkpoint,
)
from .prefilter import BifocalIndex, BifocalSearchEngine, PrefilterEngine, SearchHit
from .sw_engine import LocalAlignmentSW, LocalAlignmentTraceback, pack_tokens

__version__ = "1.0.0"

__all__ = [
    "AA_ALPHABET",
    "AA_TO_INDEX",
    "BifocalIndex",
    "BifocalSearchEngine",
    "CorrespondenceTokenizer",
    "DEFAULT_FUSION",
    "FUSION_MODES",
    "GuidedTokenizer",
    "LinearCosineProjector",
    "LocalAlignmentSW",
    "LocalAlignmentTraceback",
    "PrefilterEngine",
    "SearchHit",
    "atomic_save_json",
    "atomic_save_npy",
    "atomic_save_npz",
    "atomic_save_torch",
    "atomic_write_bytes",
    "blosum62_matrix",
    "checkpoint_fingerprint",
    "clean_aa",
    "fasta_fingerprint",
    "fit_log_odds",
    "fuse_equal",
    "fuse_laf",
    "fuse_matrix_equal",
    "fuse_matrix_laf",
    "load_global_checkpoint",
    "load_head1_checkpoint",
    "load_head2_checkpoint",
    "load_matrix",
    "load_pooled_pkl",
    "matrix_from_counts",
    "pack_10bit_tokens",
    "pack_tokens",
    "read_fasta",
    "save_matrix",
    "sequence_to_aa_indices",
    "unpack_10bit_tokens",
]
