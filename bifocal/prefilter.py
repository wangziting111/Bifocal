"""Coupled-seed multi-scale retrieval, Dual+AA / Dual SW reranking, and Length-Adaptive Fusion."""
from __future__ import annotations

import ctypes
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .blosum62 import blosum62_matrix
from .fusion import DEFAULT_FUSION, FUSION_MODES, fuse_equal, fuse_laf
from .io_utils import checkpoint_fingerprint, unpack_10bit_tokens
from .log_odds import load_matrix
from .sw_engine import (
    CSRC_DIR,
    LocalAlignmentTraceback,
    validate_gap_penalties,
    validate_matrix32,
    validate_packed_channels,
)

# Predefined coupled seed layouts: (slot_channels, slot_offsets)
SEED_SCHEMES: dict[str, tuple[list[int], list[int]]] = {
    # Default 20-bit spaced coupled seed: (Z1[i], Z2[i], Z1[i+3], Z2[i+3])
    "joint2_g3": ([0, 1, 0, 1], [0, 0, 3, 3]),
}


@dataclass
class SearchHit:
    target_idx: int
    target_id: str
    fused_score: float
    global_score: float
    local_score: float
    q_start: int | None = None
    q_end: int | None = None
    t_start: int | None = None
    t_end: int | None = None
    alignment_ops: str | None = None


@dataclass
class CandidateScores:
    """Unranked batch. Only the first counts[i] slots of each row are valid."""

    indices: np.ndarray
    counts: np.ndarray
    local: np.ndarray
    global_scores: np.ndarray | None
    timing: dict


@dataclass
class BifocalIndex:
    """In-memory database index loaded from a Bifocal index directory."""

    target_ids: list[str]
    global_vecs: np.ndarray         # (N, d) float32 contiguous
    z1: np.ndarray                  # (total_res,) uint8 contiguous
    z2: np.ndarray                  # (total_res,) uint8 contiguous
    offsets: np.ndarray             # (N + 1,) int64 contiguous
    aa: np.ndarray | None = None    # (total_res,) uint8 contiguous (0..20) for Dual+AA
    meta: dict | None = None        # Optional provenance metadata from index_meta.json

    def __post_init__(self) -> None:
        n = len(self.target_ids)
        self.global_vecs = np.ascontiguousarray(self.global_vecs, dtype=np.float32)
        if self.global_vecs.ndim != 2 or self.global_vecs.shape[0] != n:
            raise ValueError(
                f"global_vecs must have shape ({n}, D), got {self.global_vecs.shape}"
            )
        channels: list[tuple[str, np.ndarray]] = [("z1", self.z1), ("z2", self.z2)]
        if self.aa is not None:
            channels.append(("aa", self.aa))
        self.offsets, validated = validate_packed_channels(self.offsets, channels, "index")
        if len(self.offsets) != n + 1:
            raise ValueError(f"offsets length ({len(self.offsets)}) != len(target_ids) + 1 ({n + 1})")
        self.z1, self.z2 = validated[0], validated[1]
        if self.aa is not None:
            self.aa = validated[2]

    @classmethod
    def load(cls, index_dir: str | Path) -> "BifocalIndex":
        root = Path(index_dir)
        manifest = np.load(root / "acc_manifest.npz")
        target_ids = manifest["acc_ids"].astype(str).tolist()
        n = len(target_ids)

        prod_dir = root / "bifocal_index_all"
        g_fp16 = np.load(prod_dir / "global_fp16.npy")
        global_vecs = np.ascontiguousarray(g_fp16, dtype=np.float32)
        offsets = np.ascontiguousarray(np.load(prod_dir / "offsets_u64.npy"), dtype=np.int64)
        if global_vecs.ndim != 2 or len(global_vecs) != n or len(offsets) != n + 1:
            raise ValueError(f"Index shape mismatch in {root}")
        if int(offsets[0]) != 0 or (n > 0 and np.any(offsets[1:] < offsets[:-1])):
            raise ValueError(f"Invalid non-monotonic offsets in {root}")

        total_res = int(offsets[-1])
        packed = (prod_dir / "local_10bit.bin").read_bytes()
        z1, z2 = unpack_10bit_tokens(packed, total_res)

        aa_path = prod_dir / "aa_u8.bin"
        aa = None
        if aa_path.is_file():
            aa = np.ascontiguousarray(np.frombuffer(aa_path.read_bytes(), dtype=np.uint8))
            if len(aa) != total_res:
                raise ValueError(f"aa_u8.bin length ({len(aa)}) != total residues ({total_res})")

        meta_path = root / "index_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None

        return cls(
            target_ids=target_ids,
            global_vecs=global_vecs,
            z1=z1,
            z2=z2,
            offsets=offsets,
            aa=aa,
            meta=meta,
        )


class PrefilterEngine:
    """Low-level ctypes wrapper around libbifocal_prefilter.so."""

    def __init__(self, so_path: str | Path | None = None, threads: int = 32):
        path = Path(so_path) if so_path is not None else (CSRC_DIR / "libbifocal_prefilter.so")
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing compiled prefilter library: {path}. Run `bash {CSRC_DIR / 'build.sh'}` first."
            )
        lib = ctypes.CDLL(str(path))
        p_u8 = np.ctypeslib.ndpointer(np.uint8, flags="C")
        p_i32 = np.ctypeslib.ndpointer(np.int32, flags="C")
        p_i64 = np.ctypeslib.ndpointer(np.int64, flags="C")
        p_f32 = np.ctypeslib.ndpointer(np.float32, flags="C")
        p_u64 = np.ctypeslib.ndpointer(np.uint64, flags="C")

        lib.set_num_threads.argtypes = [ctypes.c_int]
        lib.set_num_threads(int(threads))

        lib.build_seed_index.argtypes = [
            p_u8, p_u8, p_i64, ctypes.c_int, ctypes.c_int, p_i32, p_i32,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.build_seed_index.restype = ctypes.c_void_p

        lib.free_seed_index.argtypes = [ctypes.c_void_p]

        lib.compute_b_star.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.compute_b_star.restype = ctypes.c_int

        lib.prefilter_queries.argtypes = [
            ctypes.c_void_p,
            p_u8, p_u8, p_i64, ctypes.c_int, p_u8, p_u8, p_i64, ctypes.c_int,
            p_f32, p_f32, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            p_i32, p_f32, p_i32, p_u64,
        ]
        lib.global_dot_omp.argtypes = [p_f32, ctypes.c_int, p_f32, ctypes.c_int, ctypes.c_int, p_f32]
        lib.union_seed_and_global_topg_omp.argtypes = [
            p_f32, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, p_i32, p_i32, ctypes.c_int,
        ]
        lib.score_cands_2ch_i16.argtypes = [
            p_u8, p_u8, p_i64, ctypes.c_int, p_u8, p_u8, p_i64,
            p_i32, p_i32, ctypes.c_int, p_f32, p_f32, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, p_f32, ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.score_cands_3ch_i16.argtypes = [
            p_u8, p_u8, p_u8, p_i64, ctypes.c_int, p_u8, p_u8, p_u8, p_i64,
            p_i32, p_i32, ctypes.c_int, p_f32, p_f32, p_f32, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, p_f32, ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib = lib


class BifocalSearchEngine:
    """High-level Bifocal multi-scale search engine (coupled seeds + global union + Dual+AA/Dual SW + LAF)."""

    def __init__(
        self,
        index: BifocalIndex,
        m1: np.ndarray,
        m2: np.ndarray,
        w2: float,
        gap_open: float,
        gap_extend: float,
        use_aa: bool = True,
        aa_weight: float = 1.0,
        scheme: str = "joint2_g3",
        target_stride: int = 2,
        threads: int = 32,
        so_path: str | Path | None = None,
        fusion_mode: str = DEFAULT_FUSION,
    ):
        if scheme not in SEED_SCHEMES:
            raise ValueError(f"Unknown seed scheme {scheme!r}; choose from {list(SEED_SCHEMES)}")
        if fusion_mode not in FUSION_MODES:
            raise ValueError(f"Unknown fusion mode {fusion_mode!r}; choose from {FUSION_MODES}")
        if int(target_stride) < 1:
            raise ValueError(f"target_stride must be >= 1, got {target_stride}")
        if use_aa and index.aa is None:
            raise ValueError("Dual+AA mode requires target amino-acid indices (index.aa); pass use_aa=False for Dual-only.")

        self.index = index
        self.gap_open, self.gap_extend = validate_gap_penalties(gap_open, gap_extend)
        self.w2 = float(w2)
        if not math.isfinite(self.w2):
            raise ValueError(f"w2 must be finite, got {w2}")
        self.aa_weight = float(aa_weight)
        if not math.isfinite(self.aa_weight):
            raise ValueError(f"aa_weight must be finite, got {aa_weight}")
        self.m1 = validate_matrix32(m1, "m1")
        self.m2 = validate_matrix32(m2, "m2")
        self.m2s = validate_matrix32(self.m2 * self.w2, "w2 * m2")
        self.use_aa = bool(use_aa)
        self.m_aa = validate_matrix32(blosum62_matrix(self.aa_weight), "m_aa") if self.use_aa else None
        self.scheme = scheme
        self.target_stride = int(target_stride)
        self.fusion_mode = fusion_mode

        self.traceback = LocalAlignmentTraceback()
        self.pf = PrefilterEngine(so_path=so_path, threads=threads)

        chans, offs = SEED_SCHEMES[scheme]
        ch_arr = np.asarray(chans, dtype=np.int32)
        of_arr = np.asarray(offs, dtype=np.int32)
        n_ent = ctypes.c_uint64(0)
        mem_b = ctypes.c_uint64(0)

        t0 = time.perf_counter()
        self._seed_ptr = self.pf.lib.build_seed_index(
            index.z1, index.z2, index.offsets, len(index.target_ids),
            len(chans), ch_arr, of_arr, self.target_stride, 0,
            ctypes.byref(n_ent), ctypes.byref(mem_b),
        )
        if not self._seed_ptr:
            raise RuntimeError("Failed to build Bifocal seed index (sequence count limit is 2^20).")
        self.build_sec = time.perf_counter() - t0
        self.seed_entries = int(n_ent.value)
        self.seed_ram_mib = float(mem_b.value) / (1024**2)

        b_ex, dw = ctypes.c_double(0.0), ctypes.c_double(0.0)
        db, ne, de, te = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        self.b_star = int(
            self.pf.lib.compute_b_star(
                self._seed_ptr, ctypes.byref(b_ex), ctypes.byref(db),
                ctypes.byref(ne), ctypes.byref(de), ctypes.byref(te), ctypes.byref(dw),
            )
        )
        self.b_star_work_pruned_frac = float(dw.value)

    @classmethod
    def from_checkpoint_dir(
        cls,
        index: BifocalIndex,
        ckpt_dir: str | Path,
        use_aa: bool = True,
        scheme: str = "joint2_g3",
        target_stride: int = 2,
        threads: int = 32,
        fusion_mode: str = DEFAULT_FUSION,
        w2: float | None = None,
        gap_open: float | None = None,
        gap_extend: float | None = None,
        aa_weight: float | None = None,
        verify_fingerprint: bool = True,
    ) -> "BifocalSearchEngine":
        cdir = Path(ckpt_dir)
        if verify_fingerprint and index.meta and "ckpt_fingerprint" in index.meta:
            ckpt_fp = checkpoint_fingerprint(cdir)
            if ckpt_fp != index.meta["ckpt_fingerprint"]:
                raise ValueError(
                    f"Checkpoint {cdir} does not match the checkpoint used to encode this database index "
                    f"(index={index.meta['ckpt_fingerprint'][:12]}..., ckpt={ckpt_fp[:12]}...)."
                )
        cal = json.loads((cdir / "calibration.json").read_text(encoding="utf-8"))
        cfg = cal["dual_aa"] if use_aa and "dual_aa" in cal else cal["dual"]
        return cls(
            index=index,
            m1=load_matrix(cdir / "m1_log_odds.npz"),
            m2=load_matrix(cdir / "m2_log_odds.npz"),
            w2=float(cfg["w2"]) if w2 is None else float(w2),
            gap_open=float(cfg["gap_open"]) if gap_open is None else float(gap_open),
            gap_extend=float(cfg["gap_extend"]) if gap_extend is None else float(gap_extend),
            use_aa=use_aa,
            aa_weight=float(cfg.get("aa_weight", 1.0)) if aa_weight is None else float(aa_weight),
            scheme=scheme,
            target_stride=target_stride,
            threads=threads,
            fusion_mode=fusion_mode,
        )

    def close(self) -> None:
        if getattr(self, "_seed_ptr", None):
            self.pf.lib.free_seed_index(self._seed_ptr)
            self._seed_ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def search_batch(
        self,
        q_global: np.ndarray,
        q1: np.ndarray,
        q2: np.ndarray,
        q_offsets: np.ndarray,
        q_aa: np.ndarray | None = None,
        k_local: int = 1000,
        k_global: int = 500,
        top_m: int = 32,
        top_out: int = 50,
        traceback_topk: int = 0,
        int16_scale: float = 4.0,
        fusion_mode: str | None = None,
    ) -> tuple[list[list[SearchHit]], dict]:
        """Run multi-scale candidate retrieval, Smith-Waterman alignment, and adaptive ranking."""
        mode = self.fusion_mode if fusion_mode is None else fusion_mode
        if mode not in FUSION_MODES:
            raise ValueError(f"Unknown fusion mode {mode!r}; choose from {FUSION_MODES}")
        batch = self.score_candidates(
            q_global, q1, q2, q_offsets, q_aa, k_local=k_local, k_global=k_global,
            top_m=top_m, int16_scale=int16_scale,
        )
        start = time.perf_counter()
        results = []
        for i, count in enumerate(batch.counts):
            ids = batch.indices[i, :count]
            qs = slice(int(q_offsets[i]), int(q_offsets[i + 1]))
            results.append(self._hits(
                ids, batch.global_scores[i, ids], batch.local[i, :count],
                q1[qs], q2[qs], None if q_aa is None else q_aa[qs], top_out, traceback_topk, mode,
            ))
        timing = batch.timing
        fusion_ms = 1000 * (time.perf_counter() - start) / len(results) if results else 0.0
        timing["ms_per_query_fuse_tb"] = round(fusion_ms, 3)
        timing["ms_per_query_total"] = round(timing["ms_per_query_total"] + fusion_ms, 3)
        timing["fusion_mode"] = mode
        return results, timing

    def score_candidates(
        self,
        q_global: np.ndarray,
        q1: np.ndarray,
        q2: np.ndarray,
        q_offsets: np.ndarray,
        q_aa: np.ndarray | None = None,
        *,
        k_local: int = 1000,
        k_global: int = 500,
        top_m: int = 32,
        int16_scale: float = 4.0,
        refill_mask: np.ndarray | None = None,
        local_only: bool = False,
    ) -> CandidateScores:
        """Score the whole union before benchmark exclusions, moment matching or truncation.

        With refill_mask, select both quotas among non-masked targets instead
        (Swiss-Prot). For Local alone, skip the global scan and union.
        """
        if k_local < 0 or k_global < 0 or top_m < 1:
            raise ValueError("Candidate budgets must be non-negative and top_m positive")
        if local_only and k_global:
            raise ValueError("local_only requires k_global=0")
        if self.use_aa and q_aa is None:
            raise ValueError("Dual+AA search requires query amino-acid indices (q_aa).")

        if not (math.isfinite(int16_scale) and int16_scale > 0.0):
            raise ValueError(f"int16_scale must be positive and finite, got {int16_scale}")
        max_abs_param = max(
            float(np.abs(self.m1).max()),
            float(np.abs(self.m2s).max()),
            float(np.abs(self.m_aa).max()) if self.m_aa is not None else 0.0,
            abs(self.gap_open),
            abs(self.gap_extend),
        )
        if max_abs_param * float(int16_scale) > 16000.0:
            raise ValueError(
                f"int16_scale={int16_scale} overflows signed INT16 quantization "
                f"(max |entry| * scale = {max_abs_param * float(int16_scale):.1f} > 16000)"
            )

        q_channels: list[tuple[str, np.ndarray]] = [("q1", q1), ("q2", q2)]
        if self.use_aa:
            q_channels.append(("q_aa", q_aa))
        q_offsets, q_valid = validate_packed_channels(q_offsets, q_channels, "query")
        q1, q2 = q_valid[0], q_valid[1]
        if self.use_aa:
            q_aa = q_valid[2]

        nq = len(q_offsets) - 1
        nt = len(self.index.target_ids)
        q_global = np.ascontiguousarray(q_global, dtype=np.float32)
        if q_global.ndim != 2 or q_global.shape[0] != nq:
            raise ValueError(
                f"q_global must have shape ({nq}, {self.index.global_vecs.shape[1]}), got {q_global.shape}"
            )
        dim = int(q_global.shape[1])
        if dim != int(self.index.global_vecs.shape[1]):
            raise ValueError(
                f"Query embedding dim ({dim}) != database embedding dim ({self.index.global_vecs.shape[1]})"
            )
        extra = 0
        if refill_mask is not None:
            if refill_mask.shape != (nq, nt) or refill_mask.dtype != np.bool_:
                raise ValueError("refill_mask must be a boolean query-by-target matrix")
            extra = int(refill_mask.sum(axis=1).max(initial=0))
        if nq == 0:
            return CandidateScores(
                np.empty((0, 0), np.int32), np.empty(0, np.int32), np.empty((0, 0), np.float32),
                None if local_only else np.empty((0, nt), np.float32), {
                "scoring_mode": "dual_aa" if self.use_aa else "dual",
                "n_queries": 0,
                "ms_per_query_seed": 0.0,
                "ms_per_query_global": 0.0,
                "ms_per_query_union": 0.0,
                "ms_per_query_sw16": 0.0,
                "ms_per_query_fuse_tb": 0.0,
                "ms_per_query_total": 0.0,
                "int16_fallbacks": 0,
                "b_star": self.b_star,
                "mean_candidates": 0.0,
            })

        t0 = time.perf_counter()
        k_local, k_global = min(nt, k_local), min(nt, k_global)
        fetch = min(nt, k_local + extra) if k_local else 0
        seed_cands = np.full((nq, max(fetch, 1)), -1, dtype=np.int32)
        seed_scores = np.zeros_like(seed_cands, dtype=np.float32)
        seed_cnts = np.zeros(nq, dtype=np.int32)
        stats_buf = np.zeros(4, dtype=np.uint64)

        if k_local > 0:
            self.pf.lib.prefilter_queries(
                self._seed_ptr,
                q1, q2, q_offsets, nq,
                self.index.z1, self.index.z2, self.index.offsets, nt,
                self.m1, self.m2, self.w2,
                self.w2, -1e9, 1e9, int(top_m), int(self.b_star),
                2, 0, 1, int(fetch),
                seed_cands, seed_scores, seed_cnts, stats_buf,
            )
            if extra:
                for i, n in enumerate(seed_cnts):
                    row = seed_cands[i, :n]
                    kept = row[~refill_mask[i, row]][:k_local]
                    row[:len(kept)] = kept
                    seed_cnts[i] = len(kept)
        t_seed = time.perf_counter()

        g_mat = None
        if not local_only:
            g_mat = np.empty((nq, nt), dtype=np.float32)
            self.pf.lib.global_dot_omp(q_global, nq, self.index.global_vecs, nt, dim, g_mat)
            if extra:
                g_mat[refill_mask] = -np.inf
        t_glob = time.perf_counter()

        if k_global:
            max_u = min(nt, k_local + k_global)
            union_cands = np.empty((nq, max_u), dtype=np.int32)
            union_cnts = np.zeros(nq, dtype=np.int32)
            self.pf.lib.union_seed_and_global_topg_omp(
                g_mat, nq, nt, seed_cands.ctypes.data, seed_cnts.ctypes.data,
                int(fetch), int(k_global), union_cands, union_cnts, int(max_u),
            )
            if extra and k_global > nt - extra:
                # A quota larger than the eligible pool can also nominate masked rows.
                for i, n in enumerate(union_cnts):
                    row = union_cands[i, :n]
                    kept = row[~refill_mask[i, row]]
                    row[:len(kept)] = kept
                    union_cnts[i] = len(kept)
        else:
            union_cands, union_cnts = seed_cands, seed_cnts
            max_u = fetch
        t_union = time.perf_counter()

        sw_scores = np.zeros((nq, max(max_u, 1)), dtype=np.float32)
        n_fb = ctypes.c_uint64(0)
        if max_u > 0:
            if self.use_aa:
                self.pf.lib.score_cands_3ch_i16(
                    q1, q2, q_aa, q_offsets, nq,
                    self.index.z1, self.index.z2, self.index.aa, self.index.offsets,
                    union_cands, union_cnts, int(max_u),
                    self.m1, self.m2s, self.m_aa, self.gap_open, self.gap_extend,
                    float(int16_scale), sw_scores, ctypes.byref(n_fb),
                )
            else:
                self.pf.lib.score_cands_2ch_i16(
                    q1, q2, q_offsets, nq,
                    self.index.z1, self.index.z2, self.index.offsets,
                    union_cands, union_cnts, int(max_u),
                    self.m1, self.m2s, self.gap_open, self.gap_extend,
                    float(int16_scale), sw_scores, ctypes.byref(n_fb),
                )
        t_sw = time.perf_counter()

        timing = {
            "scoring_mode": "dual_aa" if self.use_aa else "dual",
            "n_queries": nq,
            "ms_per_query_seed": round(1000.0 * (t_seed - t0) / max(nq, 1), 3),
            "ms_per_query_global": round(1000.0 * (t_glob - t_seed) / max(nq, 1), 3),
            "ms_per_query_union": round(1000.0 * (t_union - t_glob) / max(nq, 1), 3),
            "ms_per_query_sw16": round(1000.0 * (t_sw - t_union) / max(nq, 1), 3),
            "ms_per_query_total": round(1000.0 * (t_sw - t0) / nq, 3),
            "int16_fallbacks": int(n_fb.value),
            "b_star": self.b_star,
            "mean_candidates": round(float(union_cnts.mean()), 1),
        }
        return CandidateScores(union_cands, union_cnts, sw_scores, g_mat, timing)

    def _hits(
        self,
        cids: np.ndarray,
        g: np.ndarray,
        local: np.ndarray,
        q1: np.ndarray,
        q2: np.ndarray,
        q_aa: np.ndarray | None,
        top_out: int,
        traceback_topk: int,
        mode: str,
    ) -> list[SearchHit]:
        if not len(cids):
            return []
        if mode == "laf":
            offsets = self.index.offsets
            lengths = offsets[cids + 1] - offsets[cids]
            fused = fuse_laf(g, local, len(q1), lengths)
        else:
            fused = fuse_equal(g, local)
        hits: list[SearchHit] = []
        for rank, pos in enumerate(np.lexsort((cids, -fused))[:top_out]):
            idx = int(cids[pos])
            hit = SearchHit(
                idx,
                self.index.target_ids[idx],
                float(fused[pos]),
                float(g[pos]),
                float(local[pos]),
            )
            if rank < traceback_topk:
                span = slice(self.index.offsets[idx], self.index.offsets[idx + 1])
                t_aa_slice = None if (not self.use_aa or self.index.aa is None) else self.index.aa[span]
                ops, qs, ts, qe, te, _ = self.traceback.align(
                    q1, q2, self.index.z1[span], self.index.z2[span],
                    self.m1, self.m2s, self.gap_open, self.gap_extend,
                    q_aa=q_aa if self.use_aa else None,
                    t_aa=t_aa_slice,
                    m_aa=self.m_aa,
                )
                hit.q_start, hit.q_end = qs, qe
                hit.t_start, hit.t_end = ts, te
                hit.alignment_ops = ops
            hits.append(hit)
        return hits
