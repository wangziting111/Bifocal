"""Python ctypes wrappers for exhaustive Dual / Dual+AA Smith-Waterman scoring and traceback."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np

CSRC_DIR = Path(__file__).resolve().parent / "csrc"


def validate_gap_penalties(gap_open: float, gap_extend: float) -> tuple[float, float]:
    go, ge = float(gap_open), float(gap_extend)
    if not (math.isfinite(go) and go >= 0.0):
        raise ValueError(f"gap_open must be finite and non-negative, got {gap_open}")
    if not (math.isfinite(ge) and ge >= 0.0):
        raise ValueError(f"gap_extend must be finite and non-negative, got {gap_extend}")
    return go, ge


def validate_matrix32(mat: np.ndarray, name: str) -> np.ndarray:
    """Validate and return a contiguous (32, 32) finite float32 substitution matrix."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    if arr.shape != (32, 32):
        raise ValueError(f"{name} must have shape (32, 32), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def validate_token_array(arr: np.ndarray, name: str, alphabet_size: int = 32) -> np.ndarray:
    """Validate a 1D uint8 token array with every symbol in [0, alphabet_size)."""
    raw = np.asarray(arr)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {raw.shape}")
    if raw.dtype != np.uint8:
        if raw.size and (int(raw.min()) < 0 or int(raw.max()) >= alphabet_size):
            raise ValueError(f"{name} token values must lie in [0, {alphabet_size})")
        out = np.ascontiguousarray(raw, dtype=np.uint8)
    else:
        out = np.ascontiguousarray(raw, dtype=np.uint8)
        if out.size and int(out.max()) >= alphabet_size:
            raise ValueError(
                f"{name} contains out-of-range token {int(out.max())} (alphabet size {alphabet_size})"
            )
    return out


def validate_packed_channels(
    offsets: np.ndarray,
    channels: list[tuple[str, np.ndarray]],
    role: str,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Validate monotonic int64 sequence offsets starting at 0 and matching uint8 channels."""
    offs = np.ascontiguousarray(offsets, dtype=np.int64)
    if offs.ndim != 1 or offs.size < 1:
        raise ValueError(f"{role} offsets must be a non-empty 1D int64 array, got shape {offs.shape}")
    if int(offs[0]) != 0:
        raise ValueError(f"{role} offsets must start at 0, got {int(offs[0])}")
    if offs.size > 1 and np.any(offs[1:] < offs[:-1]):
        raise ValueError(f"{role} offsets must be monotonically non-decreasing")
    total = int(offs[-1])
    validated: list[np.ndarray] = []
    for name, ch in channels:
        arr = validate_token_array(ch, name)
        if arr.size != total:
            raise ValueError(
                f"{role} channel {name} length ({arr.size}) != offsets[-1] ({total})"
            )
        validated.append(arr)
    return offs, validated


def _validate_out_buffer(out: np.ndarray | None, nq: int, nt: int) -> np.ndarray:
    if out is None:
        return np.empty((nq, nt), dtype=np.float32)
    if not isinstance(out, np.ndarray):
        raise TypeError("out must be a numpy.ndarray")
    if out.shape != (nq, nt):
        raise ValueError(f"out must have shape ({nq}, {nt}), got {out.shape}")
    if out.dtype != np.float32:
        raise ValueError(f"out must have dtype float32, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if not out.flags.writeable:
        raise ValueError("out must be writeable")
    return out


def pack_tokens(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-length uint8 token sequences into a contiguous buffer and int64 offsets."""
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    for i, s in enumerate(seqs):
        offsets[i + 1] = offsets[i] + len(s)
    buf = np.empty(int(offsets[-1]), dtype=np.uint8)
    for i, s in enumerate(seqs):
        arr = validate_token_array(s, f"seqs[{i}]")
        buf[offsets[i] : offsets[i + 1]] = arr
    return np.ascontiguousarray(buf, dtype=np.uint8), np.ascontiguousarray(offsets, dtype=np.int64)


class LocalAlignmentSW:
    """Exhaustive FP32 affine-gap Smith-Waterman scorer supporting Dual (2ch) and Dual+AA (3ch)."""

    def __init__(self, so_path: str | Path | None = None, threads: int = 32):
        path = Path(so_path) if so_path is not None else (CSRC_DIR / "libbifocal_sw_batch.so")
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing compiled SW library: {path}. Run `bash {CSRC_DIR / 'build.sh'}` first."
            )
        self.lib = ctypes.CDLL(str(path))
        self.lib.set_num_threads.argtypes = [ctypes.c_int]
        self.lib.set_num_threads(int(threads))

        def ptr(dt):
            return np.ctypeslib.ndpointer(dt, flags="C")
        self.fun_2ch = self.lib.score_db_2ch
        self.fun_2ch.argtypes = [
            ptr(np.uint8), ptr(np.uint8), ptr(np.int64), ctypes.c_int,
            ptr(np.uint8), ptr(np.uint8), ptr(np.int64), ctypes.c_int,
            ptr(np.float32), ptr(np.float32), ctypes.c_float, ctypes.c_float, ptr(np.float32),
        ]
        self.fun_2ch.restype = None

        self.fun_3ch = self.lib.score_db_3ch
        self.fun_3ch.argtypes = [
            ptr(np.uint8), ptr(np.uint8), ptr(np.uint8), ptr(np.int64), ctypes.c_int,
            ptr(np.uint8), ptr(np.uint8), ptr(np.uint8), ptr(np.int64), ctypes.c_int,
            ptr(np.float32), ptr(np.float32), ptr(np.float32),
            ctypes.c_float, ctypes.c_float, ptr(np.float32),
        ]
        self.fun_3ch.restype = None

    def score_packed_2ch(
        self,
        q1: np.ndarray, q2: np.ndarray, qo: np.ndarray,
        t1: np.ndarray, t2: np.ndarray, to: np.ndarray,
        m1: np.ndarray, m2: np.ndarray,
        gap_open: float, gap_extend: float,
        chunk_q: int = 64,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        if chunk_q <= 0:
            raise ValueError(f"chunk_q must be positive, got {chunk_q}")
        gap_open, gap_extend = validate_gap_penalties(gap_open, gap_extend)
        qo, [q1, q2] = validate_packed_channels(qo, [("q1", q1), ("q2", q2)], "query")
        to, [t1, t2] = validate_packed_channels(to, [("t1", t1), ("t2", t2)], "target")
        nq, nt = len(qo) - 1, len(to) - 1
        m1c = validate_matrix32(m1, "m1")
        m2c = validate_matrix32(m2, "m2")
        out = _validate_out_buffer(out, nq, nt)
        if nq == 0 or nt == 0:
            return out
        for first in range(0, nq, chunk_q):
            stop = min(first + chunk_q, nq)
            sub_qo = np.ascontiguousarray(qo[first : stop + 1] - qo[first], dtype=np.int64)
            self.fun_2ch(
                q1[qo[first] : qo[stop]], q2[qo[first] : qo[stop]], sub_qo, stop - first,
                t1, t2, to, nt, m1c, m2c, float(gap_open), float(gap_extend), out[first:stop],
            )
        return out

    def score_packed_3ch(
        self,
        q1: np.ndarray, q2: np.ndarray, qaa: np.ndarray, qo: np.ndarray,
        t1: np.ndarray, t2: np.ndarray, taa: np.ndarray, to: np.ndarray,
        m1: np.ndarray, m2: np.ndarray, m3: np.ndarray,
        gap_open: float, gap_extend: float,
        chunk_q: int = 64,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        if chunk_q <= 0:
            raise ValueError(f"chunk_q must be positive, got {chunk_q}")
        gap_open, gap_extend = validate_gap_penalties(gap_open, gap_extend)
        qo, [q1, q2, qaa] = validate_packed_channels(qo, [("q1", q1), ("q2", q2), ("qaa", qaa)], "query")
        to, [t1, t2, taa] = validate_packed_channels(to, [("t1", t1), ("t2", t2), ("taa", taa)], "target")
        nq, nt = len(qo) - 1, len(to) - 1
        m1c = validate_matrix32(m1, "m1")
        m2c = validate_matrix32(m2, "m2")
        m3c = validate_matrix32(m3, "m3")
        out = _validate_out_buffer(out, nq, nt)
        if nq == 0 or nt == 0:
            return out
        for first in range(0, nq, chunk_q):
            stop = min(first + chunk_q, nq)
            sub_qo = np.ascontiguousarray(qo[first : stop + 1] - qo[first], dtype=np.int64)
            self.fun_3ch(
                q1[qo[first] : qo[stop]], q2[qo[first] : qo[stop]], qaa[qo[first] : qo[stop]],
                sub_qo, stop - first,
                t1, t2, taa, to, nt,
                m1c, m2c, m3c, float(gap_open), float(gap_extend), out[first:stop],
            )
        return out

    def score_all(
        self,
        s1_q: list[np.ndarray], s2_q: list[np.ndarray],
        m1: np.ndarray, m2: np.ndarray,
        gap_open: float, gap_extend: float,
        s1_t: list[np.ndarray] | None = None, s2_t: list[np.ndarray] | None = None,
        aa_q: list[np.ndarray] | None = None, aa_t: list[np.ndarray] | None = None,
        m_aa: np.ndarray | None = None,
        chunk_q: int = 64,
    ) -> np.ndarray:
        if len(s1_q) != len(s2_q):
            raise ValueError(f"Query channel count mismatch: len(s1_q)={len(s1_q)} != len(s2_q)={len(s2_q)}")
        q1, qo = pack_tokens(s1_q)
        q2, qo2 = pack_tokens(s2_q)
        if not np.array_equal(qo, qo2):
            raise ValueError("Per-sequence lengths of s1_q and s2_q do not match")

        if s1_t is None and s2_t is None:
            is_self = True
            t1, t2, to = q1, q2, qo
        elif s1_t is not None and s2_t is not None:
            is_self = False
            if len(s1_t) != len(s2_t):
                raise ValueError(f"Target channel count mismatch: len(s1_t)={len(s1_t)} != len(s2_t)={len(s2_t)}")
            t1, to = pack_tokens(s1_t)
            t2, to2 = pack_tokens(s2_t)
            if not np.array_equal(to, to2):
                raise ValueError("Per-sequence lengths of s1_t and s2_t do not match")
        else:
            raise ValueError("Provide both s1_t and s2_t for cross-database search, or neither for self-search")

        if aa_q is not None or aa_t is not None or m_aa is not None:
            if aa_q is None or m_aa is None:
                raise ValueError("Dual+AA scoring requires both aa_q and m_aa")
            qaa, qo_aa = pack_tokens(aa_q)
            if not np.array_equal(qo, qo_aa):
                raise ValueError("Per-sequence lengths of aa_q and s1_q do not match")
            if is_self and aa_t is None:
                taa = qaa
            elif aa_t is not None:
                taa, to_aa = pack_tokens(aa_t)
                if not np.array_equal(to, to_aa):
                    raise ValueError("Per-sequence lengths of aa_t and s1_t do not match")
            else:
                raise ValueError("Cross-database Dual+AA scoring requires target amino-acid tokens (aa_t)")
            return self.score_packed_3ch(
                q1, q2, qaa, qo, t1, t2, taa, to, m1, m2, m_aa, gap_open, gap_extend, chunk_q=chunk_q
            )
        return self.score_packed_2ch(q1, q2, qo, t1, t2, to, m1, m2, gap_open, gap_extend, chunk_q=chunk_q)


class LocalAlignmentTraceback:
    """Exact affine-gap Smith-Waterman traceback for residue alignment and domain localization."""

    def __init__(self, so_path: str | Path | None = None):
        path = Path(so_path) if so_path is not None else (CSRC_DIR / "libbifocal_sw_traceback.so")
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing compiled traceback library: {path}. Run `bash {CSRC_DIR / 'build.sh'}` first."
            )
        self.lib = ctypes.CDLL(str(path))
        self.fn_2ch = self.lib.sw_traceback_2ch
        self.fn_2ch.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_char), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
        ]
        self.fn_2ch.restype = ctypes.c_int

        self.fn_3ch = self.lib.sw_traceback_3ch
        self.fn_3ch.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_char), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
        ]
        self.fn_3ch.restype = ctypes.c_int

    def align(
        self,
        q1: np.ndarray, q2: np.ndarray,
        t1: np.ndarray, t2: np.ndarray,
        m1: np.ndarray, m2: np.ndarray,
        gap_open: float, gap_extend: float,
        q_aa: np.ndarray | None = None,
        t_aa: np.ndarray | None = None,
        m_aa: np.ndarray | None = None,
    ) -> tuple[str, int, int, int, int, float]:
        """Return (ops, q_start, t_start, q_end, t_end, score) using Dual or Dual+AA SW."""
        q1 = validate_token_array(q1, "q1")
        q2 = validate_token_array(q2, "q2")
        t1 = validate_token_array(t1, "t1")
        t2 = validate_token_array(t2, "t2")
        if q1.size != q2.size or t1.size != t2.size:
            raise ValueError(
                f"Mismatched channel lengths in traceback: q=({q1.size}, {q2.size}), t=({t1.size}, {t2.size})"
            )
        gap_open, gap_extend = validate_gap_penalties(gap_open, gap_extend)
        m1 = validate_matrix32(m1, "m1")
        m2 = validate_matrix32(m2, "m2")
        cap = q1.size + t1.size + 1
        ops = ctypes.create_string_buffer(cap)
        qs, ts, qe, te, sc = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_float()
        if q_aa is not None or t_aa is not None or m_aa is not None:
            if q_aa is None or t_aa is None or m_aa is None:
                raise ValueError("Dual+AA traceback requires q_aa, t_aa, and m_aa together")
            q_aa = validate_token_array(q_aa, "q_aa")
            t_aa = validate_token_array(t_aa, "t_aa")
            if q_aa.size != q1.size or t_aa.size != t1.size:
                raise ValueError("AA sequence lengths must match H1/H2 lengths in traceback")
            m_aa = validate_matrix32(m_aa, "m_aa")
            cnt = self.fn_3ch(
                q1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                q2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                q_aa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q1.size,
                t1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                t2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                t_aa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), t1.size,
                m1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                m2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                m_aa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 32,
                float(gap_open), float(gap_extend), ops, cap,
                ctypes.byref(qs), ctypes.byref(ts), ctypes.byref(qe), ctypes.byref(te), ctypes.byref(sc),
            )
        else:
            cnt = self.fn_2ch(
                q1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                q2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q1.size,
                t1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                t2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), t1.size,
                m1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                m2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 32,
                float(gap_open), float(gap_extend), ops, cap,
                ctypes.byref(qs), ctypes.byref(ts), ctypes.byref(qe), ctypes.byref(te), ctypes.byref(sc),
            )
        if cnt < 0:
            raise RuntimeError(f"Smith-Waterman traceback failed with error code {cnt}")
        return ops.raw[:cnt].decode("ascii"), qs.value, ts.value, qe.value, te.value, sc.value
