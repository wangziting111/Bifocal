#!/usr/bin/env python3
"""Pure-CPU verification suite for Bifocal (no GPU or external downloads required).

Verifies:
  1. Lossless 10-bit token packing and unpacking (1.25 B/res)
  2. BLOSUM62 bit-scale matrix, log-odds estimation, and LAF vs. equal-weight fusion
  3. All 6 bundled checkpoints (ProstT5 seeds 42-44, ProtT5-XL, ESM-2-650M, ESM-1b)
  4. Compiled C++ engines for Dual and Dual+AA exhaustive SW, traceback, and indexed search
  5. End-to-end index serialization and scripts/search.py CLI execution
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bifocal import (
    AA_ALPHABET,
    BifocalIndex,
    BifocalSearchEngine,
    LocalAlignmentSW,
    LocalAlignmentTraceback,
    atomic_save_json,
    atomic_save_npy,
    atomic_save_npz,
    atomic_write_bytes,
    blosum62_matrix,
    checkpoint_fingerprint,
    fit_log_odds,
    fuse_equal,
    fuse_laf,
    fuse_matrix_equal,
    fuse_matrix_laf,
    load_global_checkpoint,
    load_head1_checkpoint,
    load_head2_checkpoint,
    load_matrix,
    pack_10bit_tokens,
    pack_tokens,
    read_fasta,
    sequence_to_aa_indices,
    unpack_10bit_tokens,
)


def test_bitpacking() -> None:
    rng = np.random.default_rng(0)
    for n in (1, 3, 4, 5, 17, 4099):
        z1 = rng.integers(0, 32, size=n, dtype=np.uint8)
        z2 = rng.integers(0, 32, size=n, dtype=np.uint8)
        packed = pack_10bit_tokens(z1, z2)
        assert len(packed) == ((n + 3) // 4) * 5
        u1, u2 = unpack_10bit_tokens(packed, n)
        assert np.array_equal(z1, u1) and np.array_equal(z2, u2)


def test_blosum62_log_odds_and_laf() -> None:
    b62 = blosum62_matrix(1.0)
    assert b62.shape == (32, 32) and b62.dtype == np.float32
    np.testing.assert_array_equal(b62, b62.T)
    assert not b62[20:, :].any() and not b62[:, 20:].any()
    assert abs(float(b62[0, 0]) - 3.9291 * 0.5) < 1e-5
    np.testing.assert_array_equal(sequence_to_aa_indices(AA_ALPHABET), np.arange(21, dtype=np.uint8))

    rng = np.random.default_rng(1)
    tok = {f"p{i}": rng.integers(0, 32, size=80, dtype=np.uint8) for i in range(4)}
    idx = np.arange(50, dtype=np.int32)
    mat, _, stats = fit_log_odds(tok, [("p0", "p1", idx, idx), ("p2", "p3", idx, idx)], alphabet_size=32)
    assert mat.shape == (32, 32) and np.isfinite(mat).all()
    assert np.allclose(mat, mat.T, atol=1e-6)
    assert stats["alphabet_size"] == 32

    # Eligible items [0, 1] have matched mean and variance: equal fusion gives 0.5 each.
    # For length ratio r = 0.5, LAF boosts only the item with l_tilde > g to 0.75.
    g = np.array([0.0, 1.0, 99.0])
    l_sc = np.array([1.0, 0.0, 200.0])
    keep = np.array([True, True, False])
    for t_len in (50, 200):
        out = fuse_laf(g, l_sc, 100, np.array([t_len, t_len, 10]), eligible=keep)
        np.testing.assert_allclose(out, [0.75, 0.5, -np.inf])
    np.testing.assert_allclose(fuse_laf(g[:2], l_sc[:2], 100, np.array([100, 100])), [0.5, 0.5])
    np.testing.assert_allclose(fuse_equal(g[:2], l_sc[:2]), [0.5, 0.5])
    assert np.isneginf(fuse_laf(g, l_sc, 100, np.array([50, 20, 30]), eligible=np.zeros(3, dtype=bool))).all()

    mat_laf = fuse_matrix_laf(g[:2][None, :], l_sc[:2][None, :], np.array([100]), np.array([200, 200]))
    np.testing.assert_allclose(mat_laf[0], [0.75, 0.5])
    mat_eq = fuse_matrix_equal(g[:2][None, :], l_sc[:2][None, :])
    np.testing.assert_allclose(mat_eq[0], [0.5, 0.5])


def test_checkpoints_and_forward() -> None:
    ckpt_root = REPO_ROOT / "checkpoints"
    expected = [
        ("prostt5_s42", 1024),
        ("prostt5_s43", 1024),
        ("prostt5_s44", 1024),
        ("prott5_s42", 1024),
        ("esm2_s42", 1280),
        ("esm1b_s42", 1280),
    ]
    device = torch.device("cpu")
    with torch.inference_mode():
        for name, dim in expected:
            cdir = ckpt_root / name
            gm, _ = load_global_checkpoint(cdir / "global_projector.pt", device)
            h1, _ = load_head1_checkpoint(cdir / "head1_tokenizer.pt", device)
            h2, _ = load_head2_checkpoint(cdir / "head2_tokenizer.pt", device)
            m1 = load_matrix(cdir / "m1_log_odds.npz")
            m2 = load_matrix(cdir / "m2_log_odds.npz")
            cal = json.loads((cdir / "calibration.json").read_text(encoding="utf-8"))
            assert "dual" in cal and "dual_aa" in cal

            x = torch.randn(48, dim, dtype=torch.float32)
            u = gm.encode(x.mean(dim=0, keepdim=True))
            z1 = h1.encode_hard(x).numpy()
            z2 = h2.encode_hard(x).numpy()
            assert u.shape == (1, 256) and abs(float(u.norm()) - 1.0) < 1e-4
            assert z1.shape == (48,) and z2.shape == (48,)
            assert int(z1.max()) < 32 and int(z2.max()) < 32
            assert m1.shape == (32, 32) and m2.shape == (32, 32)
            assert np.isfinite(m1).all() and np.isfinite(m2).all()


def test_cpp_engines_and_cli_search() -> None:
    cdir = REPO_ROOT / "checkpoints/prostt5_s42"
    m1 = load_matrix(cdir / "m1_log_odds.npz")
    m2 = load_matrix(cdir / "m2_log_odds.npz")
    cal = json.loads((cdir / "calibration.json").read_text(encoding="utf-8"))["dual_aa"]
    w2, go, ge = float(cal["w2"]), float(cal["gap_open"]), float(cal["gap_extend"])
    m2s = np.ascontiguousarray(m2 * w2, dtype=np.float32)
    m_aa = blosum62_matrix(float(cal["aa_weight"]))

    # Synthetic embedded-domain test: query domain embedded at [120:220] inside target #0 (L=360).
    rng = np.random.default_rng(42)
    n_targets = 64
    q1_seq = rng.integers(0, 32, size=100, dtype=np.uint8)
    q2_seq = rng.integers(0, 32, size=100, dtype=np.uint8)
    qaa_seq = rng.integers(0, 20, size=100, dtype=np.uint8)

    t1_list = [rng.integers(0, 32, size=int(rng.integers(120, 360)), dtype=np.uint8) for _ in range(n_targets)]
    t2_list = [rng.integers(0, 32, size=len(s), dtype=np.uint8) for s in t1_list]
    taa_list = [rng.integers(0, 20, size=len(s), dtype=np.uint8) for s in t1_list]
    t1_list[0] = rng.integers(0, 32, size=360, dtype=np.uint8)
    t2_list[0] = rng.integers(0, 32, size=360, dtype=np.uint8)
    taa_list[0] = rng.integers(0, 20, size=360, dtype=np.uint8)
    t1_list[0][120:220] = q1_seq
    t2_list[0][120:220] = q2_seq
    taa_list[0][120:220] = qaa_seq

    sw = LocalAlignmentSW(threads=4)
    sc_dual = sw.score_all([q1_seq], [q2_seq], m1, m2s, go, ge, t1_list, t2_list)[0]
    sc_zero_aa = sw.score_all(
        [q1_seq], [q2_seq], m1, m2s, go, ge, t1_list, t2_list,
        aa_q=[qaa_seq], aa_t=taa_list, m_aa=np.zeros_like(m_aa),
    )[0]
    np.testing.assert_array_equal(sc_dual, sc_zero_aa)

    sc_dual_aa = sw.score_all(
        [q1_seq], [q2_seq], m1, m2s, go, ge, t1_list, t2_list,
        aa_q=[qaa_seq], aa_t=taa_list, m_aa=m_aa,
    )[0]
    assert int(np.argmax(sc_dual)) == 0
    assert int(np.argmax(sc_dual_aa)) == 0
    assert float(sc_dual_aa[0]) > float(sc_dual[0])

    tb = LocalAlignmentTraceback()
    ops2, qs2, ts2, qe2, te2, sc2 = tb.align(q1_seq, q2_seq, t1_list[0], t2_list[0], m1, m2s, go, ge)
    assert abs(sc2 - float(sc_dual[0])) < 1e-2
    assert (qs2, qe2, ts2, te2, len(ops2)) == (0, 100, 120, 220, 100)

    ops3, qs3, ts3, qe3, te3, sc3 = tb.align(
        q1_seq, q2_seq, t1_list[0], t2_list[0], m1, m2s, go, ge,
        q_aa=qaa_seq, t_aa=taa_list[0], m_aa=m_aa,
    )
    assert abs(sc3 - float(sc_dual_aa[0])) < 1e-2
    assert (qs3, qe3, ts3, te3, len(ops3)) == (0, 100, 120, 220, 100)

    t1_buf, t_offs = pack_tokens(t1_list)
    t2_buf, _ = pack_tokens(t2_list)
    taa_buf, _ = pack_tokens(taa_list)
    g_vecs = rng.normal(size=(n_targets, 256)).astype(np.float32)
    g_vecs /= np.linalg.norm(g_vecs, axis=1, keepdims=True)
    # Give target #0 an orthogonal global vector so seed prefiltering must genuinely find it.
    q_vec = rng.normal(size=(1, 256)).astype(np.float32)
    q_vec -= (q_vec @ g_vecs[0:1].T) * g_vecs[0:1]
    q_vec /= np.linalg.norm(q_vec, axis=1, keepdims=True)

    idx = BifocalIndex(
        target_ids=[f"T{i:04d}" for i in range(n_targets)],
        global_vecs=np.ascontiguousarray(g_vecs, dtype=np.float32),
        z1=t1_buf,
        z2=t2_buf,
        offsets=t_offs,
        aa=taa_buf,
    )
    q1_b, q_o = pack_tokens([q1_seq])
    q2_b, _ = pack_tokens([q2_seq])
    qaa_b, _ = pack_tokens([qaa_seq])

    # Dual+AA + LAF with default target_stride=2, plus seed-only (k_global=0) verification
    engine_aa = BifocalSearchEngine.from_checkpoint_dir(idx, cdir, use_aa=True, target_stride=2, threads=4)
    try:
        hits_seed_only, _ = engine_aa.search_batch(
            q_vec, q1_b, q2_b, q_o, q_aa=qaa_b,
            k_local=32, k_global=0, top_m=32, top_out=5, traceback_topk=1,
        )
        assert hits_seed_only[0][0].target_id == "T0000"

        hits_aa, timing_aa = engine_aa.search_batch(
            q_vec, q1_b, q2_b, q_o, q_aa=qaa_b,
            k_local=32, k_global=16, top_m=32, top_out=5, traceback_topk=2,
        )
    finally:
        engine_aa.close()

    sc_qref = sw.score_all(
        [q1_seq], [q2_seq],
        np.rint(m1 * 4.0) / 4.0, np.rint(m2s * 4.0) / 4.0, go, ge,
        [t1_list[0]], [t2_list[0]],
        aa_q=[qaa_seq], aa_t=[taa_list[0]], m_aa=np.rint(m_aa * 4.0) / 4.0,
    )[0, 0]
    top_aa = hits_aa[0][0]
    assert top_aa.target_id == "T0000" and top_aa.t_start == 120 and top_aa.t_end == 220
    assert timing_aa["scoring_mode"] == "dual_aa" and timing_aa["fusion_mode"] == "laf"
    assert top_aa.local_score == float(sc_qref)
    assert abs(top_aa.local_score - float(sc_dual_aa[0])) / float(sc_dual_aa[0]) < 0.02

    # Explicit INT16 saturation -> exact FP32 fallback test (score > 30000 in scaled INT16)
    long_q1 = np.tile(q1_seq, 10)  # 1000 residues -> quantized score ~ 38,000 > 30,000
    long_q2 = np.tile(q2_seq, 10)
    long_aa = np.tile(qaa_seq, 10)
    long_fp32 = sw.score_all(
        [long_q1], [long_q2], m1, m2s, go, ge, [long_q1], [long_q2],
        aa_q=[long_aa], aa_t=[long_aa], m_aa=m_aa,
    )[0, 0]
    l_z1, l_offs = pack_tokens([long_q1])
    l_z2, _ = pack_tokens([long_q2])
    l_aa, _ = pack_tokens([long_aa])
    l_idx = BifocalIndex(
        target_ids=["LONG0"],
        global_vecs=np.ones((1, 256), dtype=np.float32) / np.sqrt(256.0),
        z1=l_z1, z2=l_z2, offsets=l_offs, aa=l_aa,
    )
    eng_fb = BifocalSearchEngine.from_checkpoint_dir(l_idx, cdir, use_aa=True, target_stride=2, threads=2)
    try:
        fb_hits, fb_timing = eng_fb.search_batch(
            l_idx.global_vecs, l_z1, l_z2, l_offs, q_aa=l_aa,
            k_local=1, k_global=1, top_m=32, top_out=1,
        )
    finally:
        eng_fb.close()
    assert fb_timing["int16_fallbacks"] >= 1
    assert abs(fb_hits[0][0].local_score - float(long_fp32)) < 1e-2

    # Dual-only + Equal control
    engine_dual = BifocalSearchEngine.from_checkpoint_dir(
        idx, cdir, use_aa=False, target_stride=1, threads=4, fusion_mode="equal"
    )
    try:
        hits_dual, timing_dual = engine_dual.search_batch(
            q_vec, q1_b, q2_b, q_o,
            k_local=32, k_global=16, top_m=32, top_out=5, traceback_topk=1,
        )
    finally:
        engine_dual.close()

    assert hits_dual[0][0].target_id == "T0000"
    assert timing_dual["scoring_mode"] == "dual" and timing_dual["fusion_mode"] == "equal"

    # Disk round-trip, provenance check, and scripts/search.py CLI smoke test
    ckpt_fp = checkpoint_fingerprint(cdir)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for name, ids, gv, z1, z2, aa, offs in [
            ("db", idx.target_ids, g_vecs, t1_buf, t2_buf, taa_buf, t_offs),
            ("q", ["Q0000"], q_vec, q1_b, q2_b, qaa_b, q_o),
        ]:
            root = tmp_path / name
            prod = root / "bifocal_index_all"
            prod.mkdir(parents=True)
            atomic_save_npz(root / "acc_manifest.npz", acc_ids=np.array(ids))
            atomic_save_npy(prod / "global_fp16.npy", gv.astype(np.float16))
            atomic_save_npy(prod / "offsets_u64.npy", offs.astype(np.uint64))
            atomic_write_bytes(prod / "local_10bit.bin", pack_10bit_tokens(z1, z2))
            atomic_write_bytes(prod / "aa_u8.bin", aa.tobytes())
            atomic_save_json(
                {"framework": "Bifocal", "backbone": "prostt5", "ckpt_fingerprint": ckpt_fp},
                root / "index_meta.json",
            )

        # Mismatched checkpoint must be rejected automatically via index_meta.json
        loaded_db = BifocalIndex.load(tmp_path / "db")
        try:
            BifocalSearchEngine.from_checkpoint_dir(loaded_db, REPO_ROOT / "checkpoints/prostt5_s43")
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for mismatched checkpoint fingerprint")

        out_tsv = tmp_path / "hits.tsv"
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/search.py"),
                "--db-index", str(tmp_path / "db"),
                "--query-index", str(tmp_path / "q"),
                "--ckpt-dir", str(cdir),
                "--output-tsv", str(out_tsv),
                "--target-stride", "1",
                "--k-local", "32",
                "--k-global", "16",
                "--top-out", "5",
                "--traceback-topk", "1",
                "--threads", "4",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        lines = out_tsv.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 6
        first_hit = lines[1].split("\t")
        assert first_hit[0] == "Q0000" and first_hit[2] == "T0000"
        assert first_hit[8] == "120" and first_hit[9] == "220"


def test_input_and_buffer_validation() -> None:
    def _expect_value_error(fn, label: str) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"Expected ValueError for {label}")

    # Truncated 10-bit buffer
    z = np.zeros(8, dtype=np.uint8)
    packed = pack_10bit_tokens(z, z)
    _expect_value_error(lambda: unpack_10bit_tokens(packed[:-5], 8), "truncated 10-bit buffer")

    # Native SW / buffer validation
    sw = LocalAlignmentSW(threads=2)
    m = np.eye(32, dtype=np.float32)
    ok = np.zeros(10, dtype=np.uint8)
    bad_tok = np.array([0, 32], dtype=np.uint8)
    offs = np.array([0, 10], dtype=np.int64)
    _expect_value_error(
        lambda: sw.score_packed_2ch(ok, ok, offs, ok, ok, offs, np.eye(21, dtype=np.float32), m, 6.0, 1.0),
        "non-(32,32) substitution matrix",
    )
    _expect_value_error(
        lambda: sw.score_packed_2ch(bad_tok, np.zeros(2, dtype=np.uint8), np.array([0, 2]), ok, ok, offs, m, m, 6.0, 1.0),
        "out-of-range token >= 32",
    )
    _expect_value_error(
        lambda: sw.score_packed_2ch(ok, ok, offs, ok, ok, offs, m, m, 6.0, 1.0, out=np.empty((1, 2), dtype=np.float32)),
        "mismatched output buffer shape",
    )
    _expect_value_error(
        lambda: sw.score_all([ok], [ok], m, m, 6.0, 1.0, [ok], [ok], aa_q=[ok], m_aa=m),
        "cross-database Dual+AA without aa_t",
    )
    _expect_value_error(
        lambda: sw.score_packed_2ch(ok, ok, offs, ok, ok, offs, m, m, -1.0, 1.0),
        "negative gap_open penalty",
    )
    _expect_value_error(
        lambda: sw.score_packed_2ch(ok, ok, offs, ok, ok, offs, m, m, 6.0, float("nan")),
        "NaN gap_extend penalty",
    )

    # INT16 scale overflow & dimension mismatch
    _expect_value_error(
        lambda: BifocalSearchEngine(
            BifocalIndex(["T0"], np.ones((1, 8), dtype=np.float32), ok, ok, offs, aa=ok),
            m, m, 0.5, -1.0, 1.0, use_aa=False, target_stride=1, threads=2,
        ),
        "negative gap_open in search engine",
    )
    _expect_value_error(
        lambda: BifocalSearchEngine(
            BifocalIndex(["T0"], np.ones((1, 8), dtype=np.float32), ok, ok, offs, aa=ok),
            m, m, 0.5, 6.0, float("nan"), use_aa=False, target_stride=1, threads=2,
        ),
        "NaN gap_extend in search engine",
    )
    idx = BifocalIndex(
        target_ids=["T0"],
        global_vecs=np.ones((1, 8), dtype=np.float32),
        z1=ok, z2=ok, offsets=offs, aa=ok,
    )
    eng = BifocalSearchEngine(idx, m, m, 0.5, 6.0, 1.0, use_aa=False, target_stride=1, threads=2)
    try:
        _expect_value_error(
            lambda: eng.search_batch(np.ones((1, 16), dtype=np.float32), ok, ok, offs),
            "query/database embedding dim mismatch",
        )
        _expect_value_error(
            lambda: eng.search_batch(np.ones((1, 8), dtype=np.float32), ok, ok, offs, int16_scale=4096.0),
            "INT16 quantization overflow scale",
        )
    finally:
        eng.close()

    # FASTA validation (duplicate IDs, empty sequence, empty file)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        dup = p / "dup.fasta"
        dup.write_text(">a\nACDE\n>a\nFGHI\n", encoding="utf-8")
        _expect_value_error(lambda: read_fasta(dup), "duplicate FASTA ID")
        empty_seq = p / "empty_seq.fasta"
        empty_seq.write_text(">a\n---\n", encoding="utf-8")
        _expect_value_error(lambda: read_fasta(empty_seq), "empty FASTA sequence")
        empty_file = p / "empty.fasta"
        empty_file.write_text("\n", encoding="utf-8")
        _expect_value_error(lambda: read_fasta(empty_file), "empty FASTA file")


if __name__ == "__main__":
    test_bitpacking()
    test_blosum62_log_odds_and_laf()
    test_checkpoints_and_forward()
    test_cpp_engines_and_cli_search()
    test_input_and_buffer_validation()
    print("=== ALL BIFOCAL CPU TESTS PASSED ===")
