"""Edge cases for the AFDB panels and directed Swiss-Prot scoring."""
from __future__ import annotations

import argparse
import gzip
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from bifocal.swiss_data import (
    ca_sequence,
    chain_exclusions,
    confident_models,
    indexed_model,
    near_domain,
    sample_queries,
    single_models,
    swiss_accessions,
)
from scripts.evaluate_swiss import compare, coordinate_file, evaluate, parse_tmalign


def atom(i: int, aa: str, plddt: float, alt: str = " ") -> bytes:
    line = (f"ATOM  {i:5}  CA {alt}{aa} A{i:4}    "
            f"{1.0:8.3f}{2.0:8.3f}{3.0:8.3f}{1.0:6.2f}{plddt:6.2f}           C\n")
    return line.encode("ascii")


class SwissPreparationTest(unittest.TestCase):
    def test_single_fragment_accession_screen_uses_model_sequence_and_ca_mean(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            fasta = directory / "uniprot.fasta.gz"
            with gzip.open(fasta, "wt") as handle:
                handle.write(">sp|A|A_SPECIES description\nTT\n>sp|B|B_SPECIES\nS\n>sp|C|C_SPECIES\nP\n")
            archive = directory / "models.tar"
            with tarfile.open(archive, "w") as out:
                for name, pdb in [
                    ("C-F2", atom(1, "PRO", 90)),
                    ("B-F1", atom(1, "SER", 69.99)),
                    ("A-F1", atom(1, "CYS", 0, "B") + atom(1, "GLY", 60) +
                     atom(1, "SER", 0, "A") + atom(2, "SEC", 80)),
                    ("C-F1", atom(1, "PRO", 90)),
                    ("D-F1", atom(1, "VAL", 99)),
                ]:
                    data = gzip.compress(pdb)
                    member = tarfile.TarInfo(f"models/AF-{name}-model_v6.pdb.gz")
                    member.size = len(data)
                    out.addfile(member, io.BytesIO(data))
            models = single_models(archive)
            self.assertEqual(set(models), {"A", "B", "D"})
            kept = confident_models(archive, models, swiss_accessions(fasta), 1)
            self.assertEqual(kept, {"A": "GU"})
            with archive.open("rb") as handle:
                pdb = indexed_model(handle, "A", models["A"].offset)
                self.assertEqual(ca_sequence(pdb, "A")[0], "GU")
                with self.assertRaisesRegex(ValueError, "index mismatch"):
                    indexed_model(handle, "A", models["B"].offset)

    def test_sampling_preserves_fasta_order_and_chain_aliases(self):
        targets = {"Z": "AA", "A": "DD", "M": "DD", "C": "AA", "P": "ACDE"}
        sampled = sample_queries(targets, 2, seed=42)
        self.assertEqual(list(sampled), ["Z", "C"])
        self.assertEqual(chain_exclusions(sampled, targets),
                         {("Z", "Z"), ("C", "Z"), ("Z", "C"), ("C", "C")})
        with self.assertRaisesRegex(ValueError, "same accession"):
            chain_exclusions({"Z": "ACDE"}, targets)

    def test_one_alignment_inclusive_thresholds_and_no_target_coverage_gate(self):
        # 19/20 identical columns, 20/25 query span, only 19/99 target span.
        query, target = "A" * 25, "C" * 80 + "A" * 19
        fields = ["6", "25", "25", "81", "99", "99", "A" * 20, "-" + "A" * 19]
        self.assertTrue(near_domain(query, target, fields))
        self.assertFalse(near_domain("C" + query, target, ["7", "26", "26", *fields[3:]]))
        # Two gaps in twenty columns: identical among aligned residues, but only 90% overall.
        self.assertFalse(near_domain(query, target, ["6", "25", "25", "82", "99", "99",
                                                       "A" * 20, "--" + "A" * 18]))
        with self.assertRaisesRegex(ValueError, "coordinates"):
            near_domain(query, target, ["6", "25", "24", *fields[3:]])

    def test_identity_uses_original_letters_not_aligner_recoding(self):
        fields = ["1", "10", "10", "1", "10", "10", "XAAAAAAAAA", "XAAAAAAAAA"]
        self.assertFalse(near_domain("UAAAAAAAAA", "XAAAAAAAAA", fields))


class SwissScoringTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "targets.fasta").write_text(">A\nAAA\n>B\nBBB\n>C\nCCC\n")
        (root / "domains.fasta").write_text(">d1\nACD\n>d2\nACG\n")
        (root / "domains_excluded.tsv").write_text("query_id\ttarget_id\nd1\tC\n")
        self.args = argparse.Namespace(
            data_dir=root, hits=root / "hits.tsv", queries="domains", query_ids=None,
            k=[1, 2, 3], tm_scores=root / "scores.tsv", afdb=None, target_structures=None,
        )
        self.header = "query_id\trank\ttarget_id\textra\n"
        self.args.hits.write_text(self.header + "d1\t3\tB\tx\nd1\t1\tA\ty\n")
        self.args.tm_scores.write_text("query_id\ttarget_id\ttm_q\ttm_t\nd1\tA\t0.5\t0.8\nd1\tB\t0.7\t0.9\n")

    def test_sparse_ranks_absent_queries_and_strict_precision(self):
        metrics = evaluate(self.args)["metrics"]
        self.assertEqual(metrics["1"]["mean_tm"], 0.25)
        self.assertEqual(metrics["1"]["precision"], 0)
        self.assertEqual(metrics["2"]["mean_tm"], 0.125)
        self.assertAlmostEqual(metrics["3"]["mean_tm"], 0.2)
        self.assertEqual(metrics["3"]["precision"], 1 / 6)
        self.assertEqual(metrics["3"]["missing_slots"], 4)
        self.args.query_ids = self.args.data_dir / "queries.txt"
        self.args.query_ids.write_text("d2\n")
        self.assertEqual(evaluate(self.args)["metrics"]["3"]["missing_slots"], 3)
        self.args.query_ids.write_text("d1\nd1\n")
        with self.assertRaisesRegex(ValueError, "distinct"):
            evaluate(self.args)

    def test_paired_tm_keeps_missing_queries_and_clusters(self):
        both = evaluate(self.args)
        self.args.hits.write_text(self.header)
        empty = evaluate(self.args)
        diff = compare(both, empty, {"d1": "a", "d2": "a"})
        self.assertEqual(diff["metrics"]["1"]["mean_tm"]["ci95"], [.25, .25])
        self.args.k = [1]
        with self.assertRaisesRegex(ValueError, "same panel"):
            compare(both, evaluate(self.args), {"d1": "a", "d2": "a"})

    def test_reject_repeated_rank_target_masked_or_unknown_id(self):
        for row in ["d1\t1\tB", "d1\t2\tA", "d1\t0\tB", "d1\t2\tC", "d2\t1\tX", "A\t1\td1"]:
            with self.subTest(row=row):
                self.args.hits.write_text(self.header + "d1\t1\tA\tx\n" + row + "\ty\n")
                with self.assertRaises(ValueError):
                    evaluate(self.args)

    def test_reversed_missing_or_invalid_scores_are_not_misses(self):
        self.args.k = [1]
        for score in ["A\td1\t0.8", "d1\tA\tnan", "d1\tA\t1.1", "d1\tA\t0.5\nd1\tA\t0.9"]:
            with self.subTest(score=score):
                self.args.tm_scores.write_text("query\ttarget\ttm_q\n" + score + "\n")
                with self.assertRaises(ValueError):
                    evaluate(self.args)

    def test_domain_modified_residues_do_not_hide_sequence_mismatch(self):
        path = self.args.data_dir / "d1"
        path.write_bytes(atom(1, "ALA", 1) + atom(2, "UNK", 1))
        self.assertEqual(coordinate_file(path.parent, "d1", "AM", domain=True), path)
        with self.assertRaisesRegex(ValueError, "sequence mismatch"):
            coordinate_file(path.parent, "d1", "CM", domain=True)

    def test_chain_mask_must_include_all_aliases(self):
        root = self.args.data_dir
        self.args.queries = "chains"
        (root / "targets.fasta").write_text(">A\nAAA\n>B\nAAA\n>C\nCCC\n")
        (root / "chains.fasta").write_text(">A\nAAA\n")
        (root / "chains_excluded.tsv").write_text("query_id\ttarget_id\nA\tA\n")
        self.args.hits.write_text(self.header + "A\t1\tC\tx\n")
        self.args.tm_scores.write_text("query\ttarget\ttm_q\ttm_t\nA\tC\t0.6\t0.7\n")
        with self.assertRaisesRegex(ValueError, "Chain exclusions"):
            evaluate(self.args)
        (root / "chains_excluded.tsv").write_text("query_id\ttarget_id\nA\tA\nA\tB\n")
        self.assertEqual(evaluate(self.args)["metrics"]["1"]["mean_tm"], 0.6)

    def test_tm_align_normalization_is_directed(self):
        target = "TM-score= 0.92101 (if normalized by length of Chain_2, i.e., LN=68, d0=2.53)\n"
        query = "TM-score= 0.10623 (if normalized by length of Chain_1, i.e., LN=671, d0=8.97)\n"
        self.assertEqual(parse_tmalign(target + query), 0.10623)
        with self.assertRaisesRegex(ValueError, "Chain_1"):
            parse_tmalign(target)
