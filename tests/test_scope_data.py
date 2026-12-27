from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bifocal.data import AnchorStore, random_pair_is_dev, read_domain_ids, scan_correspondence_records
from bifocal.io_utils import read_fasta
from bifocal.scope_data import (
    _project_3di, dev_ordinals, gtalign_pairs, prepare_gtalign, prepare_split, read_test_labels,
    save_correspondences, structure_map, teacher_groups,
)


class ScopeSplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "data"
        self.train = self.root / "train" / "scope40_train"
        self.test = self.root / "scope_test"
        self.lookup = self.train / "reference_similarity" / "scop_lookup.tsv"
        self.lookup.parent.mkdir(parents=True)
        self.test.mkdir()
        (self.train / "protein.fasta").write_text(">f\nFG\n>b\nCC\n>a\nAA\n>e\nEE\n>c\nDD\n>d\nGG\n")
        (self.test / "protein.fasta").write_text(">z\nPQ\n>y\nVV\n")
        self.held_out = "y b.2.5.9\nz b.2.5.3\n"
        (self.test / "scop_lookup.tsv").write_text(self.held_out)
        self.lookup.write_text(self.held_out + "a a.1.1.1\nb a.2.1.1\nc a.3.1.1\nd a.4.1.1\ne a.5.1.1\nf a.5.2.2\n")
        self.tm = np.full((6, 6), 0.4)
        np.fill_diagonal(self.tm, 1)
        self.tm[0, 4] = self.tm[4, 0] = 0.600000001
        np.save(self.train / "ss_mat.npy", self.tm)

    def test_fasta_order_not_union_lookup_order_and_whole_folds(self):
        prepare_split(self.root, self.out, published=False)
        ids, _ = read_fasta(self.out / "scope_train.fasta")
        self.assertEqual(ids, list("fbaecd"))
        self.assertEqual(read_domain_ids(self.out / "dev_domains.tsv"), ["f", "e"])
        self.assertEqual(read_domain_ids(self.out / "train_domains.tsv"), list("bacd"))
        self.assertEqual(teacher_groups(ids, np.load(self.out / "scope_train_tm.npy")), {"f": ["c"]})
        test_ids, _ = read_fasta(self.out / "test.fasta")
        labels = read_test_labels(self.out / "test.tsv")
        self.assertEqual(test_ids, ["z", "y"])
        self.assertEqual(list(labels), test_ids)
        self.assertEqual(labels["z"], {"id": "z", "family": "b.2.5.3", "superfamily": "b.2.5", "fold": "b.2"})

    def test_swapped_training_order_blocks_teacher_pair_generation(self):
        prepare_split(self.root, self.out, published=False)
        path = self.out / "scope_train.fasta"
        path.write_text(path.read_text().replace(">f\nFG\n>b\nCC", ">b\nCC\n>f\nFG"))
        with self.assertRaisesRegex(ValueError, "training FASTA axis"):
            prepare_gtalign(self.out, self.root, "gtalign")

    def test_leakage_and_unordered_axis_guards(self):
        with self.assertRaisesRegex(ValueError, "FASTA"):
            prepare_split(self.root, self.out)
        (self.test / "protein.fasta").write_text(">z\nAA\n>y\nVV\n")
        with self.assertRaisesRegex(ValueError, "identical sequence"):
            prepare_split(self.root, self.out, published=False)
        (self.test / "protein.fasta").write_text(">z\nPQ\n>y\nVV\n")
        self.lookup.write_text(self.lookup.read_text().replace("a.1.1.1", "b.2.3.4"))
        with self.assertRaisesRegex(ValueError, "share a fold"):
            prepare_split(self.root, self.out, published=False)

    def test_missing_and_conflicting_labels(self):
        (self.test / "scop_lookup.tsv").write_text("z b.2.5.3\n")
        with self.assertRaisesRegex(ValueError, "missing.*y"):
            prepare_split(self.root, self.out, published=False)
        (self.test / "scop_lookup.tsv").write_text(self.held_out.replace("5.9", "5.8"))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            prepare_split(self.root, self.out, published=False)

    def test_missing_scores_asymmetry_and_strict_bounds(self):
        matrix = np.array([[1, 0.6, 0.8], [0.6, 1, 0.7], [0.8, 0.7, 1]])
        self.assertEqual(teacher_groups(list("abc"), matrix), {"b": ["c"]})
        for invalid in [0, np.nan, 1.1, 0.65]:
            matrix[0, 1] = invalid
            with self.assertRaises(ValueError):
                teacher_groups(list("abc"), matrix)

    def test_global_pair_split_matches_inclusive_loader(self):
        n = 37
        expected = [i for i in range(n * (n + 1) // 2) if random_pair_is_dev(i, 42)]
        np.testing.assert_array_equal(dev_ordinals(n), expected)


class StructureTests(unittest.TestCase):
    def test_nmr_tie_break_projection_and_strict_probe_axis(self):
        from Bio.Align import PairwiseAligner

        aligner = PairwiseAligner(mode="global", match_score=2, mismatch_score=-1, open_gap_score=-4, extend_gap_score=-0.5)
        models = [("x.pdb_MODEL_10_A", "ACDE", "THRY"), ("x.pdb_MODEL_1_A", "ACDE", "KLMN")]
        self.assertEqual(_project_3di("x", "ACGDE", models, aligner, False), "KLXMN")
        with self.assertRaisesRegex(ValueError, "residue axis"):
            _project_3di("x", "ACGDE", models, aligner, True)
        models.append(("x.pdb_MODEL_2_A", "ACGDE", "WYVTC"))
        self.assertEqual(_project_3di("x", "ACGDE", models, aligner, False), "WYVTC")

    def test_first_model_missing_coordinates_and_insertion_codes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "x.ent"
            path.write_text("ATOM      1  CA  ALA A   1 \nATOM      2  CA  MET A   1A\n"
                            "ATOM      3  CA BMET A   1A\nATOM      4  CA BASP A   2 \nHETATM    4  CA  ASP A   2 \n"
                            "ATOM      5  CA  GLY A   3 \nENDMDL\nATOM      6  CA  TYR A   1 \n")
            np.testing.assert_array_equal(structure_map(path, "AMDG"), [0, 1, 3])
            with self.assertRaisesRegex(ValueError, "subsequence"):
                structure_map(path, "AMDT")

    def test_gtalign_offsets_and_markers_reach_loader_in_requested_order(self):
        maps = {"q": np.array([0, 1, 2, 4, 7, 8]), "a": np.arange(5), "b": np.arange(5) + 5}
        alignment = {"query_from": 2, "query_to": 6, "refn_from": 1, "refn_to": 5,
                     "query_aln": "AC-DEG", "refrn_aln": "AKT-ES", "middle": "A+  e ", "n_matched": 2}
        result = {"gtalign_search": {"query": {"description": "q.ent Chn:A"}, "search_results": [
            {"hit_record": {"reference_description": f"{did}.ent Chn:A", "query_length": 6,
                            "reference_length": 5, "alignment": alignment}} for did in ["b", "a"]]}}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "q.npz"
            save_correspondences(path, result, "q", ["a", "b"], maps)
            records = scan_correspondence_records(root, min_anchors=2)
            self.assertEqual([r.reference_id for r in records], ["a", "b"])
            left, right = AnchorStore().get_within_5a(records[1])
            np.testing.assert_array_equal(left, [1, 2])
            np.testing.assert_array_equal(right, [5, 6])
            with self.assertRaisesRegex(ValueError, "missing"):
                save_correspondences(path, result, "q", ["a", "b", "c"], maps)
        for field, invalid in [("n_matched", 4), ("query_from", 0), ("refn_to", 4)]:
            with self.assertRaises(ValueError):
                gtalign_pairs({**alignment, field: invalid}, maps["q"], maps["a"])


if __name__ == "__main__":
    unittest.main()
