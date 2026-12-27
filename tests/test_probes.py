from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from bifocal import BifocalIndex, sequence_to_aa_indices
from bifocal.probe_data import (
    BINARY, REGRESSION, contact_targets, eligible_domain, load_sites, strand_targets, training_mask,
)
from scripts.evaluate_probes import MODELS, fold_correlations, pooled_auc, predict
from scripts.prepare_probes import annotation_inputs, coordinates, read_predictions


class ProbeTargetsTest(unittest.TestCase):
    def test_single_contact_and_exact_boundaries(self):
        # Glycine at 1 uses CA. Missing non-Gly CB must never fall back to CA.
        sequence = "AG" + "A" * 23 + "G"
        ca = np.zeros((26, 3))
        cb = np.full_like(ca, np.nan)
        cb[[6, 7, 8]] = [[1, 0, 0], [7.999, 0, 0], [8, 0, 0]]
        ca[25, 0] = -7
        fraction, order = contact_targets(sequence, ca, cb)
        self.assertEqual(fraction[1], 0.5)
        self.assertAlmostEqual(order[1], 15 / 26)
        self.assertEqual(fraction[7], 0)
        self.assertEqual(fraction[25], 1)
        self.assertTrue(np.isnan(fraction[[2, 6, 8]]).all())

    def test_domain_screen_uses_other_ca_atoms_and_excludes_termini(self):
        ca = np.zeros((12, 3))
        cb = np.full_like(ca, np.nan)
        cb[0, :] = (1.5, 0, 0)
        self.assertFalse(eligible_domain("A" * 12, ca, cb))
        cb[1] = cb[0]
        self.assertTrue(eligible_domain("A" * 12, ca, cb))
        self.assertFalse(eligible_domain("AG" + "A" * 10, ca, cb))
        ca[11, 0] = 12.001
        self.assertFalse(eligible_domain("A" * 12, ca, cb))

    def test_pdb_ambiguity_and_break_before_contact_screen(self):
        xyz = np.zeros((5, 2, 3))
        xyz[4, 1] = np.nan
        _, pdb = annotation_inputs(["ALA", "GLY"], xyz)
        lines = pdb.splitlines()
        self.assertEqual(coordinates(lines, "AG"), "chain_break")
        self.assertEqual(coordinates([lines[0].replace("ALA", "MSE")], "M"), "nonstandard")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            coordinates(lines + [lines[-1]], "AG")
        with self.assertRaisesRegex(ValueError, "sequence differs"):
            coordinates(lines, "GA")

    def test_strands_pool_one_way_reports_and_omit_mixed_only_for_orientation(self):
        states = np.array(list("EEEEEEB"))
        sheet = np.array([1, 1, 1, 1, 1, 2, 1])
        strand = np.array([1, 1, 2, 3, 3, 4, 5])
        bridges = [(0, 2, 1), (1, 2, 1), (2, 3, 0), (3, 5, 1), (4, 6, 1), (0, 1, 0)]
        counts, orientation = strand_targets(states, sheet, strand, bridges)
        np.testing.assert_equal(counts, [0, 0, 1, 0, 0, np.nan, np.nan])
        np.testing.assert_equal(orientation, [1, 1, np.nan, 0, 0, np.nan, np.nan])


class ProbeEvaluationTest(unittest.TestCase):
    def test_reordered_index_checks_termini_and_expands_positions(self):
        folds = np.array(["b.1", "a.1", "b.1"])
        train = training_mask(folds)
        self.assertEqual(train[0], train[2])
        self.assertNotEqual(train[0], train[1])
        index = BifocalIndex(["b", "c", "a"], np.zeros((3, 1)), np.arange(10, dtype=np.uint8),
                             np.arange(10, 20, dtype=np.uint8), np.array([0, 3, 6, 10]),
                             sequence_to_aa_indices("GHIKLMACDE"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sites.npz"
            np.savez(path, ids=["a", "b", "c"], lengths=[4, 3, 3], folds=folds, train=train,
                     aa=sequence_to_aa_indices("ACDEGHIKLM"), native=np.arange(4), dssp=list("CCCC"),
                     **{name: np.full(4, np.nan) for name in REGRESSION + BINARY})
            cols, _, _, sites = load_sites(path, index)
            np.testing.assert_equal(cols["H1"], [7, 8, 1, 4])
            np.testing.assert_equal(cols["H2"], [17, 18, 11, 14])
            np.testing.assert_equal(cols["AA"], sequence_to_aa_indices("CDHL"))
            np.testing.assert_equal(cols["relative"], [6, 13, 10, 10])
            np.testing.assert_equal(sites, folds[[0, 0, 1, 2]])
            index.aa[6] = 17
            with self.assertRaisesRegex(ValueError, "Sequence mismatch for a"):
                load_sites(path, index)

    def test_predicted_reference_must_match_domain_axis(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predicted.fasta"
            path.write_text(">b\nDD\n>a\nVVV\n")
            with self.assertRaisesRegex(ValueError, "length or alphabet for b"):
                read_predictions(path, {"a": "GGM", "b": "ARV"})
            with self.assertRaisesRegex(ValueError, "Different predicted 3Di IDs"):
                read_predictions(path, {"a": "GGM", "c": "AR"})

    def test_half_tied_auroc_preserves_fold_multiplicity_on_both_axes(self):
        y = np.array([0, 1, 1, 0, 0])
        scores = np.array([1., 2., 1., 1., 3.])
        folds = np.array([0, 0, 1, 2, 2])
        weights = np.array([[1, 1, 1], [2, 1, 0], [0, 1, 2]])
        observed = pooled_auc(y, scores[:, None], folds, weights)
        for row, mass in zip(observed, weights):
            self.assertAlmostEqual(row[0], roc_auc_score(y, scores, sample_weight=mass[folds]))

    def test_constant_arm_omits_entire_fold_before_macro_average(self):
        y = np.array([1., 2., 3., 1., 2., 1., 2.])
        scores = np.array([[1., 3.], [2., 2.], [3., 1.], [1., 1.], [1., 2.], [2., 1.], [1., 2.]])
        r, folds = fold_correlations(y, scores, np.array([0, 0, 0, 1, 1, 2, 2]))
        np.testing.assert_equal(folds, [0, 2])
        np.testing.assert_allclose(r.mean(axis=0), [0., 0.], atol=1e-14)

    def test_centered_ridge_and_logistic_ignore_unseen_categories(self):
        train = np.array([True, True, True, False, False, False])
        y = np.array([0., 0., 1., 0., 0., 0.])
        cols = {name: np.array([0, 0, 1, 0, 1, 2]) for features in MODELS.values() for name in features}
        k = list(MODELS).index("H1")
        ridge = predict(cols, y, train, False)
        np.testing.assert_allclose(ridge[:, k], [1 / 9, 2 / 3, 1 / 3])
        logits = predict(cols, y, train, True)[:, k]
        self.assertLess(logits[0], logits[2])
        self.assertLess(logits[2], logits[1])
        self.assertAlmostEqual(logits[2], (logits[0] + logits[1]) / 2)
