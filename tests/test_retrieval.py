from __future__ import annotations

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bifocal import (BifocalIndex, BifocalSearchEngine, checkpoint_fingerprint, fasta_fingerprint,
                     fuse_laf, pack_10bit_tokens, read_fasta, sequence_to_aa_indices)
from bifocal.open_set import evaluate_open_set, operating_points
from bifocal.retrieval import Panel, clan_candidates, rank_row
from bifocal.retrieval_metrics import (Ranking, cath_metrics, chain_mask, identity, paired_interval,
                                       region_f1, scope_metrics, weighted_aupr)
from scripts.compare_retrieval import compare
from scripts.evaluate_retrieval import main

CKPT = Path(__file__).resolve().parents[1] / "checkpoints/prostt5_s42"


class MetricsTests(unittest.TestCase):
    def test_scope_ties_closer_relatives_and_unreturned_positives(self):
        relation = np.array([0, 3, 2, 0, 1, 2, 2], np.uint8)
        ranking = Ranking(np.array([1, 2, 3]), np.array([2., 1., 1.]),
                          np.array([5, 4]), np.array([1., .5]))
        out = scope_metrics(relation, ranking)
        self.assertEqual(out['family_map'], 1.)
        self.assertAlmostEqual(out['sf_map'], (1 / 2 + 2 / 3) / 3)
        self.assertEqual(out['fold_map'], .5)
        self.assertEqual(out['sf_roc1'], 1 / 3)
        self.assertEqual(out['fold_roc1'], 0.)
        self.assertNotIn('sf_map', scope_metrics(relation * 0, ranking))

    def test_weighted_aupr_does_not_complete_missing_recall(self):
        rel = np.zeros((6, 6), np.uint8)
        rel[0] = [0, 3, 3, 2, 1, 0]
        scores = np.full(rel.shape, -np.inf)
        scores[0, [1, 5]] = [1., 0.]
        result = weighted_aupr(list('abcdef'), rel, scores)
        self.assertEqual(result['family_aupr'], .375)
        self.assertEqual(result['fold_aupr'], 0.)

    def test_mask_before_laf_then_tail_not_refill(self):
        dots = np.array([.7, .5, .4, .65, .65])
        lens = np.array([15, 25, 30, 5, 5])
        ranking = rank_row(np.array([2, 0, 1]), np.array([6., 500., 3.]), dots,
                           np.array([True, False, False, False, False]), 10, lens, 'laf', append_global=True)
        expected = fuse_laf(dots[1:3], np.array([3., 6.]), 10, lens[1:3])
        np.testing.assert_allclose(ranking.scores, expected[::-1])
        self.assertEqual(ranking.ids().tolist(), [2, 1, 3, 4])
        truth = np.array([False, True, False, True, False])
        self.assertAlmostEqual(cath_metrics(truth, ranking)['h_map'], (.5 + 2 / 3) / 2)
        self.assertEqual(cath_metrics(truth, ranking)['candidate_recall'], .5)
        self.assertEqual(cath_metrics(truth, Ranking(ranking.head, ranking.scores))['h_map'], .25)

    def test_localization_excludes_gaps_scores_copies_separately(self):
        mask = chain_mask(':12::', 2, False)
        self.assertEqual(mask, 0b110100)
        self.assertEqual(chain_mask(':11::', 1, True), 0b110010)
        self.assertEqual(region_f1(mask, [0b000100, 0b110000]), .8)
        self.assertEqual(region_f1(0, [0b001100]), 0.)
        self.assertEqual(identity('ACDEX', 'ACDEX'), 4 / 5)
        self.assertEqual(identity('ACDEFG', 'ACEFG'), 5 / 6)

    def test_strict_calibration_cutoff_and_tied_winners(self):
        scores = np.r_[np.full(100, 2.), 3., 2., 2., 1.]
        cal = np.arange(104) < 100
        positive = np.r_[np.zeros(100, bool), True, True, False, False]
        out = operating_points(scores, positive, positive, cal, np.ones(104, int))
        self.assertEqual(out['dir'], .5)
        self.assertEqual(out['far'], 0.)
        self.assertAlmostEqual(out['matched_010'], .51)
        self.assertEqual(out['auroc'], .875)
        self.assertAlmostEqual(out['ap'], (1 + 2 / 3) / 2)

    def test_open_set_refits_use_only_calibration_orphans(self):
        rows = []
        for i in range(40):
            rows.append(dict(split='calibration' if i < 20 else 'test', group=str(i), positives=i % 2,
                             correct=i % 4 == 1, score=i + .5, winner_local=2 * np.log((i + 2) * (i + 3)) + (i % 5),
                             winner_global=i * .01, query_length=i + 2, target_length=i + 3))
        before = evaluate_open_set(rows, draws=5)
        for row in rows[20:]:
            row['winner_local'] *= 2
        after = evaluate_open_set(rows)
        self.assertEqual(before['parameters'], after['parameters'])
        self.assertNotEqual(before['methods']['ka']['far'], after['methods']['ka']['far'])
        self.assertEqual(before['difference_from_raw_ci95']['raw']['ap'], [0., 0.])
        self.assertEqual(paired_interval(np.array([.5, .5, .5]), np.array(['a', 'a', 'b'])), [.5, .5])

    def test_indexed_refill_and_zero_budget_branch(self):
        vecs = np.eye(3, dtype=np.float32)
        z = np.tile(np.arange(12, dtype=np.uint8), 3)
        idx = BifocalIndex(list('abc'), vecs, z, z, np.arange(0, 37, 12), z)
        e = BifocalSearchEngine.from_checkpoint_dir(idx, CKPT, threads=1)
        self.addCleanup(e.close)
        args = (vecs[:1], z[:12], z[:12], np.array([0, 12]), z[:12])
        mask = np.array([[True, False, True]])
        for k_local, k_global in [(0, 1), (1, 1), (1, 0), (3, 3)]:
            got = e.score_candidates(*args, k_local=k_local, k_global=k_global, refill_mask=mask,
                                     local_only=k_global == 0)
            self.assertEqual(got.indices[0, :got.counts[0]].tolist(), [1])
            self.assertGreater(got.local[0, 0], 0)


def write_index(fasta, folder):
    ids, seqs = read_fasta(fasta)
    lens = [len(seqs[k]) for k in ids]
    prod = folder / 'bifocal_index_all'
    prod.mkdir(parents=True)
    (folder / 'shards').mkdir()
    n = len(ids)
    np.savez(folder / 'acc_manifest.npz', acc_ids=ids, acc_to_uniq=np.arange(n), uniq_lens=lens)
    np.savez(folder / 'shards/shard_0000.npz', lo=0, hi=n, pooled_f32=np.eye(n, 1024, dtype=np.float32))
    np.save(prod / 'offsets_u64.npy', np.r_[0, np.cumsum(lens)].astype(np.uint64))
    np.save(prod / 'global_fp16.npy', np.eye(n, 256, dtype=np.float16))
    tokens = sequence_to_aa_indices(''.join(seqs.values()))
    (prod / 'local_10bit.bin').write_bytes(pack_10bit_tokens(tokens, tokens))
    (prod / 'aa_u8.bin').write_bytes(tokens.tobytes())
    meta = dict(ckpt_fingerprint=checkpoint_fingerprint(CKPT), backbone='prostt5',
                fasta_sha256=fasta_fingerprint(ids, list(seqs.values())))
    (folder / 'index_meta.json').write_text(json.dumps(meta))


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        (root / 'queries.fasta').write_text('>A\nACDEF\n>B\nLLLLL\n')
        (root / 'targets.fasta').write_text('>X\nACDEFL\n>Y\nLLLLLA\n>Z\nPPPPPP\n')
        np.savez(root / 'labels.npz', query=['A', 'B'], target=list('XYZ'), query_group=['a', 'b'],
                 target_group=['x', 'y', 'z'], reverse_index=[0, 1],
                 positive=np.packbits([[1, 0, 0], [0, 1, 0]], axis=1),
                 excluded=np.packbits([[0, 1, 0], [1, 0, 0]], axis=1))
        with gzip.open(root / 'domains.tsv.gz', 'wt') as out:
            out.write('target_id\tdomain_id\tcath_h\tintervals\tsequence\n')
            out.write('X\tX1\ta\t[[1,5]]\tACDEF\nY\tY1\tb\t[[1,5]]\tLLLLL\n')

    def run_cath(self, name, *more):
        out = self.root / name
        main(['--benchmark', 'cath', '--data-dir', str(self.root), '--out-dir', str(out), '--threads', '1', *map(str, more)])
        return json.loads((out / 'summary.json').read_text())

    def test_native_duplicate_negative_hits_and_cluster_pairing(self):
        scores = self.root / 'scores.tsv'
        scores.write_text('A X -7\nA Y 100\nA X -2\nA Z -3\nB X 5\n')
        a = self.run_cath('native', '--scores', scores, '--method', 'local')
        self.assertEqual(a['metrics']['h_map'], .5)
        scores.write_text('A X -2\nB Y -6\n')
        self.run_cath('ref', '--scores', scores, '--method', 'local')
        _, diff = compare([self.root / 'native'], [self.root / 'ref'], 'h_map', 100, 1)
        self.assertEqual(diff['difference'], -.5)
        self.assertEqual(diff['ci95'], [-1., 0.])

    def test_clan_sole_match_threshold_precedes_exclusions(self):
        clans, ss = self.root / 'clans', self.root / 'ss'
        clans.write_text('A c\nB d\nY c\nX d\n')
        ss.write_text('A Y .998\nB X .999\n')
        gate = clan_candidates(clans, ss, Panel(self.root, 'cath'))
        self.assertEqual(gate[0].tolist(), [1])
        self.assertNotIn(1, gate)

    def test_forward_region_reverse_support_and_index_integrity(self):
        q, t = self.root / 'q', self.root / 't'
        write_index(self.root / 'queries.fasta', q)
        write_index(self.root / 'targets.fasta', t)
        a = self.run_cath('all', '--query-index', q, '--db-index', t, '--ckpt-dir', CKPT,
                          '--regions', '--strata', '--batch-size', 1)
        self.assertEqual(a['metrics']['region_f1'], 1.)
        self.assertEqual(a['metrics']['share_ge60_precision'], 1.)
        b = self.run_cath('reverse', '--direction', 'reverse', '--mode', 'indexed', '--query-index', t,
                          '--db-index', q, '--ckpt-dir', CKPT, '--k-local', 0, '--k-global', 1)
        self.assertEqual(b['queries'], 2)
        self.assertEqual(b['metrics']['h_map'], 1.)
        with (self.root / 'reverse/hits.tsv').open() as f:
            self.assertEqual([r['query_id'] for r in csv.DictReader(f, delimiter='\t')], ['X', 'Y'])
        (self.root / 'queries.fasta').write_text('>A\nACDEL\n>B\nLLLLL\n')
        with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
            self.run_cath('wrong', '--query-index', q, '--db-index', t, '--ckpt-dir', CKPT)

    def test_timing_uses_one_fixed_batch_without_averaging_metrics(self):
        q, t = self.root / 'q', self.root / 't'
        write_index(self.root / 'queries.fasta', q)
        write_index(self.root / 'targets.fasta', t)
        times = self.run_cath('timing', '--query-index', q, '--db-index', t, '--ckpt-dir', CKPT,
                              '--mode', 'indexed', '--timing', 'search')
        self.assertEqual(set(times['timed_queries']), {'A', 'B'})
        self.assertEqual(len(times['batch_seconds']), 3)
        self.assertAlmostEqual(times['queries_per_second'], 2 / np.median(times['batch_seconds']))
        self.assertNotIn('metrics', times)

    def test_swiss_exclusions_are_applied_before_global_quota(self):
        root = self.root
        (root / 'domains.fasta').write_text('>Q\nACDEF\n')
        (root / 'domains_excluded.tsv').write_text('query_id\ttarget_id\nQ\tX\nQ\tZ\n')
        for name in ('domains', 'targets'):
            write_index(root / (name + '.fasta'), root / name)
        main(['--benchmark', 'swiss', '--data-dir', str(root), '--out-dir', str(root / 'rank'),
              '--query-index', str(root / 'domains'), '--db-index', str(root / 'targets'),
              '--mode', 'indexed', '--k-local', '0', '--k-global', '1', '--ckpt-dir', str(CKPT)])
        self.assertEqual((root / 'rank/hits.tsv').read_text(), 'query_id\trank\ttarget_id\nQ\t1\tY\n')


if __name__ == '__main__':
    unittest.main()
