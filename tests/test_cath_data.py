"""Small, CPU-only checks for the CATH projection and retrieval contract."""
from __future__ import annotations

import csv
import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bifocal.cath_data import (
    Chain,
    Domain,
    candidates,
    constituents,
    mapped_intervals,
    read_clusters,
    read_sifts,
    write_annotations,
    write_open_set,
)
from bifocal.io_utils import read_fasta


class CathDataTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def file(self, name, text):
        path = self.root / name
        if path.suffix == '.gz':
            with gzip.open(path, 'wt') as out:
                out.write(text)
        else:
            path.write_text(text)
        return path

    def test_projection_threshold_and_ambiguity(self):
        aa = 'ACDEFGHIKLMNPQRSTVWY'
        self.assertEqual(mapped_intervals(aa, 'P' + aa + aa), ((2, 21),))
        # A missing CATH residue counts against 95%, but does not split adjacent SEQRES spans.
        self.assertEqual(mapped_intervals(aa, aa[:10] + aa[11:]), ((1, 19),))
        self.assertEqual(mapped_intervals(aa, aa[:10] + aa[12:]), ())

    def test_candidates_and_projected_constituents(self):
        records = [
            ('1aaaA00', 'ACDE', 1, 2.0), ('1aabA00', 'ACDF', 1, 1.5), ('1aacA00', 'ACDG', 1, 1.5),
            ('1aadA00', 'ACDH', 1, 1.0), ('1aaeA00', 'ACDI', 2, 1.0), ('1aafA00', 'ACDK', 3, 1.0),
            ('2aaaB02', 'GG', 1, 2.0), ('2aaaB01', 'ACKL', 1, 2.0),
            ('2aabB01', 'AC', 1, 2.0), ('2aabB02', 'FG', 1, 2.0),
            ('2aacB01', 'AC', 1, 2.0), ('2aacB02', 'GT', 1, 2.0),
        ]
        domain_list = self.file('domains', '# CLF\n' + ''.join(
            f'{did} 1 10 8 {h} 5 1 1 1 1 {len(seq)} {res}\n' for did, seq, h, res in records))
        fasta = self.file('domains.fa', ''.join(
            f'>cath|4_3_0|{did}/-5-100\n{seq}\n' for did, seq, _, _ in records))
        domall = self.file('domall', ''.join(
            f'{did[:5]} D01 F00 1 A 1 - A 4 -\n' for did, *_ in records[:5]) + '1aafA D01 F01\n')
        excluded = self.file('unclassified', '1aadA01 6 1 1\n2aacB03 6 1 1\n')
        seqres = self.file('seqres.gz', ''.join(
            f'>{did[:4]}_A mol:protein\nW{seq}W\n' for did, seq, *_ in records[:6]) +
            '>2aaa_B mol:protein length:15\nUUUACGGKL\nTTTTTT\n>2aab_B mol:protein\nACTT\n'
            '>2aac_B mol:protein\nACGT\n')
        queries, targets = candidates(domain_list, domall, excluded, fasta, seqres)
        self.assertEqual(list(queries), ['1aabA00', '1aaeA00'])
        self.assertEqual(queries['1aabA00'].sequence, 'ACDF')
        self.assertEqual(list(targets), ['2aaaB'])
        self.assertEqual(targets['2aaaB'].sequence, 'XXXACGGKLTTTTTT')
        self.assertEqual(targets['2aaaB'].domains[0].intervals, ((4, 5), (8, 9)))
        self.assertEqual(list(constituents(targets)), [('2aaaB01', 'ACKL'), ('2aaaB02', 'GG')])
        with fasta.open('a') as out:
            out.write('>cath|4_3_0|1aabA00/1-4\nACDF\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate CATH sequence'):
            candidates(domain_list, domall, excluded, fasta, seqres)

    def test_all_copies_but_one_positive_and_annotated_sequence_masks(self):
        h = '1.10.8.10'
        other = '2.10.8.10'
        queries = {
            '1aaaA00': Domain('1aaaA00', h, 'ACDE', ((1, 4),)),
            '1bbbA00': Domain('1bbbA00', other, 'TT', ((1, 2),)),
        }
        targets = {
            '2aaaB': Chain('ACGGKL', (Domain('2aaaB01', h, 'ACKL', ((1, 2), (5, 6))),
                                     Domain('2aaaB02', h, 'GG', ((3, 4),)))),
            '2bbbB': Chain('MNPQ', (Domain('2bbbB01', h, 'MNPQ', ((1, 4),)),)),
            '2cccB': Chain('ACDTT', (Domain('2cccB01', h, 'ACDE', ((1, 3),)),
                                    Domain('2cccB02', other, 'TT', ((4, 5),)))),
            '2dddB': Chain('RST', (Domain('2dddB01', '3.10.8.10', 'RST', ((1, 3),)),)),
        }
        reps = {'2aaaB': '2aaaB', '2bbbB': '2aaaB', '2cccB': '2cccB', '2dddB': '2dddB'}
        sifts = self.file('sifts.gz', '# release\nPDB\tCHAIN\tSP_PRIMARY\tRES_BEG\n'
                         '1AAA\tA\tQ1\t1\n1aaa\tA\tQ2\t2\n2bbb\tB\tQ2\t1\n2aaa\tb\tQ1\t1\n')
        acc = read_sifts(sifts, set(targets) | {'1aaaA'})
        write_annotations(self.root, queries, targets, acc, reps)
        with np.load(self.root / 'labels.npz') as labels:
            self.assertEqual(labels['query'].tolist(), ['1aaaA00'])
            self.assertEqual(labels['query_group'].tolist(), [h])
            self.assertEqual(labels['target'].tolist(), list(targets))
            self.assertEqual(labels['target_group'].tolist(), list(reps.values()))
            self.assertEqual(labels['positive'].tolist(), [[0b10000000]])
            self.assertEqual(labels['excluded'].tolist(), [[0b01100000]])
            self.assertEqual(labels['reverse_index'].tolist(), [0])
        self.assertEqual(read_fasta(self.root / 'queries.fasta')[1], {'1aaaA00': 'ACDE'})
        with gzip.open(self.root / 'domains.tsv.gz', 'rt') as stream:
            rows = {r['domain_id']: r for r in csv.DictReader(stream, delimiter='\t')}
        self.assertEqual(json.loads(rows['2aaaB01']['intervals']), [[1, 2], [5, 6]])
        self.assertEqual(rows['2aaaB02']['cath_h'], h)
        self.assertEqual(rows['2cccB01']['sequence'], 'ACDE')
        self.assertEqual(dict(constituents(targets))['2cccB01'], 'ACD')

    def test_cluster_partition_and_transitive_exact_merge(self):
        targets = {k: Chain(seq, ()) for k, seq in zip('abcdefg', ['AAA', 'AAA', 'GGG', 'GGG', 'TTT', 'CCC', 'PPP'])}
        valid = 'a\ta\nb\tb\nb\tc\nd\td\ne\te\nf\tf\ng\tg\n'
        with self.assertRaisesRegex(ValueError, 'NR95 representative'):
            read_clusters(self.file('missing', valid[:-4]), targets)
        with self.assertRaisesRegex(ValueError, 'NR95 membership'):
            read_clusters(self.file('duplicate', valid + 'a\tg\n'), targets)
        reps = read_clusters(self.file('clusters', valid), targets)
        path = self.root / 'open_set.tsv'
        write_open_set(path, targets, reps)
        with path.open() as stream:
            rows = {r['target_id']: r for r in csv.DictReader(stream, delimiter='\t')}
        self.assertEqual([rows[k]['group'] for k in 'abcd'], ['a'] * 4)
        self.assertEqual(len({rows[k]['split'] for k in 'abcd'}), 1)
        self.assertEqual(sum(rows[k]['split'] == 'calibration' for k in 'aefg'), 2)
        self.assertEqual(sum(rows[k]['split'] == 'test' for k in 'aefg'), 2)
