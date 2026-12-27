"""Manual residue indexing, author mapping and paired PDB resampling."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bifocal.alignment_data import AnnotationSources, aligned_matches, read_pairs
from scripts.evaluate_alignment import Bootstrap, components, evaluate, read_predictions, trace_matches


def atom(name, chain, n, x, *, ins=" ", atom_name="CA", kind="ATOM"):
    return (f"{kind:<6}    1 {atom_name:^4} {name:>3} {chain}{n:4}{ins}   "
            f"{x:8.3f}{0.:8.3f}{0.:8.3f}  1.00 20.00          {atom_name[0]:>2}\n")


def feature(name, start, end):
    return {"type": name, "location": {"start": {"value": start, "modifier": "EXACT"},
                                       "end": {"value": end, "modifier": "EXACT"}}}


class AlignmentDataTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        fragment_dir = self.root / "malidup" / "d1guwa_"
        fragment_dir.mkdir(parents=True)
        (self.root / "pdblistdup.csv").write_text("dir,file1,file2\nd1guwa_,d1guwa_/1guw_A1.pdb,d1guwa_/1guw_A2.pdb\n")
        (fragment_dir / "1guw.manual.ali").write_text("aC-S\n-AtV\n")
        self.t = atom("ALA", "T", 1, 40) + atom("THR", "T", 2, 50) + atom("VAL", "T", 3, 60)
        self.q = atom("ALA", "Q", 9, 10) + atom("CYS", "Q", 3, 20) + atom("SER", "Q", 4, 30)
        (fragment_dir / "1guw_A1.pdb").write_text(self.t)
        (fragment_dir / "1guw_A2.pdb").write_text(self.q)

    def test_manual_uppercase_and_coordinate_order(self):
        pair, = read_pairs(self.root, "malidup", {"1guw"})
        self.assertEqual((pair["query"], pair["target"]), ("ACS", "ATV"))
        self.assertEqual(pair["manual"], [(1, 0), (2, 2)])
        self.assertTrue(pair["swapped"] and pair["seen_pdb"])
        self.assertEqual(aligned_matches("Ac-dE", "aCstE", manual=True), [(3, 4)])
        with self.assertRaisesRegex(ValueError, "Double gap"):
            aligned_matches("A-C", "A-C", manual=True)

    def test_modres_ligand_insertion_and_disulfide_endpoints(self):
        for folder in ("pdb", "res", "map", "uni"):
            (self.root / folder).mkdir()
        original = ("MODRES 1GUW CSS A   12B CYS\n" + atom("ALA", "A", 11, 10)
                    + atom("CSS", "A", 12, 20, ins="B", kind="HETATM") + atom("SER", "A", 13, 30)
                    + atom("ZN", "A", 80, 24.5, atom_name="ZN", kind="HETATM")
                    + atom("HOH", "A", 81, 10, atom_name="O", kind="HETATM") + self.t)
        (self.root / "pdb/1guw.pdb").write_text(original)
        catalytic = dict(pdb_id="1guw", auth_resid=13, chain_name="A", code="Ser", is_reference=True)
        (self.root / "mcsa.json").write_text(json.dumps([dict(mcsa_id=1, residue_chains=[catalytic])]))
        segment = dict(struct_asym_id="X", chain_id="A", unp_start=2, unp_end=4,
                       start=dict(residue_number=4), end=dict(residue_number=6))
        (self.root / "map/1guw.json").write_text(json.dumps({"1guw": {"UniProt": {"P12345": {"mappings": [segment]}}}}))
        uni = dict(primaryAccession="P12345", entryType="UniProtKB reviewed (Swiss-Prot)", sequence=dict(value="MACS"),
                   features=[feature("Disulfide bond", 2, 4), feature("Active site", 3, 3)])
        (self.root / "uni/P12345.json").write_text(json.dumps(uni))
        residues = [dict(author_residue_number=i + 11, author_insertion_code="B" if i == 1 else "",
                         residue_number=i + 4, residue_name=name, observed_ratio=1)
                    for i, name in enumerate(("ALA", "CSS", "SER"))]
        listing = dict(molecules=[dict(chains=[dict(struct_asym_id="X", residues=residues)])])
        (self.root / "res/1guw.json").write_text(json.dumps({"1guw": listing}))
        pair, = read_pairs(self.root, "malidup", set(), AnnotationSources(self.root))
        q, t = pair["sites"]
        self.assertEqual(q[0]["labels"], ["DISULFID:P12345:2"])
        self.assertEqual(q[1], {"author": "A:C12B", "labels": ["ACT_SITE:P12345:3", "CONTACT:ZN:A80:4.500"]})
        self.assertEqual(q[2]["labels"], ["DISULFID:P12345:4", "MCSA:1"])
        self.assertFalse(any(s["labels"] for s in t))
        (self.root / "pdb/1guw.pdb").write_text(original + atom("SER", "B", 3, 30))
        with self.assertRaisesRegex(ValueError, "no unique"):
            read_pairs(self.root, "malidup", set(), AnnotationSources(self.root))

    def test_external_offsets_and_missing_pairs(self):
        pairs = read_pairs(self.root, "malidup")
        path = self.root / "hits.tsv"
        path.write_text("Q0\tT0\t2\t3\t3\t1\t3\t3\tC-S\tATV\n")
        self.assertEqual(read_predictions(path, pairs), [{(1, 0), (2, 2)}])
        path.write_text("Q0\tT0\t2\t3\t3\t1\t3\t3\tA-S\tATV\n")
        with self.assertRaisesRegex(ValueError, "disagree"):
            read_predictions(path, pairs)
        path.write_text("")
        with self.assertRaisesRegex(ValueError, "missing pairs"):
            read_predictions(path, pairs)


class AlignmentMetricsTest(unittest.TestCase):
    def test_traceback_consumes_gaps_and_restores_offsets(self):
        self.assertEqual(trace_matches("1:2::", 2, 1, 6, 5), {(3, 1), (4, 3), (5, 4)})
        self.assertEqual(trace_matches("", 0, 0, 0, 0), set())
        with self.assertRaisesRegex(ValueError, "ends"):
            trace_matches(":1:", 2, 1, 5, 4)

    def test_connected_components_and_pair_weighting(self):
        groups = components([dict(pdb=edge) for edge in ("ab", "cd", "bc", "ef")])
        self.assertEqual(len(set(groups)), 2)
        boot = Bootstrap(groups, 80, 53)
        mass = boot.totals(np.array([[1, 1], [0, 1], [0, 1], [1, 1]]))
        self.assertEqual(set(mass[:, 0] / mass[:, 1]), {1 / 3, 1 / 2, 1})

    def test_unseen_pooled_site_f1_counts_false_positives_without_reference_sites(self):
        blank = {"labels": []}
        seen = {"labels": ["CONTACT:NI:B10:3.100"]}
        bio = {"labels": ["BINDING:P12345:2"]}
        pairs = [dict(pair=str(i), pdb=[p, p], seen_pdb=i == 2, query="ACS", target="ATV",
                      manual=[[0, 0], [1, 1], [2, 2]] if i == 0 else [[0, 0]],
                      sites=[[seen if i == 0 else blank, bio, blank], [blank] * 3])
                 for i, p in enumerate(("1xyz", "2xyz", "3xyz"))]
        pred = [{(0, 0), (1, 2)}, {(1, 1)}, {(0, 0)}]
        empty = [set(), set(), set()]
        scores = evaluate(pairs, {"a": [pred], "b": [empty]}, 20, 53)["unseen"]
        self.assertEqual(scores["components"], 2)
        self.assertAlmostEqual(scores["pair_f1"]["a"]["value"], 0.2)
        either = scores["sites"]["either"]
        self.assertEqual(either["pairs"], 1)
        self.assertEqual(either["predicted"]["a"], 3)
        self.assertEqual(either["recall"]["a"]["value"], 0.5)
        self.assertEqual(either["f1"]["b"]["delta"]["value"], 0.4)
        self.assertEqual(either["shift12"]["a"]["value"], 0.5)
        self.assertEqual(either["shift12"]["b"]["value"], 0.0)
        self.assertEqual(scores["sites"]["biochemical"]["reference"], 1)


if __name__ == "__main__":
    unittest.main()
