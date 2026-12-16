"""Tests for the published methods' metrics, checked against CHAINSAW's own scores."""

import csv
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domaino import paper_metrics as pm  # noqa: E402
from domaino.train import benchmark as bench  # noqa: E402

CSV = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "benchmarks", "chainsaw",
                   "chainsaw_model_v3_on_cath1363_test.csv")


class HandCheckedTests(unittest.TestCase):
    TRUTH = [[(1, 100)], [(101, 200)]]

    def test_a_perfect_prediction_scores_one_everywhere(self):
        self.assertEqual(pm.length_weighted_iou(self.TRUTH, self.TRUTH), 1.0)
        self.assertEqual(pm.ndo(self.TRUTH, self.TRUTH), 1.0)
        self.assertEqual(pm.boundary_distance(self.TRUTH, self.TRUTH, 200), 1.0)
        self.assertEqual(pm.proportion_correct(self.TRUTH, self.TRUTH), 1.0)

    def test_iou_is_weighted_by_domain_length(self):
        truth = [[(1, 300)], [(301, 400)]]
        # Only the 100-residue domain is found: 100 of 400 residues, not half.
        self.assertAlmostEqual(pm.length_weighted_iou([[(301, 400)]], truth), 0.25)

    def test_an_extra_domain_costs_ndo_and_boundary_distance(self):
        split = [[(1, 100)], [(101, 150)], [(151, 200)]]
        self.assertLess(pm.ndo(split, self.TRUTH), 1.0)
        self.assertLess(pm.boundary_distance(split, self.TRUTH, 200), 1.0)

    def test_merging_two_domains_costs_ndo(self):
        self.assertLess(pm.ndo([[(1, 200)]], self.TRUTH), 0.6)

    def test_boundary_counts_use_a_20_residue_window(self):
        counts = pm.boundary_region_counts([[(1, 110)], [(111, 200)]], self.TRUTH, 200)
        scores = pm.boundary_scores([counts])
        # Boundaries at 100.5 and 110.5: each marks 40 residues (81-120, 91-130),
        # 30 of them shared.
        self.assertEqual(counts, {"tp": 30, "fp": 10, "fn": 10, "tn": 150})
        self.assertAlmostEqual(scores["boundary_precision_20"], 0.75)
        self.assertAlmostEqual(scores["boundary_mcc_20"], 0.6875)

    def test_single_domain_chains_have_no_inter_domain_boundary(self):
        self.assertEqual(pm.inter_domain_boundaries([[(1, 100)]]), [])
        self.assertIsNone(pm.boundary_scores([pm.boundary_region_counts([[(1, 100)]], [[(1, 100)]], 100)])["boundary_mcc_20"])

    def test_a_discontinuous_domain_has_a_boundary_on_both_sides_of_the_insert(self):
        self.assertEqual(len(pm.inter_domain_boundaries([[(1, 50), (101, 150)], [(51, 100)]])), 2)


class NamedColumnTests(unittest.TestCase):
    ROW = {"true_dbounds": "0-76|185-227|238-244|77-184|228-237",
           "true_dnames": "d1|d1|d1|d2|d2", "true_chopping": "0-76_185-227|238-244"}

    def test_names_group_segments_into_domains(self):
        self.assertEqual(bench.chainsaw_domains(self.ROW, "true"),
                         [[(1, 77), (186, 228), (239, 245)], [(78, 185), (229, 238)]])

    def test_the_chopping_is_only_a_fallback(self):
        row = {"true_chopping": "0-9|10-19", "true_dbounds": "", "true_dnames": ""}
        self.assertEqual(bench.chainsaw_domains(row, "true"), [[(1, 10)], [(11, 20)]])


@unittest.skipUnless(os.path.exists(CSV), "Chainsaw's released file is not downloaded")
class PublishedScoreTests(unittest.TestCase):
    def test_the_released_scores_are_reproduced(self):
        def number(text):
            try:
                value = float(text)
            except ValueError:
                return None
            return None if math.isnan(value) else value

        exact = {"iou": 0, "proportion_correct_domains": 0, "ndo": 0, "boundary_dist_score": 0}
        total = 0
        with open(CSV, newline="") as handle:
            for row in csv.DictReader(handle):
                if number(row["iou"]) is None:
                    continue
                total += 1
                truth, pred = bench.chainsaw_domains(row, "true"), bench.chainsaw_domains(row, "pred")
                length = max(end for d in truth + pred for _, end in d)
                mine = {"iou": pm.length_weighted_iou(pred, truth),
                        "proportion_correct_domains": pm.proportion_correct(pred, truth),
                        "ndo": pm.ndo(pred, truth),
                        "boundary_dist_score": pm.boundary_distance(pred, truth, length)}
                for column, value in mine.items():
                    exact[column] += abs(value - number(row[column])) < 1e-6
        self.assertEqual(total, 1357)
        self.assertGreaterEqual(exact["iou"], 1355)
        self.assertGreaterEqual(exact["proportion_correct_domains"], 1355)
        self.assertEqual(exact["ndo"], 1357)
        self.assertGreaterEqual(exact["boundary_dist_score"], 1345)


if __name__ == "__main__":
    unittest.main()
