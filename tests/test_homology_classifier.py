"""Tests for the label-transfer baseline the learned classifier is measured against.

The search itself is MMseqs2's business; what is tested here is everything
around it, because a silent error in the scoring would flatter or libel the
model it is compared with.
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domaino.train.homology_classifier import (  # noqa: E402
    LEVELS, bin_of, code_of, domain_sequence, score,
)


class Label:
    def __init__(self, c=None, a=None, t=None, h=None):
        self.c, self.a, self.t, self.h = c, a, t, h


class DomainSequenceTests(unittest.TestCase):
    SEQUENCE = "ABCDEFGHIJ"

    def test_a_continuous_domain_is_its_slice(self):
        self.assertEqual(domain_sequence(self.SEQUENCE, [(2, 5)]), "BCDE")

    def test_a_discontinuous_domain_is_its_pieces_joined(self):
        # CATH defines a domain's sequence this way, so the search sees the
        # domain as one thing rather than two fragments.
        self.assertEqual(domain_sequence(self.SEQUENCE, [(1, 3), (8, 10)]), "ABCHIJ")

    def test_segment_bounds_are_inclusive_and_one_based(self):
        self.assertEqual(domain_sequence(self.SEQUENCE, [(1, 1)]), "A")
        self.assertEqual(domain_sequence(self.SEQUENCE, [(10, 10)]), "J")


class CodeTests(unittest.TestCase):
    def test_a_full_code_becomes_four_strings(self):
        self.assertEqual(code_of(Label(1, 10, 490, 10)), ("1", "10", "490", "10"))

    def test_a_domain_without_a_superfamily_is_skipped(self):
        self.assertIsNone(code_of(Label(1, 10, 490, None)))
        self.assertIsNone(code_of(None))


class BinTests(unittest.TestCase):
    def test_the_bins_match_the_identity_strata_report(self):
        self.assertEqual(bin_of(95.0), ">=90%")
        self.assertEqual(bin_of(90.0), ">=90%")
        self.assertEqual(bin_of(89.9), "50-90%")
        self.assertEqual(bin_of(30.0), "30-50%")
        self.assertEqual(bin_of(29.9), "<30%")


class ScoringTests(unittest.TestCase):
    TRAIN = [
        ("t1", "AAAA", ("1", "10", "490", "10")),
        ("t2", "CCCC", ("2", "60", "40", "10")),
        ("t3", "GGGG", ("1", "10", "490", "20")),
    ]
    EVAL = [
        ("q1", "AAAA", ("1", "10", "490", "10")),   # exact code
        ("q2", "AAAC", ("1", "10", "490", "20")),   # right to T, wrong H
        ("q3", "TTTT", ("3", "30", "70", "10")),    # no hit
        ("q4", "CCCC", ("2", "60", "40", "10")),    # exact code
    ]

    def result(self):
        hits = {"q1": ("t1", 100.0), "q2": ("t1", 75.0), "q4": ("t2", 95.0)}
        return score(self.EVAL, self.TRAIN, hits)

    def test_coverage_counts_only_domains_with_a_hit(self):
        result = self.result()
        self.assertEqual(result["domains"], 4)
        self.assertEqual(result["with_hit"], 3)
        self.assertEqual(result["coverage"], 0.75)

    def test_a_domain_with_no_hit_counts_as_a_miss_not_as_absent(self):
        # The classifier's abstention is scored the same way, so the two
        # numbers mean the same thing.
        result = self.result()
        self.assertEqual(result["accuracy_all"]["H"], round(2 / 4, 4))
        self.assertEqual(result["accuracy_with_hit"]["H"], round(2 / 3, 4))

    def test_accuracy_is_cumulative_down_the_hierarchy(self):
        result = self.result()
        # q2 agrees to T but not H, so T has three of four and H two of four.
        self.assertEqual(result["accuracy_all"]["T"], round(3 / 4, 4))
        self.assertEqual(result["accuracy_all"]["C"], round(3 / 4, 4))
        for level in LEVELS:
            self.assertLessEqual(result["accuracy_all"]["H"], result["accuracy_all"][level])

    def test_hits_are_grouped_by_the_identity_of_the_hit(self):
        result = self.result()
        bins = result["by_identity"]
        self.assertEqual(bins[">=90%"]["domains"], 2)
        self.assertEqual(bins["50-90%"]["domains"], 1)
        self.assertEqual(bins["no hit"]["domains"], 1)
        self.assertEqual(bins["50-90%"]["H"], 0.0)

    def test_a_hit_on_a_target_without_a_label_is_not_counted_as_right(self):
        result = score(self.EVAL, self.TRAIN, {"q1": ("unknown-target", 99.0)})
        self.assertEqual(result["with_hit"], 0)
        self.assertEqual(result["accuracy_all"]["H"], 0.0)


if __name__ == "__main__":
    unittest.main()


class PathConversionTests(unittest.TestCase):
    """The two sides of the join spell a CATH code differently."""

    def test_components_become_cumulative_paths(self):
        from domaino.train.retrieval_classifier import as_paths

        self.assertEqual(
            as_paths(["1", "10", "1300", "10"]),
            ("1", "1.10", "1.10.1300", "1.10.1300.10"),
        )

    def test_a_short_code_keeps_its_depth(self):
        from domaino.train.retrieval_classifier import as_paths

        self.assertEqual(as_paths(["3", "40"]), ("3", "3.40"))

    def test_an_empty_code_is_empty(self):
        from domaino.train.retrieval_classifier import as_paths

        self.assertEqual(as_paths([]), ())
