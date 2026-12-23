"""Tests for the competitor comparison and its numbering conversions.

Every method in the table answers in its own convention, and a conversion that
is wrong by a constant does not crash: it quietly reports a competitor as worse
than it is. That happened once already with Chainsaw, so the conversions are
pinned here.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domaino.train.compare_methods import (  # noqa: E402
    parse_chopping, to_sequence_numbers, write_markdown,
)
from domaino.train.run_afragmenter import (  # noqa: E402
    MIN_DOMAIN, chopping, chosen_accession, position_map, runs,
)


class ChoppingTests(unittest.TestCase):
    def test_a_discontinuous_domain_keeps_both_segments(self):
        self.assertEqual(
            parse_chopping("12-80_120-140,150-200"),
            [[(12, 80), (120, 140)], [(150, 200)]],
        )

    def test_an_empty_or_null_chopping_is_no_domains(self):
        self.assertEqual(parse_chopping(""), [])
        self.assertEqual(parse_chopping("NULL"), [])


class ConsecutiveNumberingTests(unittest.TestCase):
    """`+consecutive`, for a tool that renumbers the residues it was given."""

    # Residues 10..14 and 20..22 were resolved: eight residues, numbered 1..8
    # by a tool that counts what it reads.
    INDEX = {"1abcA": [10, 11, 12, 13, 14, 20, 21, 22]}

    def test_endpoints_are_mapped_through_the_order_written(self):
        out = to_sequence_numbers({"1abcA": [[(1, 5)], [(6, 8)]]}, self.INDEX)
        self.assertEqual(out["1abcA"], [[(10, 14)], [(20, 22)]])

    def test_a_domain_spanning_a_gap_stays_one_segment(self):
        # Residues 15..19 are unresolved; ECOD's ranges span them too, so the
        # domain must not be split into two.
        out = to_sequence_numbers({"1abcA": [[(3, 7)]]}, self.INDEX)
        self.assertEqual(out["1abcA"], [[(12, 21)]])

    def test_a_chain_with_no_index_is_dropped_rather_than_guessed(self):
        self.assertEqual(to_sequence_numbers({"9xyzB": [[(1, 3)]]}, self.INDEX), {})


class AFragmenterMappingTests(unittest.TestCase):
    """UniProt-numbered clusters -> the benchmark chain's own numbering."""

    # The chain's residues 5..104 are UniProt 21..120: an offset of -16.
    SEGMENTS = [["P00001", 5, 104, 21, 120]]

    def test_the_accession_covering_most_of_the_chain_wins(self):
        self.assertEqual(
            chosen_accession([["P00001", 1, 10, 1, 10], ["Q00002", 11, 200, 1, 190]]),
            "Q00002",
        )
        self.assertIsNone(chosen_accession([]))

    def test_positions_are_offset_by_the_sifts_segment(self):
        mapping = position_map(self.SEGMENTS, "P00001")
        self.assertEqual(mapping[21], 5)
        self.assertEqual(mapping[120], 104)
        self.assertNotIn(121, mapping)

    def test_another_accessions_segments_are_not_mixed_in(self):
        segments = self.SEGMENTS + [["Q00002", 200, 210, 1, 11]]
        self.assertEqual(max(position_map(segments, "P00001").values()), 104)

    def test_runs_compress_consecutive_positions(self):
        self.assertEqual(runs([3, 1, 2, 7, 8]), [(1, 3), (7, 8)])

    def test_clusters_become_a_chopping_in_chain_numbering(self):
        mapping = position_map(self.SEGMENTS, "P00001")
        # AFragmenter's intervals are 0-based and inclusive, so (20, 69) is
        # UniProt 21..70, which is the chain's 5..54.
        text = chopping({0: [(20, 69)], 1: [(70, 119)]}, mapping)
        self.assertEqual(text, "5-54,55-104")

    def test_a_discontinuous_cluster_keeps_its_pieces(self):
        mapping = position_map(self.SEGMENTS, "P00001")
        text = chopping({0: [(20, 39), (80, 99)]}, mapping)
        self.assertEqual(text, "5-24_65-84")

    def test_positions_outside_the_mapping_are_dropped(self):
        mapping = position_map(self.SEGMENTS, "P00001")
        # Only UniProt 21..30 of this cluster is in the chain at all.
        self.assertEqual(chopping({0: [(0, 29)]}, mapping), "5-14")

    def test_a_cluster_too_small_after_mapping_is_not_a_domain(self):
        mapping = position_map(self.SEGMENTS, "P00001")
        short = MIN_DOMAIN - 1
        self.assertEqual(chopping({0: [(20, 20 + short - 1)]}, mapping), "")


class MarkdownTests(unittest.TestCase):
    RESULT = {
        "benchmark": "benchmark_ecod.txt",
        "chains": 2,
        "ground_truth": "ECOD",
        "methods": {
            "Chainsaw": {
                "input": "structure", "runs": 1, "scored_chains": 2, "missing": 0,
                "scores": {"group:all": {"chains": [2, 0.0], "mean_iou": [0.7, 0.0]}},
            },
            "Domaino": {
                "input": "sequence", "runs": 2, "scored_chains": 2, "missing": 0,
                "scores": {"group:all": {"chains": [2, 0.0], "mean_iou": [0.8, 0.01]}},
            },
        },
    }

    def test_every_method_gets_a_row_and_a_deviation_when_it_has_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "comparison.md")
            write_markdown(self.RESULT, path)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        self.assertIn("| Chainsaw | structure | 1 | 2 | 0.700 |", text)
        self.assertIn("0.800 ± 0.010", text)
        # A metric a method does not report is marked, never left blank.
        self.assertIn("n/a", text)

    def test_the_json_the_table_is_written_from_round_trips(self):
        self.assertEqual(json.loads(json.dumps(self.RESULT)), self.RESULT)


if __name__ == "__main__":
    unittest.main()
