"""Tests for the UniDoc wrapper: its output format and TED's trimming step.

UniDoc writes ranges with `~` and separates domains with `/`, so the conversion
into this project's chopping format is the place a silent mistake would turn
into a wrong number in the comparison table.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domaino.train.run_unidoc import (  # noqa: E402
    as_chopping, parse_unidoc, read_merizo, trim_structure,
)

# Two residues of a chain, enough to tell which lines a trim keeps.
def atom(number: int, name: str = " CA ") -> str:
    return (f"ATOM  {number:>5} {name} ALA A{number:>4}    "
            f"{0.0:>8.3f}{0.0:>8.3f}{0.0:>8.3f}  1.00 50.00           C\n")


class ParseTests(unittest.TestCase):
    def test_a_single_domain(self):
        self.assertEqual(parse_unidoc("2~240"), [[(2, 240)]])

    def test_domains_split_on_slash_and_segments_on_comma(self):
        # UniDoc's own example output for 1a4i, which our build reproduces.
        self.assertEqual(parse_unidoc("2~240,251~296"), [[(2, 240), (251, 296)]])
        self.assertEqual(parse_unidoc("2~240/251~296"), [[(2, 240)], [(251, 296)]])

    def test_domains_come_back_in_sequence_order(self):
        # UniDoc lists them in its own order; the table wants them ordered.
        parsed = parse_unidoc("231~244,253~497/22~221/222~230,498~585")
        self.assertEqual([d[0][0] for d in parsed], [22, 222, 231])

    def test_an_empty_or_broken_answer_is_no_domains(self):
        self.assertEqual(parse_unidoc(""), [])
        self.assertEqual(parse_unidoc("not-a-range"), [])

    def test_the_chopping_uses_this_projects_separators(self):
        parsed = parse_unidoc("231~244,253~497/22~221")
        self.assertEqual(as_chopping(parsed), "22-221,231-244_253-497")


class MerizoReadingTests(unittest.TestCase):
    ROW = ("9zauA.pdb\t556\t556\t0\t2\t1.00000\t10.36361\t"
           "22-225_551-585,226-244_253-550\n")

    def test_the_domain_residues_are_read_from_the_result_column(self):
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as handle:
            handle.write(self.ROW)
            path = handle.name
        try:
            kept = read_merizo(path)
        finally:
            os.unlink(path)
        self.assertEqual(kept["9zauA"],
                         [(22, 225), (226, 244), (253, 550), (551, 585)])

    def test_a_header_or_short_line_is_ignored(self):
        with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as handle:
            handle.write("input\tnres\n" + self.ROW)
            path = handle.name
        try:
            self.assertEqual(list(read_merizo(path)), ["9zauA"])
        finally:
            os.unlink(path)


class TrimmingTests(unittest.TestCase):
    """TED feeds UniDoc the structure with Merizo's non-domain residues gone."""

    def structure(self, numbers):
        handle = tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False)
        handle.write("HEADER    something\n")
        for number in numbers:
            handle.write(atom(number))
        handle.write("END\n")
        handle.close()
        return handle.name

    def test_only_residues_inside_the_spans_survive(self):
        source = self.structure([1, 2, 3, 10, 11, 20])
        target = source + ".trimmed"
        try:
            self.assertTrue(trim_structure(source, target, [(2, 3), (10, 11)]))
            with open(target, encoding="utf-8") as handle:
                kept = [int(line[22:26]) for line in handle if line.startswith("ATOM")]
        finally:
            for path in (source, target):
                if os.path.exists(path):
                    os.unlink(path)
        self.assertEqual(kept, [2, 3, 10, 11])

    def test_a_chain_with_nothing_left_is_reported_rather_than_run(self):
        source = self.structure([1, 2, 3])
        target = source + ".trimmed"
        try:
            self.assertFalse(trim_structure(source, target, [(50, 60)]))
        finally:
            for path in (source, target):
                if os.path.exists(path):
                    os.unlink(path)

    def test_non_atom_records_are_dropped(self):
        source = self.structure([1])
        target = source + ".trimmed"
        try:
            trim_structure(source, target, [(1, 1)])
            with open(target, encoding="utf-8") as handle:
                text = handle.read()
        finally:
            for path in (source, target):
                if os.path.exists(path):
                    os.unlink(path)
        self.assertNotIn("HEADER", text)
        self.assertTrue(text.endswith("END\n"))


if __name__ == "__main__":
    unittest.main()
