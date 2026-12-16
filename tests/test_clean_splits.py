"""Tests for the homology-clean split lists (dataset_v3)."""

import gzip
import json
import os
import random
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domaino.data import clean_splits as cs  # noqa: E402

MMSEQS = shutil.which("mmseqs") or os.path.join(os.path.dirname(sys.executable), "mmseqs")


class PairRuleTests(unittest.TestCase):
    def test_both_thresholds_are_needed_and_direction_does_not_matter(self):
        hits = [("a", "b", 0.30, 50), ("b", "a", 0.9, 80), ("a", "c", 0.29, 200),
                ("a", "d", 0.9, 49), ("e", "e", 1.0, 300)]
        self.assertEqual(cs.related_pairs(hits, 0.3, 50), {("a", "b")})


class CleanRuleTests(unittest.TestCase):
    def test_each_split_keeps_only_what_its_rule_allows(self):
        sequences = {
            "train": {"t1", "t2", "t3", "dup_bench"},
            "validation": {"v1", "v2", "v3", "dup_train"},
            "test": {"x1", "x2", "x3"},
            "benchmark_chainsaw": {"b1", "dup_bench"},
        }
        sequences["train"].add("dup_train")
        pairs = {("b1", "t1"), ("t2", "v1"), ("b1", "v2"), ("v3", "x1"), ("t1", "x2")}
        pairs = {tuple(sorted(p)) for p in pairs}
        kept = cs.clean(sequences, pairs)
        # t1 is related to the benchmark, dup_bench is the benchmark itself.
        self.assertEqual(kept["train"], {"t2", "t3", "dup_train"})
        # v1 is related to kept train t2, v2 to the benchmark, dup_train is in train.
        self.assertEqual(kept["validation"], {"v3"})
        # x1 is related to kept validation v3; x2 only to t1, which was dropped.
        self.assertEqual(kept["test"], {"x2", "x3"})
        self.assertEqual(kept["benchmark_chainsaw"], {"b1", "dup_bench"})


class CleanTedRuleTests(unittest.TestCase):
    def test_only_chains_paired_with_an_evaluation_sequence_are_dropped(self):
        from domaino.data import clean_ted

        pairs = {tuple(sorted(p)) for p in
                 [("T1", "ev1"), ("T2", "T3"), ("ev1", "ev2"), ("T4", "ev2")]}
        self.assertEqual(clean_ted.drop_related(["T1", "T2", "T3", "T4", "T5"], pairs, {"ev1", "ev2"}),
                         ["T2", "T3", "T5"])


@unittest.skipUnless(os.path.exists(MMSEQS), "MMseqs2 is not installed")
class EndToEndTests(unittest.TestCase):
    def test_related_and_identical_training_chains_are_dropped(self):
        rng = random.Random(0)
        aa = "ACDEFGHIKLMNPQRSTVWY"

        def make(n):
            return "".join(rng.choice(aa) for _ in range(n))

        def mutate(sequence, share):
            return "".join(rng.choice(aa) if rng.random() < share else c for c in sequence)

        bench, other, val = make(200), make(220), make(180)
        short = make(40)
        chains = {
            "train": [("tr_hom", mutate(bench, 0.35)), ("tr_same", bench), ("tr_same_twin", bench),
                      ("tr_ok", other), ("tr_short", short)],
            "validation": [("va_ok", val), ("va_ok_twin", val), ("va_hom", mutate(other, 0.35))],
            "test": [("te_ok", make(150))],
            "benchmark_chainsaw": [("be1", bench), ("be_short", short)],
        }
        with tempfile.TemporaryDirectory() as directory:
            os.makedirs(os.path.join(directory, "src", "splits"))
            with gzip.open(os.path.join(directory, "records.jsonl.gz"), "wt") as handle:
                for split, members in chains.items():
                    with open(os.path.join(directory, "src", "splits", f"{split}.txt"), "wt") as out:
                        out.writelines(f"{name}\n" for name, _ in members)
                    for name, sequence in members:
                        handle.write(json.dumps({
                            "record_id": f"cath:{name}", "source": "cath", "source_version": "4.4.0",
                            "chain_id": name, "length": len(sequence), "sequence": sequence,
                            "domains": [{"domain_id": name + "00", "segments": [[1, len(sequence)]],
                                         "cath": None, "clusters": {}, "quality": {}}],
                            "supervision": {"residue_labels": True, "pairwise": True,
                                            "complete_partition": True, "cath_labels": False,
                                            "weight": 1.0},
                        }) + "\n")
            cs.main(["--records", os.path.join(directory, "records.jsonl.gz"),
                     "--source", os.path.join(directory, "src"),
                     "--out", os.path.join(directory, "out"),
                     "--work", os.path.join(directory, "work"),
                     "--mmseqs", MMSEQS, "--threads", "2"])

            def read(split, root="out"):
                with open(os.path.join(directory, root, "splits", f"{split}.txt")) as handle:
                    return handle.read().split()

            self.assertEqual(read("train"), ["tr_ok"])
            self.assertEqual(read("validation"), ["va_ok"])
            self.assertEqual(read("test"), ["te_ok"])
            self.assertEqual(read("benchmark_chainsaw"), ["be1", "be_short"])
            # The source manifest is untouched.
            self.assertEqual(len(read("train", "src")), 5)


if __name__ == "__main__":
    unittest.main()
