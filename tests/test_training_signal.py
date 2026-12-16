"""Tests for the T3.4 training-signal fixes and the likelihood decoder (T3.5).

Each fix targets one mechanical cause of under-splitting multidomain chains,
so each is tested for the behaviour it exists to change, and the defaults are
tested to leave the T3.2 runs exactly as they were.
"""

import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domaino.data.schema import first_per_sequence  # noqa: E402
from domaino.model import decode as dec  # noqa: E402
from domaino.model import segmentation as seg  # noqa: E402
from domaino.train import data as tdata  # noqa: E402
from domaino.train import protocol  # noqa: E402
from domaino.train.trainer import TrainConfig  # noqa: E402


def synthetic_chain(owner, seed=0, boundary_signal=False):
    """Residue and pair probabilities for a chain whose domains are `owner`.

    The pair matrix separates the domains clearly; the boundary class is flat
    unless asked for, which is the failure the likelihood decoder must survive.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    owner = np.asarray(owner)
    length = len(owner)
    same = owner[:, None] == owner[None, :]
    pair = np.where(same, 0.85, 0.15) + rng.normal(0, 0.05, (length, length))
    pair = np.clip((pair + pair.T) / 2, 0.01, 0.99)
    residue = np.tile([0.02, 0.95, 0.03], (length, 1))
    if boundary_signal:
        for position in np.flatnonzero(owner[1:] != owner[:-1]):
            residue[position] = [0.02, 0.18, 0.80]
    return residue, pair


class PairSamplingTests(unittest.TestCase):
    def test_balanced_sampling_gives_half_the_budget_to_different_domain_pairs(self):
        import numpy as np

        domains = [[(1, 150)], [(151, 300)]]
        target, mask = seg.pair_targets(300, domains)
        rows, cols = seg.sample_pairs_balanced(target, mask, limit=4000, seed=1)
        self.assertEqual(len(rows), 4000)
        negatives = int((target[rows, cols] < 0.5).sum())
        self.assertEqual(negatives, 2000)
        self.assertEqual(len(set(zip(rows.tolist(), cols.tolist()))), 4000)
        self.assertTrue(np.all(rows < cols))

    def test_uniform_sampling_underrepresents_them(self):
        domains = [[(1, 250)], [(251, 300)]]
        target, mask = seg.pair_targets(300, domains)
        rows, cols = seg.sample_pairs(mask, limit=4000, seed=1)
        self.assertLess(int((target[rows, cols] < 0.5).sum()), 1400)

    def test_a_single_domain_chain_still_fills_its_budget(self):
        target, mask = seg.pair_targets(200, [[(1, 200)]])
        rows, cols = seg.sample_pairs_balanced(target, mask, limit=1000, seed=0)
        self.assertEqual(len(rows), 1000)
        self.assertTrue((target[rows, cols] > 0.5).all())

    def test_the_budget_grows_with_length_only_when_asked(self):
        self.assertEqual(seg.pair_budget(1000, 4000, 0, 40000), 4000)
        self.assertEqual(seg.pair_budget(100, 4000, 16, 40000), 4000)
        self.assertEqual(seg.pair_budget(1000, 4000, 16, 40000), 16000)
        self.assertEqual(seg.pair_budget(4000, 4000, 16, 40000), 40000)


class ResidueWeightTests(unittest.TestCase):
    def test_the_boundary_class_is_upweighted_and_the_scale_kept(self):
        chains = [(300, [[(1, 150)], [(151, 300)]]), (120, [[(1, 120)]])]
        weights = seg.residue_class_weights(chains)
        linker, domain, boundary = weights
        self.assertGreater(boundary, domain)
        counts = [0, 0, 0]
        for length, domains in chains:
            for label in seg.residue_targets(length, domains):
                counts[label] += 1
        mean = sum(c * w for c, w in zip(counts, weights)) / sum(counts)
        self.assertAlmostEqual(mean, 1.0, places=3)


class SamplingTests(unittest.TestCase):
    def examples(self):
        single = [tdata.ChainExample(f"s{i}", 100, [[(1, 100)]]) for i in range(6)]
        multi = [tdata.ChainExample(f"m{i}", 200, [[(1, 100)], [(101, 200)]]) for i in range(2)]
        return single + multi

    def test_one_weighted_pass_visits_multidomain_chains_twice(self):
        pool = tdata.epoch_examples(self.examples(), seed=0, multidomain_weight=2.0)
        ids = [e.chain_id for e in pool]
        self.assertEqual(ids.count("m0"), 2)
        self.assertEqual(ids.count("s0"), 1)
        self.assertEqual(len(pool), 10)

    def test_a_fixed_epoch_size_draws_by_weight(self):
        pool = tdata.epoch_examples(
            self.examples(), seed=3, multidomain_weight=3.0, epoch_size=6000
        )
        self.assertEqual(len(pool), 6000)
        share = sum(1 for e in pool if e.n_domains > 1) / len(pool)
        self.assertAlmostEqual(share, 6 / 12, delta=0.03)

    def test_the_default_is_the_plain_list(self):
        pool = tdata.epoch_examples(self.examples(), seed=0)
        self.assertEqual([e.chain_id for e in pool], [e.chain_id for e in self.examples()])


class UniqueSequenceTests(unittest.TestCase):
    def test_the_first_chain_of_each_sequence_is_kept(self):
        records = [
            types.SimpleNamespace(chain_id="1abcA", sequence="MKV", sequence_md5=None),
            types.SimpleNamespace(chain_id="2abcA", sequence="MKV", sequence_md5=None),
            types.SimpleNamespace(chain_id="3abcA", sequence="MKVL", sequence_md5=None),
            types.SimpleNamespace(chain_id="4abcA", sequence="mkv", sequence_md5=None),
        ]
        kept = [r.chain_id for r in first_per_sequence(records)]
        self.assertEqual(kept, ["1abcA", "3abcA"])


class LikelihoodDecoderTests(unittest.TestCase):
    def decode(self, owner, method, **kwargs):
        residue, pair = synthetic_chain(owner, **kwargs)
        config = dec.DecoderConfig(method=method)
        return dec.DomainDecoder(config).decode(residue, pair).domains

    def test_it_splits_where_the_boundary_head_is_silent(self):
        owner = [0] * 130 + [1] * 170
        self.assertEqual(self.decode(owner, "boundary"), [[(1, 300)]])
        self.assertEqual(self.decode(owner, "likelihood"), [[(1, 130)], [(131, 300)]])

    def test_it_recovers_a_discontinuous_domain(self):
        owner = [0] * 80 + [1] * 100 + [0] * 80
        self.assertEqual(
            self.decode(owner, "likelihood"), [[(1, 80), (181, 260)], [(81, 180)]]
        )

    def test_a_single_domain_stays_whole(self):
        self.assertEqual(self.decode([0] * 200, "likelihood"), [[(1, 200)]])

    def test_three_domains_with_boundary_peaks(self):
        owner = [0] * 90 + [1] * 120 + [2] * 90
        domains = self.decode(owner, "likelihood", boundary_signal=True)
        self.assertEqual(len(domains), 3)

    def test_a_positive_bias_merges_more(self):
        import numpy as np

        owner = np.array([0] * 100 + [1] * 100)
        residue, pair = synthetic_chain(owner)
        pair = np.where(owner[:, None] == owner[None, :], pair, 0.42)
        split = dec.DomainDecoder(dec.DecoderConfig(method="likelihood")).decode(residue, pair)
        merged = dec.DomainDecoder(
            dec.DecoderConfig(method="likelihood", merge_bias=1.0)
        ).decode(residue, pair)
        self.assertEqual(split.n_domains, 2)
        self.assertEqual(merged.n_domains, 1)

    def test_an_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            dec.DecoderConfig(method="spectral")


class TrainConfigTests(unittest.TestCase):
    def test_defaults_leave_t32_run_ids_unchanged(self):
        values = TrainConfig().as_dict()
        for name in ("pair_sampling", "pairs_per_residue", "residue_class_weighting",
                     "unique_sequences", "multidomain_weight", "epoch_size", "decoder"):
            self.assertNotIn(name, values)

    def test_a_changed_field_enters_the_identity(self):
        self.assertEqual(TrainConfig(pair_sampling="balanced").as_dict()["pair_sampling"],
                         "balanced")
        self.assertNotEqual(
            protocol.run_id({"config": TrainConfig().as_dict()}),
            protocol.run_id({"config": TrainConfig(multidomain_weight=2.0).as_dict()}),
        )

    def test_the_protocol_caps_hold_by_default_and_can_be_lifted(self):
        with self.assertRaises(ValueError):
            TrainConfig(epochs=protocol.MAX_EPOCHS + 1)
        lifted = TrainConfig(epochs=200, epoch_cap=None, max_run_hours=None)
        self.assertEqual(lifted.epochs, 200)
        self.assertIsNone(lifted.as_dict()["max_run_hours"])
        self.assertNotIn("epoch_cap", TrainConfig().as_dict())
        with self.assertRaises(ValueError):
            TrainConfig(lr_schedule="linear")

    def test_bad_values_are_rejected_at_construction(self):
        with self.assertRaises(ValueError):
            TrainConfig(pair_sampling="hard")
        with self.assertRaises(ValueError):
            TrainConfig(residue_class_weighting="focal")
        with self.assertRaises(ValueError):
            TrainConfig(multidomain_weight=0)
        with self.assertRaises(ValueError):
            TrainConfig(decoder={"method": "spectral"})


class TrainingMetricTests(unittest.TestCase):
    def test_residue_metrics_count_boundary_hits(self):
        import torch

        from domaino.train.trainer import residue_metrics

        # Classes: 0 linker, 1 domain, 2 boundary. Target has two boundary
        # residues; the prediction finds one of them and adds one false call.
        target = torch.tensor([[1, 2, 2, 1, 1, 0]])
        predicted = torch.tensor([[1, 2, 1, 2, 1, 1]])
        logits = torch.nn.functional.one_hot(predicted, 3).float()
        mask = torch.tensor([[1, 1, 1, 1, 1, 0]]).float()
        result = residue_metrics(logits, target, mask)
        self.assertAlmostEqual(result["residue_accuracy"], 3 / 5)
        self.assertAlmostEqual(result["boundary_recall"], 1 / 2)
        self.assertAlmostEqual(result["boundary_precision"], 1 / 2)

    def test_pair_metrics_split_by_pair_kind(self):
        import torch

        from domaino.train.trainer import pair_metrics

        logits = torch.tensor([3.0, 2.0, -1.0, 1.0, -2.0])
        target = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
        result = pair_metrics(logits, target)
        self.assertAlmostEqual(result["pair_accuracy_same_domain"], 2 / 3)
        self.assertAlmostEqual(result["pair_accuracy_different_domain"], 1 / 2)

    def test_cath_accuracy_skips_missing_labels(self):
        import torch

        from domaino.train.trainer import cath_accuracy

        logits = {"C": torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])}
        encoded = {"C": torch.tensor([0, 0, -100])}
        self.assertAlmostEqual(cath_accuracy(logits, encoded)["cath_accuracy_C"], 1 / 2)


class AveragingAndScheduleTests(unittest.TestCase):
    def test_the_average_follows_the_weights_and_swaps_in_place(self):
        import torch

        from domaino.train.trainer import ParameterEMA

        weight = torch.nn.Parameter(torch.zeros(3))
        ema = ParameterEMA([weight], decay=0.5)
        with torch.no_grad():
            weight.fill_(2.0)
        ema.update()                      # 0.5 * 0 + 0.5 * 2
        self.assertTrue(torch.allclose(ema.shadow[0], torch.full((3,), 1.0)))
        ema.swap()
        self.assertTrue(torch.allclose(weight, torch.full((3,), 1.0)))
        ema.swap()
        self.assertTrue(torch.allclose(weight, torch.full((3,), 2.0)))

    def test_new_schedule_options_are_validated(self):
        self.assertEqual(TrainConfig(lr_schedule="cosine").lr_schedule, "cosine")
        self.assertEqual(TrainConfig(ema_decay=0.999).as_dict()["ema_decay"], 0.999)
        self.assertNotIn("ema_decay", TrainConfig().as_dict())
        with self.assertRaises(ValueError):
            TrainConfig(ema_decay=1.0)


class EndToEndTests(unittest.TestCase):
    """Every fix switched on, through the real training loop, on tiny data."""

    def test_a_run_with_every_fix_trains_and_reports_both_decoders(self):
        import numpy as np
        import torch

        from domaino.model.embedding_store import EmbeddingStore, EmbeddingWriter, StoreMeta
        from domaino.train.trainer import train

        dim = 8
        chains = [
            ("s1", 120, [[(1, 120)]]),
            ("m1", 200, [[(1, 100)], [(101, 200)]]),
            ("d1", 240, [[(1, 60), (181, 240)], [(61, 180)]]),
            ("s2", 90, [[(1, 90)]]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            store_dir = os.path.join(directory, "store")
            meta = StoreMeta(model_name="esm2_t30_150M_UR50D", layer=30, dim=dim)
            with EmbeddingWriter(store_dir, meta) as writer:
                for chain_id, length, _ in chains:
                    writer.add(chain_id, np.random.RandomState(1).randn(length, dim).astype("float32"))
            store = EmbeddingStore(store_dir)
            examples = [tdata.ChainExample(c, n, d) for c, n, d in chains]
            config = TrainConfig(
                epochs=2, max_tokens=4000, hidden_dim=16, dropout=0.0,
                mixed_precision=False, train_classifier=False,
                pair_sampling="balanced", pairs_per_residue=4,
                residue_class_weighting="sqrt_inverse", multidomain_weight=2.0,
                epoch_size=8, decoder={"method": "likelihood"},
                epoch_cap=None, max_run_hours=None, lr_schedule="plateau",
                lr_patience=0, early_stopping_patience=5,
            )
            registry = protocol.ExperimentRegistry(os.path.join(directory, "registry"))
            record = protocol.RunRecord(
                run_id="t34-test", name="test", architecture="pairwise",
                dataset_version="dataset_v2", seed=config.seed,
            )
            seen = []
            batcher = tdata.EmbeddingBatcher(store, device=torch.device("cpu"))
            result = train(
                config, examples, examples, batcher, batcher, None, record, registry,
                os.path.join(directory, "checkpoints"), log=lambda m: None,
                on_epoch=lambda entry, scores: seen.append((entry, scores)),
            )
            self.assertEqual(result.status, "completed")
            self.assertEqual(len(seen), 2)
            entry, scores = seen[-1]
            self.assertIn("val_mean_iou_alt_decoder", entry)
            self.assertEqual(entry["alt_decoder"], "boundary")
            self.assertIn("val_multidomain_iou", entry)
            self.assertIn("segmentation_alt_decoder", scores)
            self.assertIn("learning_rate", entry)
            # With patience 0 the rate drops after any epoch that is not a
            # new best, and never below the floor.
            self.assertLessEqual(entry["learning_rate"], config.learning_rate)
            self.assertGreaterEqual(entry["learning_rate"], config.min_learning_rate)
            checkpoint = torch.load(result.selected["checkpoint"], weights_only=False)
            self.assertEqual(checkpoint["config"]["decoder"], {"method": "likelihood"})

            # The same run with averaged weights and a cosine schedule.
            config = TrainConfig(
                epochs=3, max_tokens=4000, hidden_dim=16, dropout=0.0,
                mixed_precision=False, train_classifier=False,
                lr_schedule="cosine", ema_decay=0.9, min_learning_rate=1e-4,
            )
            record = protocol.RunRecord(
                run_id="t34-test-ema", name="test", architecture="pairwise",
                dataset_version="dataset_v2", seed=config.seed,
            )
            rates = []
            result = train(
                config, examples, examples, batcher, batcher, None, record, registry,
                os.path.join(directory, "checkpoints"), log=lambda m: None,
                on_epoch=lambda entry, scores: rates.append(entry["learning_rate"]),
            )
            self.assertEqual(result.status, "completed")
            # Logged before each epoch's step: full rate, then lower, then the floor.
            self.assertAlmostEqual(rates[0], 1e-3)
            self.assertLess(rates[1], rates[0])
            self.assertAlmostEqual(rates[2], 1e-4)


if __name__ == "__main__":
    unittest.main()
