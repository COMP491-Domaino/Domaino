"""Tests for the T3.8 discontinuous-domain work: sampling, decoding, attention."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domaino.model import decode as dec  # noqa: E402
from domaino.model import segmentation as seg  # noqa: E402
from domaino.train import data as tdata  # noqa: E402
from domaino.train import protocol  # noqa: E402
from domaino.train.trainer import TrainConfig  # noqa: E402

# Domain A is split by domain B, which is inserted between A's two segments.
SPLIT_CHAIN = [[(1, 30), (61, 90)], [(31, 60)]]


class DiscontinuityPairTests(unittest.TestCase):
    def test_half_join_segments_and_half_separate_the_insert(self):
        import numpy as np

        target, _ = seg.pair_targets(90, SPLIT_CHAIN)
        rows, cols = seg.discontinuity_pairs(SPLIT_CHAIN, 90, 400, np.random.default_rng(0))
        self.assertEqual(len(rows), 400)
        labels = target[rows, cols]
        self.assertEqual(int(labels.sum()), 200)
        together = labels > 0.5
        # Positives cross A's two segments; negatives pair A with B.
        self.assertTrue(np.all((rows[together] < 30) & (cols[together] >= 60)))
        apart_cols = cols[~together]
        self.assertTrue(np.all((apart_cols >= 30) & (apart_cols < 60)))

    def test_a_chain_without_discontinuous_domains_gives_none(self):
        import numpy as np

        rows, _ = seg.discontinuity_pairs([[(1, 50)], [(51, 100)]], 100, 50,
                                          np.random.default_rng(0))
        self.assertEqual(len(rows), 0)

    def test_structured_sampling_reserves_its_share_and_keeps_the_budget(self):
        import numpy as np

        target, mask = seg.pair_targets(90, SPLIT_CHAIN)
        rows, cols = seg.sample_pairs_structured(target, mask, SPLIT_CHAIN, 1000,
                                                 seed=1, hard_fraction=0.25)
        self.assertEqual(len(rows), 1000)
        cross = (rows < 30) & (cols >= 60)
        # Balanced sampling alone would give these about their 11% share of pairs.
        self.assertGreater(cross.mean(), 0.15)

    def test_without_discontinuous_domains_it_is_balanced_sampling(self):
        import numpy as np

        domains = [[(1, 50)], [(51, 100)]]
        target, mask = seg.pair_targets(100, domains)
        structured = seg.sample_pairs_structured(target, mask, domains, 500, seed=3)
        balanced = seg.sample_pairs_balanced(target, mask, 500, seed=3)
        np.testing.assert_array_equal(structured[0], balanced[0])
        np.testing.assert_array_equal(structured[1], balanced[1])


class EpochSamplingTests(unittest.TestCase):
    def test_discontinuous_chains_are_drawn_more_often(self):
        examples = [
            tdata.ChainExample("single", 90, [[(1, 90)]]),
            tdata.ChainExample("multi", 90, [[(1, 45)], [(46, 90)]]),
            tdata.ChainExample("split", 90, SPLIT_CHAIN),
        ]
        drawn = tdata.epoch_examples(examples, seed=0, multidomain_weight=2.0,
                                     epoch_size=60000, discontinuous_weight=4.0)
        counts = {c: sum(1 for e in drawn if e.chain_id == c) for c in ("single", "multi", "split")}
        self.assertAlmostEqual(counts["split"] / counts["single"], 4.0, delta=0.3)
        self.assertAlmostEqual(counts["multi"] / counts["single"], 2.0, delta=0.2)


class NonadjacentDecoderTests(unittest.TestCase):
    BLOCKS = [(1, 50), (51, 100), (101, 150)]

    def pair_matrix(self, cross_segment):
        """Blocks A1 | B | A2 of 50 residues (above the decoder's 40-residue
        minimum): A's halves agree at `cross_segment`, B stays apart."""
        import numpy as np

        owner = np.array([0] * 50 + [1] * 50 + [2] * 50)
        p = np.full((150, 150), 0.1)
        p[owner[:, None] == owner[None, :]] = 0.9
        p[np.ix_(owner == 0, owner == 2)] = cross_segment
        p[np.ix_(owner == 2, owner == 0)] = cross_segment
        return p

    def test_a_lower_threshold_joins_far_segments_only_when_asked(self):
        blocks = self.BLOCKS
        p = self.pair_matrix(0.55)
        self.assertEqual(seg_groups(dec.cluster_blocks(p, blocks, 0.6)), 3)
        groups = dec.cluster_blocks(p, blocks, 0.6, nonadjacent_threshold=0.5)
        self.assertIn([0, 2], groups)

    def test_the_default_is_the_old_behaviour(self):
        blocks = self.BLOCKS
        for value in (0.3, 0.55, 0.7):
            p = self.pair_matrix(value)
            self.assertEqual(dec.cluster_blocks(p, blocks, 0.6),
                             dec.cluster_blocks(p, blocks, 0.6, None))

    def test_the_likelihood_bias_joins_far_segments(self):
        blocks = self.BLOCKS
        log_odds = dec.pair_log_odds(self.pair_matrix(0.4))
        self.assertEqual(len(dec.cluster_by_likelihood(log_odds, blocks)), 3)
        groups = dec.cluster_by_likelihood(log_odds, blocks, nonadjacent_bias=1.0)
        self.assertIn([0, 2], groups)

    def test_the_decoder_carries_the_setting_through(self):
        import numpy as np

        residue = np.tile([0.02, 0.96, 0.02], (150, 1))
        residue[[49, 50, 99, 100]] = [0.02, 0.18, 0.80]
        p = self.pair_matrix(0.55)
        plain = dec.DomainDecoder(dec.DecoderConfig(boundary_threshold=0.5,
                                                    same_domain_threshold=0.6))
        joined = dec.DomainDecoder(dec.DecoderConfig(boundary_threshold=0.5,
                                                     same_domain_threshold=0.6,
                                                     nonadjacent_threshold=0.5))
        self.assertEqual(plain.decode(residue, p).discontinuous, 0)
        self.assertEqual(joined.decode(residue, p).discontinuous, 1)


def seg_groups(groups):
    return len(groups)


class AttentionNetworkTests(unittest.TestCase):
    def network(self):
        import torch

        torch.manual_seed(0)
        config = seg.SegmentationConfig(input_dim=8, hidden_dim=16, dilations=(1, 2),
                                        dropout=0.0, pair_rank=8, attention_layers=2,
                                        attention_heads=4)
        return seg.build_network(config).eval()

    def test_padding_never_reaches_real_residues(self):
        import torch

        network = self.network()
        embeddings = torch.randn(2, 40, 8)
        mask = torch.ones(2, 40)
        mask[1, 25:] = 0
        out = network(embeddings, mask=mask)
        noisy = embeddings.clone()
        noisy[1, 25:] = 100.0
        again = network(noisy, mask=mask)
        torch.testing.assert_close(again["residue_logits"][1, :25], out["residue_logits"][1, :25])
        torch.testing.assert_close(network.pair_matrix(again, 1, 25), network.pair_matrix(out, 1, 25))

    def test_far_residues_can_now_influence_each_other(self):
        import torch

        network = self.network()
        embeddings = torch.randn(1, 600, 8)
        out = network(embeddings, mask=torch.ones(1, 600))
        changed = embeddings.clone()
        changed[0, 500:] = torch.randn(100, 8)
        again = network(changed, mask=torch.ones(1, 600))
        # Residue 0 is far beyond the convolutional trunk's reach of residue 500.
        self.assertGreater(float((again["features"][0, 0] - out["features"][0, 0]).abs().max()), 1e-4)

    def test_gradients_reach_the_attention_layers(self):
        network = self.network().train()
        import torch

        out = network(torch.randn(2, 30, 8), mask=torch.ones(2, 30))
        (out["residue_logits"].sum() + out["pair_logits"].sum()).backward()
        layer = network.attention[0]
        self.assertGreater(float(layer.qkv.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(layer.position_bias.weight.grad)

    def test_old_configs_build_without_attention(self):
        network = seg.build_network(seg.SegmentationConfig(input_dim=8, hidden_dim=16))
        self.assertEqual(len(network.attention), 0)
        with self.assertRaises(ValueError):
            seg.SegmentationConfig(hidden_dim=30, attention_layers=1, attention_heads=8)


class DiscontinuousConfigTests(unittest.TestCase):
    def test_new_fields_leave_existing_run_ids_alone(self):
        values = TrainConfig().as_dict()
        for name in ("discontinuous_weight", "hard_pair_fraction", "attention_layers",
                     "attention_heads"):
            self.assertNotIn(name, values)

    def test_bad_values_are_rejected(self):
        with self.assertRaises(ValueError):
            TrainConfig(hard_pair_fraction=1.0)
        with self.assertRaises(ValueError):
            TrainConfig(discontinuous_weight=0.0)
        TrainConfig(pair_sampling="structured")


class DiscontinuousEndToEndTests(unittest.TestCase):
    def test_a_run_with_attention_and_structured_pairs_trains_and_reloads(self):
        import numpy as np
        import torch

        from domaino.model.embedding_store import EmbeddingStore, EmbeddingWriter, StoreMeta
        from domaino.train import tune_decoder
        from domaino.train.trainer import train

        chains = [
            ("s1", 80, [[(1, 80)]]),
            ("m1", 90, [[(1, 45)], [(46, 90)]]),
            ("d1", 90, SPLIT_CHAIN),
        ]
        with tempfile.TemporaryDirectory() as directory:
            store_dir = os.path.join(directory, "store")
            with EmbeddingWriter(store_dir, StoreMeta("esm2_t30_150M_UR50D", 30, 8)) as writer:
                for chain_id, length, _ in chains:
                    writer.add(chain_id, np.random.RandomState(1).randn(length, 8).astype("float32"))
            batcher = tdata.EmbeddingBatcher(EmbeddingStore(store_dir), device=torch.device("cpu"))
            examples = [tdata.ChainExample(c, n, d) for c, n, d in chains]
            config = TrainConfig(
                epochs=2, max_tokens=4000, hidden_dim=16, dropout=0.0, mixed_precision=False,
                train_classifier=False, pair_sampling="structured", pairs_per_residue=4,
                discontinuous_weight=3.0, multidomain_weight=2.0, epoch_size=6,
                attention_layers=2, attention_heads=4, epoch_cap=None, max_run_hours=None,
            )
            registry = protocol.ExperimentRegistry(os.path.join(directory, "registry"))
            record = protocol.RunRecord(run_id="t38-test", name="test", architecture="pairwise",
                                        dataset_version="dataset_v2", seed=config.seed)
            result = train(config, examples, examples, batcher, batcher, None, record, registry,
                           os.path.join(directory, "checkpoints"), log=lambda m: None)
            self.assertEqual(result.status, "completed")
            network, _ = tune_decoder.load_network(result.selected["checkpoint"], torch.device("cpu"))
            self.assertEqual(len(network.attention), 2)
            rows = tune_decoder.decode_all(network, examples, batcher,
                                           [{"method": "boundary", "nonadjacent_threshold": 0.4}], 4000)
            self.assertEqual(len(rows[0]), 3)


if __name__ == "__main__":
    unittest.main()
