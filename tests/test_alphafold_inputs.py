"""Tests for AlphaFold structure inputs to the model (T4.6)."""

import gzip
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from domaino.data import afdb  # noqa: E402
from domaino.model import segmentation as seg  # noqa: E402
from domaino.model import structure as st  # noqa: E402
from domaino.train import data as tdata  # noqa: E402
from domaino.train import protocol  # noqa: E402
from domaino.train.trainer import TrainConfig  # noqa: E402

CHAINS = [("s1", 80, [[(1, 80)]]), ("m1", 90, [[(1, 45)], [(46, 90)]]),
          ("m3", 150, [[(1, 50)], [(51, 100)], [(101, 150)]])]


def fake_structure(length, seed=0, missing=()):
    """Float pLDDT, distances and PAE for a chain, NaN at `missing` residues."""
    import numpy as np

    rng = np.random.RandomState(seed)
    xyz = rng.randn(length, 3).cumsum(0) * 3.8
    distance = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1).astype("float32")
    pae = rng.uniform(0, 31, (length, length)).astype("float32")
    plddt = rng.uniform(30, 100, length).astype("float32")
    for i in missing:
        plddt[i] = np.nan
        distance[i, :] = distance[:, i] = np.nan
        pae[i, :] = pae[:, i] = np.nan
    return plddt, distance, pae


class StoreTests(unittest.TestCase):
    def test_round_trip_keeps_values_and_marks_missing(self):
        import numpy as np

        plddt, distance, pae = fake_structure(30, missing=(4,))
        with tempfile.TemporaryDirectory() as root:
            with st.StructureWriter(root, source="test") as writer:
                writer.add("a", plddt, distance, pae)
                writer.add("b", *fake_structure(12, seed=1))
            store = st.StructureStore(root)
            self.assertEqual(len(store), 2)
            p, d, e = store.get("a")
            self.assertEqual(p[4], st.MISSING)
            self.assertTrue((d[4] == st.MISSING).all() and (e[:, 4] == st.MISSING).all())
            keep = ~np.isnan(distance) & (distance < 63)
            np.testing.assert_allclose(d[keep] / st.DISTANCE_SCALE, distance[keep], atol=0.13)
            np.testing.assert_allclose(e[~np.isnan(pae)] / st.PAE_SCALE, pae[~np.isnan(pae)], atol=0.07)
            self.assertEqual(store.get("b")[0].shape, (12,))


class MappingTests(unittest.TestCase):
    def model(self, sequence, seed=0):
        plddt, distance, pae = fake_structure(len(sequence), seed)
        import numpy as np

        xyz = np.random.RandomState(seed).randn(len(sequence), 3).astype("float32") * 10
        return sequence, xyz, plddt, pae

    def test_a_chain_is_cut_from_its_uniprot_model(self):
        import numpy as np

        model = self.model("MKTAYIAKQRQISFVKSHFSRQ")
        chain = "TAYIAKQRQ"                      # model residues 3..11
        features, reason = afdb.chain_features(chain, [("P1", 1, 9, 3, 11)], {"P1": model})
        self.assertEqual(reason, "ok")
        plddt, distance, pae = features
        np.testing.assert_allclose(plddt, model[2][2:11])
        np.testing.assert_allclose(pae, model[3][2:11, 2:11])
        expected = np.linalg.norm(model[1][2, :] - model[1][5, :])
        self.assertAlmostEqual(float(distance[0, 3]), float(expected), places=4)

    def test_unmapped_residues_and_cross_entry_pairs_are_missing(self):
        import numpy as np

        a, b = self.model("AAAAAAAAAA", 1), self.model("CCCCCCCCCC", 2)
        chain = "AAAAGGCCCC"
        segments = [("PA", 1, 4, 1, 4), ("PB", 7, 10, 1, 4)]
        (plddt, distance, pae), reason = afdb.chain_features(chain, segments, {"PA": a, "PB": b})
        self.assertEqual(reason, "ok")
        self.assertTrue(np.isnan(plddt[4]) and np.isnan(plddt[5]))
        self.assertTrue(np.isnan(distance[0, 8]))            # different entries
        self.assertFalse(np.isnan(distance[0, 3]) or np.isnan(distance[6, 9]))

    def test_a_poor_sequence_match_is_rejected(self):
        model = self.model("MKTAYIAKQR")
        _, reason = afdb.chain_features("GGGGGGGGGG", [("P1", 1, 10, 1, 10)], {"P1": model})
        self.assertEqual(reason, "sequence_mismatch")
        _, reason = afdb.chain_features("MKTAYIAKQR", [("P1", 1, 10, 1, 10)], {})
        self.assertEqual(reason, "no_model")

    def test_models_are_read_from_the_downloaded_files(self):
        with tempfile.TemporaryDirectory() as root:
            path = afdb.model_path(root, "P12345", "model")
            os.makedirs(os.path.dirname(path))
            lines = []
            for i, aa in enumerate(("MET", "LYS", "THR"), 1):
                lines.append(f"ATOM  {i:5d}  CA  {aa} A{i:4d}    {i * 3.8:8.3f}{0:8.3f}{0:8.3f}  1.00{50 + i:6.2f}           C")
            with gzip.open(path, "wt") as handle:
                handle.write("\n".join(lines) + "\n")
            with gzip.open(afdb.model_path(root, "P12345", "pae"), "wt") as handle:
                json.dump([{"predicted_aligned_error": [[0, 1, 2], [1, 0, 1], [2, 1, 0]]}], handle)
            sequence, coords, plddt, pae = afdb.read_model(root, "P12345")
            self.assertEqual(sequence, "MKT")
            self.assertAlmostEqual(float(coords[2, 0]), 11.4, places=3)
            self.assertAlmostEqual(float(plddt[0]), 51.0)
            self.assertEqual(pae.shape, (3, 3))


class RateLimitTests(unittest.TestCase):
    def test_a_refusal_pauses_and_slows_and_successes_speed_up(self):
        limiter = afdb.RateLimiter(rate=4.0, low=0.5, high=8.0)
        limiter.too_many()
        self.assertAlmostEqual(limiter.rate, 2.4)
        paused = limiter.pause_until
        limiter.too_many()                     # same burst: no second slowdown
        self.assertAlmostEqual(limiter.rate, 2.4)
        self.assertEqual(limiter.pause_until, paused)
        for _ in range(300):
            limiter.success()
        self.assertAlmostEqual(limiter.rate, 2.64)


class InputTests(unittest.TestCase):
    def tensors(self, *chains):
        import numpy as np
        import torch

        longest = max(c[0].shape[0] for c in chains)
        quantised = [st.quantise(*c) for c in chains]
        plddt = np.full((len(chains), longest), st.MISSING, np.uint8)
        dist = np.full((len(chains), longest, longest), st.MISSING, np.uint8)
        pae = dist.copy()
        mask = np.zeros((len(chains), longest), np.float32)
        for row, (p, d, e) in enumerate(quantised):
            n = p.shape[0]
            plddt[row, :n], dist[row, :n, :n], pae[row, :n, :n], mask[row, :n] = p, d, e, 1
        return tuple(torch.from_numpy(a) for a in (plddt, dist, pae)), torch.from_numpy(mask)

    def test_shapes_symmetry_and_zeros_where_missing(self):
        import torch

        structure, mask = self.tensors(fake_structure(20, missing=(3,)), fake_structure(14, seed=1))
        pairs, residues = st.structure_inputs(structure, mask)
        self.assertEqual(tuple(pairs.shape), (2, st.PAIR_CHANNELS, 20, 20))
        self.assertEqual(tuple(residues.shape), (2, 20, st.RESIDUE_CHANNELS))
        torch.testing.assert_close(pairs, pairs.transpose(2, 3))
        self.assertEqual(float(pairs[0, :, 3].abs().sum()), 0.0)        # missing residue
        self.assertEqual(float(pairs[1, :, 14:].abs().sum()), 0.0)      # padding
        self.assertEqual(float(residues[0, 3, 1]), 0.0)                 # has-structure flag
        self.assertEqual(float(residues[0, 2, 1]), 1.0)

    def test_missing_structure_reads_as_all_zero(self):
        import torch

        mask = torch.ones(2, 9)
        pairs, residues = st.structure_inputs(st.missing_structure(mask), mask)
        self.assertEqual(float(pairs.abs().sum()) + float(residues.abs().sum()), 0.0)

    def test_dropout_hides_whole_chains(self):
        import torch

        structure, _ = self.tensors(*(fake_structure(10, seed=s) for s in range(8)))
        dropped = st.drop_structures(structure, 0.5, generator=torch.Generator().manual_seed(0))
        hidden = [bool((dropped[0][row] == st.MISSING).all()) for row in range(8)]
        self.assertTrue(any(hidden) and not all(hidden))
        self.assertIs(st.drop_structures(structure, 0.0), structure)


def small(**extra):
    return seg.SegmentationConfig(input_dim=8, hidden_dim=16, dilations=(1, 2), dropout=0.0,
                                  attention_layers=2, attention_heads=4, **extra)


class NetworkTests(unittest.TestCase):
    def test_a_fresh_structure_network_matches_the_plain_one(self):
        import torch

        torch.manual_seed(0)
        with_structure = seg.build_network(small(structure_inputs=True, structure_channels=4)).eval()
        plain = seg.build_network(small()).eval()
        plain.load_state_dict({k: v for k, v in with_structure.state_dict().items()
                               if not k.startswith("structure_") and not k.endswith("structure_weight")})
        embeddings, mask = torch.randn(2, 20, 8), torch.ones(2, 20)
        structure, _ = InputTests().tensors(fake_structure(20), fake_structure(20, seed=1))
        a = with_structure(embeddings, mask=mask, structure=structure)
        b = plain(embeddings, mask=mask)
        torch.testing.assert_close(a["residue_logits"], b["residue_logits"])
        torch.testing.assert_close(with_structure.pair_matrix(a, 0, 20), plain.pair_matrix(b, 0, 20))
        # Without structure the network runs in sequence-only mode.
        torch.testing.assert_close(with_structure(embeddings, mask=mask)["residue_logits"], b["residue_logits"])

    def test_every_entry_point_learns(self):
        import torch

        network = seg.build_network(small(structure_inputs=True, structure_channels=4))
        structure, _ = InputTests().tensors(fake_structure(16), fake_structure(16, seed=1))
        out = network(torch.randn(2, 16, 8), mask=torch.ones(2, 16), structure=structure)
        (out["residue_logits"].sum() + out["pair_logits"].sum()).backward()
        self.assertGreater(float(network.structure_residue.weight.grad.abs().sum()), 0)
        self.assertGreater(float(network.attention[0].structure_weight.grad.abs().sum()), 0)
        self.assertGreater(float(network.structure_branch.output.weight.grad.abs().sum()), 0)

    def test_sampled_pairs_agree_with_the_full_matrix(self):
        import torch

        torch.manual_seed(1)
        network = seg.build_network(small(structure_inputs=True, structure_channels=4)).eval()
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
        structure, _ = InputTests().tensors(fake_structure(12))
        embeddings, mask = torch.randn(1, 12, 8), torch.ones(1, 12)
        full = network(embeddings, mask=mask, structure=structure)
        rows, cols = [0, 3, 7], [5, 11, 2]
        sampled = network.score_pair_set(full, 0, rows, cols)
        torch.testing.assert_close(sampled, network.pair_matrix(full, 0, 12)[rows, cols])


class TrainingTests(unittest.TestCase):
    def test_a_structure_run_starts_from_a_checkpoint_without_structure(self):
        import numpy as np
        import torch

        from domaino.model.embedding_store import EmbeddingStore, EmbeddingWriter, StoreMeta
        from domaino.train import tune_decoder
        from domaino.train.trainer import train

        with tempfile.TemporaryDirectory() as directory:
            store_dir = os.path.join(directory, "store")
            with EmbeddingWriter(store_dir, StoreMeta("esm2_t30_150M_UR50D", 30, 8)) as writer:
                for index, (chain_id, length, _) in enumerate(CHAINS):
                    writer.add(chain_id, np.random.RandomState(index).randn(length, 8).astype("float32"))
            structure_dir = st.structure_store_path(directory, "train")
            with st.StructureWriter(structure_dir, source="test") as writer:
                for index, (chain_id, length, _) in enumerate(CHAINS[:2]):   # m3 has none
                    writer.add(chain_id, *fake_structure(length, seed=index))
            plain = tdata.EmbeddingBatcher(EmbeddingStore(store_dir), device=torch.device("cpu"))
            with_structure = tdata.EmbeddingBatcher(
                EmbeddingStore(store_dir), device=torch.device("cpu"),
                structure_stores=tdata.open_structure_stores(directory, "train"))
            examples = [tdata.ChainExample(c, n, d) for c, n, d in CHAINS]
            plddt, _, _ = with_structure.structure(examples)
            self.assertTrue(bool((plddt[2] == st.MISSING).all()))
            registry = protocol.ExperimentRegistry(os.path.join(directory, "registry"))
            common = dict(epochs=1, max_tokens=4000, hidden_dim=16, dropout=0.0, mixed_precision=False,
                          train_classifier=False, attention_layers=1, attention_heads=4,
                          epoch_cap=None, max_run_hours=None)

            def run(config, batcher, run_id):
                record = protocol.RunRecord(run_id=run_id, name="test", architecture="pairwise",
                                            dataset_version="dataset_v2", seed=config.seed)
                result = train(config, examples, examples, batcher, batcher, None, record, registry,
                               os.path.join(directory, run_id), log=lambda m: None)
                self.assertEqual(result.status, "completed")
                return result

            pretrained = run(TrainConfig(**common), plain, "pre").selected["checkpoint"]
            tuned = run(TrainConfig(**common, structure_inputs=True, structure_channels=4,
                                    init_checkpoint=pretrained), with_structure, "ft")
            network, _ = tune_decoder.load_network(tuned.selected["checkpoint"], torch.device("cpu"))
            self.assertTrue(network.uses_structure)
            rows = tune_decoder.decode_all(network, examples, with_structure,
                                           [{"method": "boundary", "boundary_threshold": 0.1}], 4000)
            self.assertEqual(len(rows[0]), 3)

    def test_new_fields_leave_existing_run_ids_alone(self):
        for name in ("structure_inputs", "structure_channels", "structure_dropout"):
            self.assertNotIn(name, TrainConfig().as_dict())


if __name__ == "__main__":
    unittest.main()
