"""AlphaFold structure features as model input (task T4.6).

For each chain (see `domaino.data.afdb`) the store holds what the AlphaFold DB
model says about it, over the chain's own residues:

  pLDDT      per residue, AlphaFold's confidence (0-100)
  distance   per residue pair, the C-alpha distance in the model
  PAE        per residue pair, AlphaFold's predicted aligned error: low when
             it is sure of the two residues' relative position, which holds
             within a domain and fails between domains

All three are quantised to ``uint8``: pLDDT as is, distances in 0.25 A steps up
to 63.5 A, PAE in 0.125 A steps (the AlphaFold DB reports whole Angstroms up to
31). 255 marks a residue or pair with no structure. A chain without any usable
model is absent from the store, and the network then reads it as all-missing,
which is also how it runs on a sequence that has no structure at all.

`structure_inputs` turns the stored bytes into what the network reads:
``(batch, PAIR_CHANNELS, length, length)`` pair channels -- radial basis
encodings of distance and PAE plus a validity channel -- and
``(batch, length, RESIDUE_CHANNELS)`` residue features: pLDDT, whether the
residue has structure, and insulation profiles of the model's contact map and
of its PAE map, whose dips mark where domains meet (`insulation_features`).
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Sequence, Tuple


INDEX_NAME = "index.json"
SHARD_TEMPLATE = "shard-{:04d}.u8"
DEFAULT_SHARD_BYTES = 8_000_000_000
MISSING = 255
DISTANCE_SCALE = 4.0      # steps per Angstrom
PAE_SCALE = 8.0
DISTANCE_CENTRES = (4.0, 8.0, 12.0, 16.0, 24.0, 32.0)
DISTANCE_WIDTH = 4.0
PAE_CENTRES = (1.0, 4.0, 8.0, 16.0, 28.0)
PAE_WIDTH = 4.0
# Window sizes, in residues, for the insulation profiles: two features each
# (crossing density, local density).
INSULATION_WINDOWS = (8, 16, 32, 64)
INSULATION_CHANNELS = 2 * len(INSULATION_WINDOWS)
PAIR_CHANNELS = len(DISTANCE_CENTRES) + len(PAE_CENTRES) + 1
# With `split_validity`, distance and aligned error carry a validity channel
# each, so a model whose aligned error was never downloaded still contributes
# its geometry. The bulk AlphaFold archives ship models without PAE, which is
# the only affordable way to put structure into pretraining.
PAIR_CHANNELS_SPLIT = PAIR_CHANNELS + 1
RESIDUE_CHANNELS = 2 + 2 * INSULATION_CHANNELS


def pair_channels(split_validity: bool) -> int:
    return PAIR_CHANNELS_SPLIT if split_validity else PAIR_CHANNELS


def structure_store_path(embeddings_root: str, split: str) -> str:
    """Where a split's AlphaFold features live, beside its embedding cache."""
    return os.path.join(embeddings_root, f"afdb-structure-{split}")


def quantise(plddt, distance, pae):
    """Arrays of NaN-marked floats -> the three uint8 arrays the store keeps."""
    import numpy as np

    def q(values, scale, top):
        values = np.asarray(values, dtype=np.float32)
        out = np.clip(np.rint(np.nan_to_num(values, nan=0.0) * scale), 0, top).astype(np.uint8)
        out[np.isnan(values)] = MISSING
        return out

    return q(plddt, 1.0, 100), q(distance, DISTANCE_SCALE, 254), q(pae, PAE_SCALE, 254)


class StructureWriter:
    """Append per-chain structure features to sharded files, with an index."""

    def __init__(self, root: str, source: str, shard_bytes: int = DEFAULT_SHARD_BYTES) -> None:
        self.root = root
        self.source = source
        self.shard_bytes = shard_bytes
        os.makedirs(root, exist_ok=True)
        self._entries: Dict[str, List[int]] = {}
        self._shard_index = 0
        self._bytes_in_shard = 0
        self._handle = None

    def add(self, key: str, plddt, distance, pae) -> None:
        """Store one chain; inputs are floats with NaN where missing."""
        if key in self._entries:
            raise KeyError(f"{key} is already in this store")
        q_plddt, q_distance, q_pae = quantise(plddt, distance, pae)
        length = q_plddt.shape[0]
        if q_distance.shape != (length, length) or q_pae.shape != (length, length):
            raise ValueError(f"{key}: maps do not match {length} residues")
        size = length + 2 * length * length
        if self._bytes_in_shard and self._bytes_in_shard + size > self.shard_bytes:
            self._handle.close()
            self._handle = None
            self._shard_index += 1
            self._bytes_in_shard = 0
        if self._handle is None:
            path = os.path.join(self.root, SHARD_TEMPLATE.format(self._shard_index))
            self._handle = open(path, "wb")
        for part in (q_plddt, q_distance, q_pae):
            self._handle.write(part.tobytes(order="C"))
        self._entries[key] = [self._shard_index, self._bytes_in_shard, length]
        self._bytes_in_shard += size

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        payload = {"meta": {"source": self.source, "distance_scale": DISTANCE_SCALE,
                            "pae_scale": PAE_SCALE, "missing": MISSING},
                   "entries": self._entries}
        with open(os.path.join(self.root, INDEX_NAME), "wt", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def __enter__(self) -> "StructureWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._entries)


class StructureStore:
    """Read-only view over a store written by `StructureWriter`."""

    def __init__(self, root: str) -> None:
        self.root = root
        with open(os.path.join(root, INDEX_NAME), "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.meta = payload["meta"]
        self._entries: Dict[str, List[int]] = payload["entries"]
        self._maps: Dict[int, object] = {}

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def keys(self) -> Iterable[str]:
        return self._entries.keys()

    def get(self, key: str) -> Tuple[object, object, object]:
        """One chain's uint8 ``(plddt (L,), distance (L, L), pae (L, L))``."""
        import numpy as np

        shard, offset, length = self._entries[key]
        if shard not in self._maps:
            path = os.path.join(self.root, SHARD_TEMPLATE.format(shard))
            self._maps[shard] = np.memmap(path, dtype=np.uint8, mode="r")
        data = self._maps[shard]
        square = length * length
        plddt = np.asarray(data[offset : offset + length])
        distance = np.asarray(data[offset + length : offset + length + square]).reshape(length, length)
        pae = np.asarray(data[offset + length + square : offset + length + 2 * square]).reshape(length, length)
        return plddt, distance, pae


def pad_structures(stores: Sequence[object], examples: Sequence[object], longest: int):
    """Padded uint8 ``(plddt (B, L), distance (B, L, L), pae (B, L, L))`` numpy arrays.

    Each chain is looked up in the first store that holds it; padding and
    chains without structure are `MISSING` throughout.
    """
    import numpy as np

    batch = len(examples)
    plddt = np.full((batch, longest), MISSING, dtype=np.uint8)
    distance = np.full((batch, longest, longest), MISSING, dtype=np.uint8)
    pae = np.full((batch, longest, longest), MISSING, dtype=np.uint8)
    for row, example in enumerate(examples):
        for store in stores:
            if example.chain_id in store:
                p, d, e = store.get(example.chain_id)
                n = min(example.length, p.shape[0], longest)
                plddt[row, :n] = p[:n]
                distance[row, :n, :n] = d[:n, :n]
                pae[row, :n, :n] = e[:n, :n]
                break
    return plddt, distance, pae


def missing_structure(mask):
    """All-missing uint8 structure tensors shaped like `mask`: the sequence-only input."""
    import torch

    batch, length = mask.shape[:2]
    plddt = torch.full((batch, length), MISSING, dtype=torch.uint8, device=mask.device)
    square = torch.full((batch, length, length), MISSING, dtype=torch.uint8, device=mask.device)
    return plddt, square, square


def drop_structures(structure, rate: float, generator=None):
    """Hide the whole structure of a random `rate` of the chains (training only).

    So the network keeps working, and keeps learning from the sequence, when a
    chain has no AlphaFold model.
    """
    import torch

    if rate <= 0:
        return structure
    plddt, distance, pae = structure
    drop = torch.rand(plddt.shape[0], device=plddt.device, generator=generator) < rate
    if not bool(drop.any()):
        return structure
    plddt = plddt.masked_fill(drop[:, None], MISSING)
    distance = distance.masked_fill(drop[:, None, None], MISSING)
    pae = pae.masked_fill(drop[:, None, None], MISSING)
    return plddt, distance, pae


def structure_inputs(structure, mask, split_validity: bool = False):
    """uint8 structure tensors -> (pair channels, residue features), both float32.

    Pair channels ``(B, PAIR_CHANNELS, L, L)``: radial basis encodings of the
    C-alpha distance and of the symmetrised PAE, then a validity channel; all
    zero where a pair has no structure. Residue features ``(B, L,
    RESIDUE_CHANNELS)``: pLDDT / 100, has-structure, insulation profiles of
    the contact map (distance < 8 A, softened) and of PAE closeness.

    With `split_validity` the two measurements are masked separately and the
    last two channels are their validities, so a chain with distances but no
    aligned error keeps its distance channels instead of losing its structure
    altogether. Without it the behaviour is exactly as the released T4.6
    checkpoint was trained: a pair counts only where both are present.
    """
    import torch

    plddt_q, distance_q, pae_q = structure
    mask = mask.float()
    with torch.autocast(device_type=mask.device.type, enabled=False):
        residue_valid = (plddt_q != MISSING).float() * mask
        both = residue_valid[:, :, None] * residue_valid[:, None, :]

        def symmetric(flag):
            flag = flag.float()
            return flag * flag.transpose(1, 2) * both

        distance_valid = symmetric(distance_q != MISSING)
        pae_valid = symmetric(pae_q != MISSING)
        pair_valid = distance_valid * pae_valid
        if not split_validity:
            distance_valid = pae_valid = pair_valid
        distance = distance_q.float() / DISTANCE_SCALE
        pae = pae_q.float() / PAE_SCALE
        pae = (pae + pae.transpose(1, 2)) / 2
        channels = [
            torch.exp(-((distance - c) / DISTANCE_WIDTH) ** 2) * distance_valid
            for c in DISTANCE_CENTRES
        ] + [
            torch.exp(-((pae - c) / PAE_WIDTH) ** 2) * pae_valid for c in PAE_CENTRES
        ]
        validity = [distance_valid, pae_valid] if split_validity else [distance_valid]
        pairs = torch.stack(channels + validity, dim=1)
        contacts = torch.sigmoid(8.0 - distance) * distance_valid
        closeness = torch.exp(-pae / 4.0) * pae_valid
        residues = torch.cat([
            (plddt_q.float() / 100.0 * residue_valid)[..., None],
            residue_valid[..., None],
            insulation_features(contacts, mask),
            insulation_features(closeness, mask),
        ], dim=-1)
    return pairs, residues * mask[..., None]


def insulation_features(maps, mask, windows: Sequence[int] = INSULATION_WINDOWS):
    """Per-residue insulation profile of a pair map, ``(batch, length, 2 * len(windows))``.

    A dip in the density of pairs crossing a position is the classic
    boundary signal (it is how chromatin domains are called from Hi-C maps).

    For a window `w` and residue `i` (0-based), the crossing feature is the
    mean map value between residues ``[i-w, i)`` and ``[i, i+w)``,
    i.e. across the gap just before `i`; the local feature is the mean over the
    square ``[i-w, i+w)``. Windows are clipped at the chain's ends and the
    means taken over what remains, so a chain's ends are not read as
    boundaries merely for running out of residues. Padding is zero.
    """
    import torch

    batch, length, _ = maps.shape
    mask = mask.float()
    with torch.autocast(device_type=maps.device.type, enabled=False):
        values = maps.float() * (mask[:, :, None] * mask[:, None, :])
        prefix = torch.zeros(batch, length + 1, length + 1, device=maps.device)
        prefix[:, 1:, 1:] = values.cumsum(1).cumsum(2)
        flat = prefix.reshape(batch, -1)
        width = length + 1
        lengths = mask.sum(1).long()[:, None]
        position = torch.arange(length, device=maps.device)[None, :].expand(batch, length)

        def box(a0, a1, b0, b1):
            def at(a, b):
                return flat.gather(1, a * width + b)
            return at(a1, b1) - at(a0, b1) - at(a1, b0) + at(a0, b0)

        features = []
        for w in windows:
            start = (position - w).clamp(min=0)
            stop = torch.maximum(torch.minimum(position + w, lengths), position)
            cross_area = ((position - start) * (stop - position)).clamp(min=1)
            features.append(box(start, position, position, stop) / cross_area)
            local_area = ((stop - start) ** 2).clamp(min=1)
            features.append(box(start, stop, start, stop) / local_area)
        out = torch.stack(features, dim=-1)
    return out * mask[..., None]
