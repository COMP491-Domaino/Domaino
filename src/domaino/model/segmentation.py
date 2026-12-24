"""Domain-segmentation network.

The network reads frozen ESM-2 residue vectors, and optionally the AlphaFold
model of the chain (see `structure`), and emits two things:

residue logits, ``(batch, length, 3)``
    Whether each residue is linker, inside a domain, or at a domain boundary.

pair logits, ``(batch, length, length)``
    Whether two residues belong to the same domain.

Why both
--------
Boundary prediction alone cannot express a **discontinuous** domain, whose
residues sit in separated stretches of the sequence, and a residue-level
predictor over-segments because nothing tells it which side of a cut belongs
with which. A same-domain relation fixes both problems at once, and it is
invariant to how domains are numbered, so the network never has to learn
CATH's arbitrary ordering. The decoder (`decode`) turns the two outputs into
domains.

Architecture
------------
1. A dilated convolutional trunk over the residue vectors (`trunk`): cost
   linear in length, 126 residues of context on each side.
2. Self-attention layers, so every residue can read every other one -- e.g.
   the two segments of a domain split by a long insert. Each head has a
   learned bias per sequence-separation bucket and, with AlphaFold input, a
   learned bias from the structure's pair channels.
3. A low-rank pair head: two ``(length, rank)`` projections whose product
   gives the same-domain matrix, never a ``(length, length, channels)``
   tensor, so long chains stay affordable. Training scores sampled pairs only.
4. With AlphaFold input, a 2D convolutional branch over the structure's pair
   channels adds to the same-domain logits, and per-residue structure
   features are added to the trunk's output.

Every structure path starts at zero, so a fresh network reads exactly what it
reads without structure, and a chain without an AlphaFold model -- or a
sequence-only run -- is read as all-missing structure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .decode import BOUNDARY, DOMAIN, LINKER, RESIDUE_CLASSES
from .structure import RESIDUE_CHANNELS, missing_structure, pair_channels, structure_inputs
from .trunk import TrunkConfig, build_trunk

# Distance buckets for the pair head's relative-position bias. Sequence
# separation is a strong prior -- nearby residues usually share a domain -- so
# the head is given it explicitly rather than having to rediscover it.
DISTANCE_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


@dataclass
class SegmentationConfig:
    """Shape and capacity of the segmentation network."""

    input_dim: int = 1280
    hidden_dim: int = 256
    # Dilations of the residual convolution stack. Doubling dilations give a
    # receptive field of a few hundred residues with only a handful of layers.
    dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    kernel_size: int = 5
    dropout: float = 0.1
    # Rank of the factorised pair head.
    pair_rank: int = 64
    # Cap on sampled pairs per chain during training.
    max_pairs_per_chain: int = 40000
    # Self-attention layers after the convolutional trunk (0: none).
    attention_layers: int = 0
    attention_heads: int = 8
    # AlphaFold structure input (see `structure`): per-residue features before
    # the attention layers and, with `structure_attention_bias`, a per-head
    # attention bias from the pair channels.
    structure_inputs: bool = False
    structure_attention_bias: bool = True
    # Channels of the 2D branch over the structure's pair channels; 0: none.
    structure_channels: int = 0
    # Width of the trunk-feature projections the 2D branch reads per pair.
    structure_projection: int = 16
    # One residual block (two dilated 3x3 convolutions) per dilation.
    structure_dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    # Recompute the 2D blocks in the backward pass instead of storing them.
    structure_checkpoint: bool = True
    # Mask the distance and aligned-error channels separately, so a chain whose
    # PAE was never downloaded keeps its geometry. Off reproduces the released
    # T4.6 checkpoint, which has 12 pair channels rather than 13.
    structure_pae_optional: bool = False

    @property
    def uses_structure(self) -> bool:
        return self.structure_inputs

    def trunk_config(self) -> TrunkConfig:
        """The residue trunk, which the query architecture shares.

        Both candidates read their input through the same trunk, so comparing
        them compares the heads and nothing else.
        """
        return TrunkConfig(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            dilations=self.dilations,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
        )

    def __post_init__(self) -> None:
        if self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to keep length unchanged")
        if self.pair_rank < 1:
            raise ValueError("pair_rank must be positive")
        if self.attention_layers < 0:
            raise ValueError("attention_layers must be 0 (off) or positive")
        if self.attention_layers and self.hidden_dim % self.attention_heads:
            raise ValueError("hidden_dim must divide evenly across attention_heads")
        if self.structure_channels < 0:
            raise ValueError("structure_channels must be 0 (off) or positive")
        if self.structure_channels and not self.structure_inputs:
            raise ValueError("structure_channels needs structure_inputs")
        self.dilations = tuple(self.dilations)
        self.structure_dilations = tuple(self.structure_dilations)


# Fields renamed when the 2-D branch stopped being called the "contact" branch.
# Checkpoints trained before the rename -- the released T4.6 among them -- still
# carry the old names, and their values are the new fields' values unchanged.
LEGACY_NAMES = {
    "contact_projection": "structure_projection",
    "contact_dilations": "structure_dilations",
    "contact_checkpoint": "structure_checkpoint",
}

# Settings this network no longer has. The value listed is the one at which the
# setting did nothing; `None` means the setting never shaped this network at all
# (the esm_* block configured the encoder, which is built from EncoderConfig).
# A checkpoint that set one of these to anything else was trained with a network
# this code cannot build, and quietly dropping it would load different weights
# into a different model -- so that raises instead.
RETIRED_FIELDS = {
    "contact_insulation": False,
    "contact_channels": 0,
    "attention_pair_bias": False,
    "count_classes": 0,
    "esm_layers": None,
    "esm_finetune_top": None,
    "esm_num_layers": None,
    "esm_heads": None,
    "esm_checkpoint": None,
}


def config_from_state(state: Mapping[str, Any]) -> "SegmentationConfig":
    """The `SegmentationConfig` a saved `state["seg_config"]` describes.

    Constructing the dataclass directly from a checkpoint only works while the
    field names have not moved, which is why this exists: every loader went
    through `SegmentationConfig(**state["seg_config"])` and so stopped being
    able to read the released checkpoint the moment the contact/structure rename
    landed. Fields missing from an older checkpoint take the dataclass default,
    which for this rename is the same value the old field held.

    Nothing here weakens the check that matters: the weights are still loaded
    with a strict `load_state_dict`, so a config that builds the wrong shape
    fails loudly a moment later.
    """
    raw = dict(state["seg_config"])

    for old, new in LEGACY_NAMES.items():
        if old in raw:
            value = raw.pop(old)
            raw.setdefault(new, value)

    for name, inert in RETIRED_FIELDS.items():
        if name not in raw:
            continue
        value = raw.pop(name)
        if inert is not None and value != inert:
            raise ValueError(
                f"checkpoint sets {name}={value!r}, a setting this version of "
                f"the network no longer has; it was inert only at {inert!r}"
            )

    unknown = sorted(set(raw) - set(SegmentationConfig.__dataclass_fields__))
    if unknown:
        raise ValueError(f"checkpoint has unknown segmentation settings: {unknown}")
    return SegmentationConfig(**raw)


def bucket_distance(separation: int) -> int:
    """Index of the distance bucket a residue separation falls in."""
    for index, edge in enumerate(DISTANCE_BUCKETS):
        if separation <= edge:
            return index
    return len(DISTANCE_BUCKETS)


# -- targets ----------------------------------------------------------------


def residue_targets(
    length: int,
    domains: Sequence[Sequence[Tuple[int, int]]],
    boundary_width: int = 2,
) -> List[int]:
    """Per-residue class targets over {linker, domain, boundary}.

    A residue inside a domain is `DOMAIN`, one within `boundary_width` of a
    domain edge is `BOUNDARY`, and one in no domain at all is `LINKER`. The
    boundary class is a band rather than a single residue because asking a
    sequence-only model for the exact residue is stricter than the benchmark's
    own boundary-distance measure.
    """
    labels = [LINKER] * length
    for segments in domains:
        for start, end in segments:
            for position in range(max(1, start), min(length, end) + 1):
                labels[position - 1] = DOMAIN
    for segments in domains:
        for start, end in segments:
            for edge in (start, end):
                for position in range(edge - boundary_width, edge + boundary_width + 1):
                    if 1 <= position <= length and labels[position - 1] != LINKER:
                        labels[position - 1] = BOUNDARY
    return labels


def pair_targets(
    length: int, domains: Sequence[Sequence[Tuple[int, int]]]
):
    """Same-domain target matrix and the mask of pairs it is defined on.

    Returns ``(target, mask)``, both ``(length, length)``. A pair is supervised
    only when both residues belong to some domain: if either is linker, whether
    they are "in the same domain" has no answer, and training on it as a
    negative would teach the model that linkers repel everything.
    """
    import numpy as np

    owner = np.full(length, -1, dtype=np.int64)
    for index, segments in enumerate(domains):
        for start, end in segments:
            for position in range(max(1, start), min(length, end) + 1):
                owner[position - 1] = index

    assigned = owner >= 0
    mask = np.outer(assigned, assigned)
    target = (owner[:, None] == owner[None, :]) & mask
    return target.astype(np.float32), mask.astype(np.float32)


def sample_pairs(mask, limit: int, seed: int = 0):
    """Choose at most `limit` supervised pairs, uniformly at random.

    Scoring every pair of a long chain is what makes the pairwise design
    expensive, and most pairs are redundant, so sampling keeps the cost
    bounded. Uniform sampling inherits the class imbalance: same-domain pairs
    outnumber different-domain ones in every chain and are the only kind in a
    single-domain chain. `sample_pairs_balanced` corrects that.
    """
    import numpy as np

    mask = np.asarray(mask)
    rows, cols = np.nonzero(np.triu(mask, k=1))
    if len(rows) <= limit:
        return rows, cols
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(rows), size=limit, replace=False)
    return rows[chosen], cols[chosen]


def sample_pairs_balanced(target, mask, limit: int, seed: int = 0):
    """Choose at most `limit` supervised pairs, half of them different-domain.

    In a multidomain chain, different-domain pairs are the only evidence of
    where one domain stops and the next starts, yet uniform sampling gives them
    a share no larger than their count, and the model learns that residues
    usually belong together. Here up to half the budget goes to
    different-domain pairs and the rest to same-domain ones; a chain with too
    few of either fills the remainder from the other. A single-domain chain
    therefore still contributes its same-domain pairs.
    """
    import numpy as np

    target = np.asarray(target)
    rows, cols = np.nonzero(np.triu(np.asarray(mask), k=1))
    if len(rows) <= limit:
        return rows, cols
    same = target[rows, cols] > 0.5
    positive = np.flatnonzero(same)
    negative = np.flatnonzero(~same)
    rng = np.random.default_rng(seed)
    take_negative = min(len(negative), limit // 2)
    take_positive = min(len(positive), limit - take_negative)
    take_negative = min(len(negative), limit - take_positive)
    chosen = np.concatenate(
        [
            rng.choice(negative, size=take_negative, replace=False),
            rng.choice(positive, size=take_positive, replace=False),
        ]
    ).astype(np.int64)
    return rows[chosen], cols[chosen]


def discontinuity_pairs(domains, length: int, count: int, rng):
    """Up to `count` pairs that only discontinuous domains provide.

    Half are same-domain pairs whose residues sit in different segments of
    one discontinuous domain -- the long-range evidence that the segments
    belong together -- and half pair such a domain with a domain inserted
    between its segments, which must stay apart. Both are a small share of
    any chain's pairs, so neither uniform nor balanced sampling shows them
    to the model often. Returns 0-based ``(rows, cols)``; empty for a chain
    without a discontinuous domain.
    """
    import numpy as np

    owner = np.full(length, -1)
    for index, segments in enumerate(domains):
        for start, end in segments:
            owner[max(1, start) - 1 : min(length, end)] = index
    together, apart = [], []
    for index, segments in enumerate(domains):
        if len(segments) < 2:
            continue
        pieces = [np.arange(max(1, s) - 1, min(length, e)) for s, e in segments]
        pieces = [p for p in pieces if len(p)]
        for a in range(len(pieces)):
            for b in range(a + 1, len(pieces)):
                together.append((pieces[a], pieces[b]))
        span = np.arange(min(s for s, _ in segments) - 1, min(length, max(e for _, e in segments)))
        inserted = span[(owner[span] >= 0) & (owner[span] != index)]
        if len(inserted) and pieces:
            apart.append((np.concatenate(pieces), inserted))
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    if count <= 0 or not (together or apart):
        return empty
    # Half each; all of it to one kind when the chain has none of the other.
    take_together = (count // 2 if apart else count) if together else 0
    take_apart = count - take_together if apart else 0
    rows, cols = [], []
    for sources, take in ((together, take_together), (apart, take_apart)):
        if not take:
            continue
        picks = rng.integers(len(sources), size=take)
        for position, (left, right) in enumerate(sources):
            n = int((picks == position).sum())
            if n:
                rows.append(rng.choice(left, n))
                cols.append(rng.choice(right, n))
    if not rows:
        return empty
    return np.concatenate(rows).astype(np.int64), np.concatenate(cols).astype(np.int64)


def sample_pairs_structured(target, mask, domains, limit: int, seed: int = 0,
                            hard_fraction: float = 0.25):
    """Balanced sampling plus a reserved share for discontinuity pairs.

    `hard_fraction` of the budget goes to `discontinuity_pairs` and the rest
    to `sample_pairs_balanced`; a chain without a discontinuous domain gets
    plain balanced sampling with the whole budget.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    hard_rows, hard_cols = discontinuity_pairs(
        domains, len(target), int(limit * hard_fraction), rng
    )
    rows, cols = sample_pairs_balanced(target, mask, limit - len(hard_rows), seed=seed)
    return np.concatenate([rows, hard_rows]), np.concatenate([cols, hard_cols])


def pair_budget(
    length: int, pairs_per_chain: int, pairs_per_residue: int, max_pairs: int
) -> int:
    """Pairs to sample for a chain of this length.

    A flat budget gives a 1,000-residue, five-domain chain the same say as a
    100-residue single domain, although it holds a hundred times as many pairs
    and nearly all of the different-domain evidence. With `pairs_per_residue`
    set, the budget grows with length between `pairs_per_chain` and
    `max_pairs`; at 0 it stays flat, as in the T3.2 runs.
    """
    if pairs_per_residue <= 0:
        return pairs_per_chain
    return int(min(max_pairs, max(pairs_per_chain, pairs_per_residue * length)))


def residue_class_weights(examples_domains, boundary_width: int = 2, power: float = 0.5):
    """Loss weights for {linker, domain, boundary} from training frequencies.

    The boundary band is a few residues per domain edge, so an unweighted
    cross-entropy rarely needs to predict it with confidence, and its peaks
    stay below the decoder's threshold. Each class is weighted by its
    frequency to the power -`power` (0.5: square-root inverse frequency, a
    middle ground between none and full inverse frequency), normalised so the
    average weight per residue stays 1 and the loss scale does not change.
    """
    counts = [0, 0, 0]
    for length, domains in examples_domains:
        for label in residue_targets(length, domains, boundary_width):
            counts[label] += 1
    total = sum(counts)
    if total == 0:
        return [1.0, 1.0, 1.0]
    frequencies = [c / total for c in counts]
    # An absent class gets a finite weight it will never use; the scale is
    # taken over the classes that actually occur.
    raw = [max(f, 1e-6) ** -power for f in frequencies]
    scale = sum(f * w for f, w in zip(frequencies, raw))
    return [round(w / scale, 4) for w in raw]


# -- network ----------------------------------------------------------------


def build_network(config: Optional[SegmentationConfig] = None):
    """Construct the network. Imported lazily so torch is only needed here."""
    import torch
    from torch import nn

    config = config or SegmentationConfig()

    class PairHead(nn.Module):
        """Low-rank same-domain scorer with a relative-distance bias."""

        def __init__(self, channels: int, rank: int) -> None:
            super().__init__()
            self.left = nn.Linear(channels, rank)
            self.right = nn.Linear(channels, rank)
            self.scale = rank ** -0.5
            # One learned scalar per distance bucket, plus the overflow bucket.
            self.distance_bias = nn.Embedding(len(DISTANCE_BUCKETS) + 1, 1)
            nn.init.zeros_(self.distance_bias.weight)
            self.bias = nn.Parameter(torch.zeros(1))

        def _bucket_matrix(self, length: int, device):
            positions = torch.arange(length, device=device)
            separation = (positions[:, None] - positions[None, :]).abs()
            edges = torch.tensor(DISTANCE_BUCKETS, device=device)
            # bucketize gives the index of the first edge >= separation.
            return torch.bucketize(separation, edges, right=False)

        def forward(self, features):
            """Full ``(batch, length, length)`` logits."""
            a = self.left(features)
            b = self.right(features)
            logits = torch.matmul(a, b.transpose(1, 2)) * self.scale
            buckets = self._bucket_matrix(features.shape[1], features.device)
            logits = logits + self.distance_bias(buckets).squeeze(-1)
            # The relation is symmetric, so the output is symmetrised rather
            # than left to learn symmetry it can never need to break.
            return (logits + logits.transpose(1, 2)) / 2 + self.bias

        def score_pairs(self, features, rows, cols):
            """Logits for selected pairs only, without forming the matrix.

            Must agree exactly with `forward` on the pairs it covers, which is
            why it symmetrises the same way: a training signal computed under a
            different formula than inference uses would be a silent mismatch.
            """
            rows = torch.as_tensor(rows, device=features.device, dtype=torch.long)
            cols = torch.as_tensor(cols, device=features.device, dtype=torch.long)
            a = self.left(features)
            b = self.right(features)
            forward = (a[:, rows, :] * b[:, cols, :]).sum(-1)
            backward = (a[:, cols, :] * b[:, rows, :]).sum(-1)
            logits = (forward + backward) * 0.5 * self.scale
            separation = (rows - cols).abs()
            edges = torch.tensor(DISTANCE_BUCKETS, device=features.device)
            buckets = torch.bucketize(separation, edges, right=False)
            return logits + self.distance_bias(buckets).squeeze(-1) + self.bias

    class ChannelNorm(nn.Module):
        """Layer norm over channels at each pixel, so padding never mixes in."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))

        def forward(self, x):
            values = x.float()
            mean = values.mean(1, keepdim=True)
            var = values.var(1, keepdim=True, unbiased=False)
            values = (values - mean) * torch.rsqrt(var + 1e-5)
            values = values * self.weight[None, :, None, None] + self.bias[None, :, None, None]
            return values.to(x.dtype)

    class PairMapBlock(nn.Module):
        """Pre-activation residual block of two dilated 3x3 convolutions."""

        def __init__(self, channels: int, dilation: int, dropout: float) -> None:
            super().__init__()
            self.norm1 = ChannelNorm(channels)
            self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
            self.norm2 = ChannelNorm(channels)
            self.conv2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
            self.activation = nn.GELU()
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, square_mask):
            m = square_mask.to(x.dtype)
            y = self.conv1(self.activation(self.norm1(x)) * m)
            y = self.conv2(self.activation(self.norm2(y)) * m)
            return (x + self.dropout(y)) * m

    class PairMapBranch(nn.Module):
        """Same-domain evidence read off the AlphaFold pair maps.

        Each pixel (i, j) starts from the structure's pair channels (distance
        and PAE encodings), an embedding of the separation |i - j|, and
        projections of residue i's and j's trunk features, so the convolutions
        see the maps' block structure and what the sequence says about both
        residues. The output is a logit added to the low-rank pair head's. It
        is zero-initialised, so a fresh branch leaves the network exactly as
        it was without one and has to earn its say.

        This is the one place a full ``(length, length, channels)`` tensor is
        formed, which the low-rank head was designed to avoid; batches are
        therefore capped in pixels as well as tokens (`max_pair_pixels`), and
        the blocks are recomputed in the backward pass.
        """

        def __init__(self, in_maps: int, channels: int) -> None:
            super().__init__()
            projection = config.structure_projection
            self.left = nn.Linear(config.hidden_dim, projection)
            self.right = nn.Linear(config.hidden_dim, projection)
            self.distance = nn.Embedding(len(DISTANCE_BUCKETS) + 1, 8)
            self.input = nn.Conv2d(in_maps + projection + 8, channels, 1)
            self.blocks = nn.ModuleList(
                PairMapBlock(channels, d, config.dropout) for d in config.structure_dilations
            )
            self.output = nn.Conv2d(channels, 1, 1)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

        def forward(self, features, maps, mask):
            """`maps` is ``(batch, in_maps, length, length)``."""
            from torch.utils.checkpoint import checkpoint

            batch, length, _ = features.shape
            square = (mask[:, :, None] * mask[:, None, :]).unsqueeze(1)
            left = self.left(features).transpose(1, 2)
            right = self.right(features).transpose(1, 2)
            dtype = left.dtype
            outer = left[:, :, :, None] + right[:, :, None, :]
            positions = torch.arange(length, device=features.device)
            separation = (positions[:, None] - positions[None, :]).abs()
            buckets = torch.bucketize(
                separation, torch.tensor(DISTANCE_BUCKETS, device=features.device)
            )
            distance = self.distance(buckets).permute(2, 0, 1).unsqueeze(0).to(dtype)
            x = torch.cat([maps.to(dtype), outer, distance.expand(batch, -1, -1, -1)], dim=1)
            x = self.input(x) * square.to(x.dtype)
            for block in self.blocks:
                if config.structure_checkpoint and self.training and torch.is_grad_enabled():
                    x = checkpoint(block, x, square, use_reentrant=False)
                else:
                    x = block(x, square)
            logits = self.output(x)[:, 0]
            logits = (logits + logits.transpose(1, 2)) / 2
            return logits * square[:, 0].to(logits.dtype)

    class AttentionLayer(nn.Module):
        """Pre-norm transformer layer with a learned relative-position bias.

        The bias is one scalar per head and per `DISTANCE_BUCKETS` bucket of
        |i - j|, zero at first, so attention starts position-blind (the
        convolutional features already encode local order) and learns how much
        sequence separation should matter. With `structure_maps`, each head
        also adds a learned weighted sum of the structure's pair channels,
        likewise zero at first.
        """

        def __init__(self, channels: int, heads: int, dropout: float,
                     structure_maps: int = 0) -> None:
            super().__init__()
            self.heads = heads
            self.structure_weight = (
                nn.Parameter(torch.zeros(heads, structure_maps)) if structure_maps else None
            )
            self.norm1 = nn.LayerNorm(channels)
            self.qkv = nn.Linear(channels, 3 * channels)
            self.out = nn.Linear(channels, channels)
            self.position_bias = nn.Embedding(len(DISTANCE_BUCKETS) + 1, heads)
            nn.init.zeros_(self.position_bias.weight)
            self.norm2 = nn.LayerNorm(channels)
            self.feed_forward = nn.Sequential(
                nn.Linear(channels, 4 * channels), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(4 * channels, channels),
            )
            self.dropout = nn.Dropout(dropout)
            self.attention_dropout = dropout

        def forward(self, x, mask, structure_pairs=None):
            from torch.nn import functional as F

            batch, length, channels = x.shape
            q, k, v = (
                self.qkv(self.norm1(x))
                .view(batch, length, 3, self.heads, channels // self.heads)
                .permute(2, 0, 3, 1, 4)
            )
            positions = torch.arange(length, device=x.device)
            buckets = torch.bucketize(
                (positions[:, None] - positions[None, :]).abs(),
                torch.tensor(DISTANCE_BUCKETS, device=x.device),
            )
            bias = self.position_bias(buckets).permute(2, 0, 1).unsqueeze(0).to(q.dtype)
            if structure_pairs is not None and self.structure_weight is not None:
                bias = bias + torch.einsum(
                    "bcij,hc->bhij", structure_pairs.to(q.dtype), self.structure_weight.to(q.dtype)
                )
            # Padded keys are never attended to; padded queries are zeroed below.
            keys = (mask > 0)[:, None, None, :]
            attn_mask = bias.masked_fill(~keys, float("-inf"))
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
            )
            x = x + self.dropout(self.out(y.transpose(1, 2).reshape(batch, length, channels)))
            x = x + self.dropout(self.feed_forward(self.norm2(x)))
            return x * mask.unsqueeze(-1).to(x.dtype)

    class SegmentationNetwork(nn.Module):
        """Residue classes and pairwise same-domain relations from embeddings."""

        def __init__(self) -> None:
            super().__init__()
            self.config = config
            # Shared with the query architecture, so a comparison between the
            # two is a comparison of their heads.
            self.residue_trunk = build_trunk(config.trunk_config())
            self.residue_head = nn.Linear(config.hidden_dim, len(RESIDUE_CLASSES))
            self.pair_head = PairHead(config.hidden_dim, config.pair_rank)
            structure_maps = (
                pair_channels(config.structure_pae_optional)
                if config.structure_inputs and config.structure_attention_bias else 0
            )
            self.attention = nn.ModuleList(
                AttentionLayer(config.hidden_dim, config.attention_heads, config.dropout,
                               structure_maps=structure_maps)
                for _ in range(config.attention_layers)
            )
            self.structure_residue = None
            self.structure_branch = None
            if config.structure_inputs:
                self.structure_residue = nn.Linear(RESIDUE_CHANNELS, config.hidden_dim)
                nn.init.zeros_(self.structure_residue.weight)
                nn.init.zeros_(self.structure_residue.bias)
                if config.structure_channels:
                    self.structure_branch = PairMapBranch(
                        pair_channels(config.structure_pae_optional), config.structure_channels)

        @property
        def uses_structure(self) -> bool:
            return config.uses_structure

        @property
        def receptive_field(self) -> int:
            """How many residues the convolutional trunk lets influence one output."""
            return self.residue_trunk.receptive_field

        def trunk(self, embeddings, mask, structure=None):
            """Residue features. `structure` is the ``(pair channels, residue
            features)`` pair returned by `structure_inputs`."""
            features = self.residue_trunk(embeddings, mask)
            pair_maps = None
            if structure is not None:
                pair_maps, residue_features = structure
                features = features + self.structure_residue(residue_features.to(features.dtype)) \
                    * mask.unsqueeze(-1).to(features.dtype)
            for layer in self.attention:
                features = layer(features, mask, structure_pairs=pair_maps)
            return features

        def forward(self, embeddings, mask=None, pairs=None, structure=None):
            """Run the network.

            `embeddings` is ``(batch, length, input_dim)`` and `mask` marks real
            residues. Passing `pairs` as ``(rows, cols)`` scores just those
            pairs, which is how training avoids the full matrix; otherwise the
            full matrix is returned, which is what inference wants.
            `structure` is the uint8 ``(plddt, distance, pae)`` triple of
            `structure.pad_structures`; None reads as no structure.
            """
            if mask is None:
                mask = torch.ones(
                    embeddings.shape[:2],
                    dtype=embeddings.dtype,
                    device=embeddings.device,
                )
            structure_features = None
            if config.uses_structure:
                if structure is None:
                    structure = missing_structure(mask)
                structure_features = structure_inputs(
                    structure, mask, split_validity=self.config.structure_pae_optional)
            features = self.trunk(embeddings, mask, structure=structure_features)
            out: Dict[str, object] = {
                "residue_logits": self.residue_head(features),
                "features": features,
            }
            if self.structure_branch is not None:
                out["pair_structure_logits"] = self.structure_branch(
                    features, structure_features[0], mask
                )
            if pairs is None:
                out["pair_logits"] = self.pair_head(features)
                if "pair_structure_logits" in out:
                    out["pair_logits"] = out["pair_logits"] + out["pair_structure_logits"]
            else:
                rows, cols = pairs
                out["pair_logits"] = self.pair_head.score_pairs(features, rows, cols)
                if "pair_structure_logits" in out:
                    rows_t = torch.as_tensor(rows, device=features.device, dtype=torch.long)
                    cols_t = torch.as_tensor(cols, device=features.device, dtype=torch.long)
                    out["pair_logits"] = (
                        out["pair_logits"] + out["pair_structure_logits"][:, rows_t, cols_t]
                    )
            return out

        def pair_matrix(self, out, row: int, length: int):
            """Full ``(length, length)`` pair logits of one chain of a batch.

            Every caller that decodes goes through here, so the low-rank head
            and the structure branch are always combined the same way.
            """
            logits = self.pair_head(out["features"][row : row + 1, :length])[0]
            if "pair_structure_logits" in out:
                logits = logits + out["pair_structure_logits"][row, :length, :length]
            return logits

        def score_pair_set(self, out, row: int, rows, cols):
            """Logits of selected pairs of one chain; agrees with `pair_matrix`."""
            logits = self.pair_head.score_pairs(
                out["features"][row : row + 1], rows, cols
            ).reshape(-1)
            if "pair_structure_logits" in out:
                rows_t = torch.as_tensor(rows, device=logits.device, dtype=torch.long)
                cols_t = torch.as_tensor(cols, device=logits.device, dtype=torch.long)
                logits = logits + out["pair_structure_logits"][row, rows_t, cols_t]
            return logits

    return SegmentationNetwork()


def segmentation_loss(
    residue_logits,
    residue_target,
    pair_logits,
    pair_target,
    mask=None,
    pair_weight: float = 1.0,
    class_weights: Optional[Sequence[float]] = None,
):
    """Combined residue and pairwise loss.

    A plain starting point: cross-entropy over residue classes plus binary
    cross-entropy over the supervised pairs. Task T2.6 replaces this with the
    source-aware version that also masks losses per data source, so nothing
    here depends on which source a record came from.
    """
    import torch
    from torch.nn import functional as F

    residue_logits = residue_logits.reshape(-1, len(RESIDUE_CLASSES))
    flat_target = residue_target.reshape(-1)
    weights = (
        torch.tensor(class_weights, dtype=residue_logits.dtype, device=residue_logits.device)
        if class_weights is not None
        else None
    )
    if mask is not None:
        keep = mask.reshape(-1) > 0
        residue_logits = residue_logits[keep]
        flat_target = flat_target[keep]
    residue_loss = F.cross_entropy(residue_logits, flat_target, weight=weights)

    pair_loss = F.binary_cross_entropy_with_logits(
        pair_logits.reshape(-1), pair_target.reshape(-1).to(pair_logits.dtype)
    )
    return {
        "loss": residue_loss + pair_weight * pair_loss,
        "residue_loss": residue_loss.detach(),
        "pair_loss": pair_loss.detach(),
    }
