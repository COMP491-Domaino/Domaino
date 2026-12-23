"""Train a complete Domaino model on CATH (task T3.2).

A complete model is one of the two candidate segmentation architectures plus
the hierarchical CATH classifier, so this trains the whole
sequence-to-domains-to-CATH path rather than segmentation alone.

Both architectures train through this one file on purpose: T3.2 requires them
trained "under the same conditions", and the surest way to mean that is for the
optimiser, schedule, batching, precision, early stopping and selection rule to
be literally the same code.

The classifier is trained on **ground-truth** segments. Early in training the
predicted domains are noise, and classifying noise teaches the classifier
nothing about CATH; evaluation then reports both modes, on true segments and on
predicted ones, which is how the proposal separates a segmentation error from a
classification error.

T2.7's memory controls live here and in `data.py`: length-based batching, pair
sampling, mixed precision and gradient accumulation.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .. import metrics
from ..model import classifier as clf
from ..model import decode as dec
from ..model import losses as loss_terms
from ..model import query_segmentation as qs
from ..model import segmentation as seg
from ..model.structure import drop_structures
from . import protocol
from .data import ChainExample, EmbeddingBatcher, epoch_examples, iter_epoch

ARCHITECTURES = ("pairwise", "query")


@dataclass
class TrainConfig:
    """Everything that defines a run. Hashed into the run id."""

    architecture: str = "pairwise"
    seed: int = protocol.SEEDS[0]
    epochs: int = protocol.MAX_EPOCHS
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    # Padded residues per batch. The budget, not a batch size, because chain
    # lengths span 1 to 4,128.
    max_tokens: int = 24000
    # Optimiser steps are taken every this many batches, which buys a larger
    # effective batch without the memory of one (T2.7).
    accumulate_steps: int = 4
    # Supervised residue pairs sampled per chain (T2.7). Set explicitly rather
    # than derived from the batch, or a large batch silently starves the pair
    # head of signal.
    pairs_per_chain: int = 4000
    mixed_precision: bool = True
    grad_clip: float = 1.0
    dropout: float = 0.1
    hidden_dim: int = 256
    # Weight of the classification loss against the segmentation loss.
    classifier_weight: float = 1.0
    train_classifier: bool = True
    # T2.6: use the source-aware composite loss (separate residue-assignment,
    # boundary, pairwise-grouping and CATH terms, each masked by what the
    # record's source can actually supervise) instead of the single
    # combined loss of T2.3. Off by default so the T3.2 runs already in the
    # registry stay reproducible from their stored config; T3.3's Pfam and TED
    # arms require it, since those sources cannot be used safely without it.
    source_aware: bool = False
    # ESM-2 fine-tuning. Off by default: every result so far reads the frozen
    # T2.2 cache, and the proposal plans frozen first. Turning it on puts the
    # 651M-parameter encoder in the graph, which changes the cost of an epoch
    # by two orders of magnitude -- see scripts/calibrate_finetune.py.
    finetune_encoder: bool = False
    # Transformer layers to train, from the top. 0 means all 33.
    finetune_layers: int = 0
    # The encoder gets a smaller step than the freshly initialised heads: at a
    # shared 1e-3 the pretrained weights are destroyed in the first epoch.
    encoder_learning_rate: float = 1e-5
    gradient_checkpointing: bool = True
    encoder_max_tokens: int = 8192
    # Which encoder, and where its weights are cached. Only consulted when
    # fine-tuning; the frozen path takes both from the representation config
    # that built the cache.
    encoder_name: str = "esm2_t33_650M_UR50D"
    torch_home: Optional[str] = None
    # Relative weight of the two residue terms when source_aware is on.
    assignment_weight: float = 1.0
    boundary_weight: float = 0.5
    pairwise_weight: float = 1.0
    boundary_width: int = 2
    # Caps for a smoke run; None means the whole split.
    train_limit: Optional[int] = None
    val_limit: Optional[int] = None
    label_min_h_support: int = 10
    loss_weighting: str = "balanced"

    # -- T3.4 training-signal fixes. Every default reproduces the T3.2 runs,
    # and `as_dict` leaves defaults out, so the run ids of existing configs do
    # not change.
    # "balanced" gives up to half of each chain's pair budget to
    # different-domain pairs instead of sampling uniformly.
    pair_sampling: str = "uniform"
    # Pair budget grows with chain length when set (see seg.pair_budget).
    pairs_per_residue: int = 0
    max_pairs_per_chain: int = 40000
    # "sqrt_inverse" weights the residue classes by square-root inverse
    # frequency, so the rare boundary band is learnt with confidence.
    residue_class_weighting: str = "none"
    # Train on one chain per distinct sequence.
    unique_sequences: bool = False
    # Visit multidomain chains this many times as often as single-domain ones.
    multidomain_weight: float = 1.0
    # Chains per epoch, drawn by weight; None means one weighted pass.
    epoch_size: Optional[int] = None
    # DecoderConfig fields for validation decoding; empty means the defaults.
    decoder: Dict[str, Any] = field(default_factory=dict)

    # -- Run limits. The defaults are T3.1's protocol caps; None lifts a cap,
    # so a run trains until early stopping says it has converged.
    epoch_cap: Optional[int] = protocol.MAX_EPOCHS
    max_run_hours: Optional[float] = protocol.MAX_RUN_HOURS
    early_stopping_patience: int = protocol.EARLY_STOPPING_PATIENCE
    # "plateau" halves the learning rate (by `lr_factor`) after `lr_patience`
    # epochs without a validation improvement, down to `min_learning_rate`;
    # "constant" is the T3.2 behaviour.
    lr_schedule: str = "constant"
    lr_factor: float = 0.5
    lr_patience: int = 2
    min_learning_rate: float = 1e-5
    # "cosine" (above) decays from learning_rate to min_learning_rate over
    # `epochs` epochs along a half cosine, smoothly and without waiting for a
    # noisy validation curve to stall.
    # Exponential moving average of the weights, evaluated and checkpointed in
    # place of the raw weights; None turns it off. Averaging over the last
    # ~1/(1-decay) steps damps step-to-step noise and usually generalises
    # better than any single step's weights.
    ema_decay: Optional[float] = None

    # Cap on sum(length^2) per batch when the run forms 2D maps (AlphaFold
    # structure input), which bounds their memory.
    max_pair_pixels: int = 8_000_000

    # -- Pretraining. A checkpoint whose segmentation network initialises
    # this run's (fine-tuning after TED pretraining); None trains from scratch.
    init_checkpoint: Optional[str] = None

    # -- Discontinuous domains and long-range context.
    # A chain with a discontinuous domain is drawn this many times as often
    # as a single-domain chain (when larger than multidomain_weight).
    discontinuous_weight: float = 1.0
    # pair_sampling "structured": this share of each chain's pair budget goes
    # to cross-segment and domain-vs-insert pairs (seg.discontinuity_pairs).
    hard_pair_fraction: float = 0.25
    # Self-attention layers after the convolutional trunk; 0 is none.
    attention_layers: int = 0
    attention_heads: int = 8

    # -- AlphaFold structure (see model/structure.py). On, the run reads
    # a structure store beside each embedding cache; a chain with no AlphaFold
    # model is read as all-missing. `structure_dropout` hides the whole
    # structure of that fraction of training chains, so the network stays
    # good on sequences without a model.
    structure_inputs: bool = False
    structure_channels: int = 32
    structure_attention_bias: bool = True
    structure_dropout: float = 0.15
    # Keep a chain's distances when its aligned error is missing (13 pair
    # channels instead of 12); needed to pretrain on the bulk AlphaFold
    # archives, which ship models without PAE.
    structure_pae_optional: bool = False

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"unknown architecture: {self.architecture}")
        if self.accumulate_steps < 1:
            raise ValueError("accumulate_steps must be at least 1")
        if self.epoch_cap is not None and self.epochs > self.epoch_cap:
            raise ValueError(
                f"epochs {self.epochs} exceeds the epoch cap {self.epoch_cap}"
            )
        if self.lr_schedule not in ("constant", "plateau", "cosine"):
            raise ValueError(f"unknown lr_schedule: {self.lr_schedule}")
        if self.ema_decay is not None and not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay must be between 0 and 1")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be at least 1")
        if self.pair_sampling not in ("uniform", "balanced", "structured"):
            raise ValueError(f"unknown pair_sampling: {self.pair_sampling}")
        if self.residue_class_weighting not in ("none", "sqrt_inverse"):
            raise ValueError(
                f"unknown residue_class_weighting: {self.residue_class_weighting}"
            )
        if self.multidomain_weight <= 0 or self.discontinuous_weight <= 0:
            raise ValueError("chain weights must be positive")
        if not 0.0 <= self.hard_pair_fraction < 1.0:
            raise ValueError("hard_pair_fraction must be in [0, 1)")
        if self.structure_inputs and (self.finetune_encoder or self.architecture != "pairwise"):
            raise ValueError("structure inputs need the pairwise architecture on cached embeddings")
        if not 0.0 <= self.structure_dropout < 1.0:
            raise ValueError("structure_dropout must be in [0, 1)")
        self.decoder_config()  # fail now, not after an epoch, on a bad decoder

    def decoder_config(self) -> dec.DecoderConfig:
        return dec.DecoderConfig(**dict(self.decoder or {}))

    def pixel_budget(self) -> Optional[int]:
        """The per-batch sum(length^2) cap, when the run forms 2D maps."""
        return self.max_pair_pixels if self.structure_inputs else None

    def as_dict(self) -> Dict[str, Any]:
        values = asdict(self)
        # Fields added after T3.2 are omitted at their defaults, so a T3.2
        # config hashes to the same run id it always had.
        for name, default in _LATER_DEFAULTS.items():
            if values.get(name) == default:
                values.pop(name, None)
        return values

    def loss_weights(self) -> loss_terms.LossWeights:
        return loss_terms.LossWeights(
            assignment=self.assignment_weight,
            boundary=self.boundary_weight,
            pairwise=self.pairwise_weight,
        )


_LATER_DEFAULTS: Dict[str, Any] = {
    "pair_sampling": "uniform",
    "pairs_per_residue": 0,
    "max_pairs_per_chain": 40000,
    "residue_class_weighting": "none",
    "unique_sequences": False,
    "multidomain_weight": 1.0,
    "epoch_size": None,
    "decoder": {},
    "epoch_cap": protocol.MAX_EPOCHS,
    "max_run_hours": protocol.MAX_RUN_HOURS,
    "early_stopping_patience": protocol.EARLY_STOPPING_PATIENCE,
    "lr_schedule": "constant",
    "lr_factor": 0.5,
    "lr_patience": 2,
    "min_learning_rate": 1e-5,
    "ema_decay": None,
    "max_pair_pixels": 8_000_000,
    "init_checkpoint": None,
    "discontinuous_weight": 1.0,
    "hard_pair_fraction": 0.25,
    "attention_layers": 0,
    "attention_heads": 8,
    "structure_inputs": False,
    "structure_channels": 32,
    "structure_attention_bias": True,
    "structure_dropout": 0.15,
    "structure_pae_optional": False,
}


def load_pretrained(model: "CompleteModel", path: str) -> Dict[str, Any]:
    """Initialise `model`'s segmentation network from a pretraining checkpoint.

    The network must match exactly -- same widths, same attention -- so a
    mismatch fails loudly instead of silently training from scratch. The one
    exception is AlphaFold structure input: a sequence-only pretraining
    initialises a structure network, whose structure paths start at zero. The
    classifier is not copied: its outputs index the pretraining set's label
    vocabulary (TED's superfamilies), which is not the fine-tuning set's, and
    copying tensors that merely share a shape would assign wrong labels. It
    trains from its fresh initialisation on the pretrained trunk's features.
    """
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["state"]
    if state.get("architecture") != model.architecture:
        raise ValueError(
            f"{path} holds a {state.get('architecture')} network, this run is {model.architecture}"
        )
    missing, unexpected = model.segmentation.load_state_dict(state["segmentation"], strict=False)
    fresh = [k for k in missing
             if not k.startswith("structure_") and not k.endswith(".structure_weight")]
    if fresh or unexpected:
        raise ValueError(f"{path} does not match this network: missing {fresh}, unexpected {list(unexpected)}")
    return {"checkpoint": path, "run_id": payload.get("run_id"),
            "epoch": payload.get("epoch"), "classifier": "fresh",
            "fresh_heads": sorted({k.split(".")[0] for k in missing})}


class ParameterEMA:
    """Exponential moving average of a set of parameters.

    `swap` exchanges the averaged and the live values in place, so the same
    model object can be evaluated and checkpointed with the average and then
    swapped back to keep training on the live weights.
    """

    def __init__(self, parameters, decay: float) -> None:
        self.parameters = list(parameters)
        self.decay = decay
        self.shadow = [p.detach().clone() for p in self.parameters]

    def update(self) -> None:
        import torch

        with torch.no_grad():
            for shadow, live in zip(self.shadow, self.parameters):
                shadow.mul_(self.decay).add_(live.detach(), alpha=1.0 - self.decay)

    def swap(self) -> None:
        import torch

        with torch.no_grad():
            for shadow, live in zip(self.shadow, self.parameters):
                held = live.detach().clone()
                live.copy_(shadow)
                shadow.copy_(held)


class CompleteModel:
    """Segmentation architecture plus the hierarchical CATH classifier.

    A thin holder rather than an `nn.Module` subclass, so each half keeps its
    own construction path and the two architectures stay interchangeable.
    """

    def __init__(
        self,
        config: TrainConfig,
        input_dim: int,
        hierarchy: Optional[clf.CathHierarchy],
        device,
    ) -> None:
        import torch

        self.config = config
        self.device = device
        self.architecture = config.architecture

        # The encoder is part of the model only when it is being trained; the
        # frozen path gets its features from the T2.2 cache instead.
        self.encoder = None
        if config.finetune_encoder:
            from ..model import finetune as ft

            self.encoder = ft.build_trainable_encoder(
                ft.FinetuneConfig(
                    model_name=config.encoder_name,
                    trainable_layers=config.finetune_layers,
                    gradient_checkpointing=config.gradient_checkpointing,
                    max_tokens_per_forward=config.encoder_max_tokens,
                    torch_home=config.torch_home,
                )
            ).to(device)

        if config.architecture == "pairwise":
            self.seg_config = seg.SegmentationConfig(
                input_dim=input_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
                attention_layers=config.attention_layers,
                attention_heads=config.attention_heads,
                structure_inputs=config.structure_inputs,
                structure_channels=config.structure_channels if config.structure_inputs else 0,
                structure_attention_bias=config.structure_attention_bias,
                structure_pae_optional=config.structure_pae_optional,
            )
            self.segmentation = seg.build_network(self.seg_config).to(device)
        else:
            self.seg_config = qs.QuerySegmentationConfig(
                input_dim=input_dim,
                hidden_dim=config.hidden_dim,
                dropout=config.dropout,
            )
            self.segmentation = qs.build_query_network(self.seg_config).to(device)

        self.classifier = None
        self.hierarchy = hierarchy
        if config.train_classifier and hierarchy is not None:
            self.clf_config = clf.ClassifierConfig(
                domain_dim=config.hidden_dim,
                dropout=config.dropout,
                min_h_support=config.label_min_h_support,
                loss_weighting=config.loss_weighting,
            )
            self.classifier = clf.build_classifier(hierarchy, self.clf_config).to(
                device
            )

    def parameters(self):
        yield from self.head_parameters()
        yield from self.encoder_parameters()

    def head_parameters(self):
        yield from self.segmentation.parameters()
        if self.classifier is not None:
            yield from self.classifier.parameters()

    def encoder_parameters(self):
        if self.encoder is not None:
            yield from self.encoder.trainable_parameters()

    def encode(self, batch):
        """Features for a batch, from the encoder in the graph.

        Returns the same ``(features, mask, lengths)`` triple as
        `EmbeddingBatcher.build`, so nothing downstream has to know which
        path produced it.
        """
        if self.encoder is None:
            raise RuntimeError("this model has no encoder in its graph")
        missing = [e.chain_id for e in batch if not e.sequence]
        if missing:
            raise ValueError(
                "fine-tuning needs residue sequences; load examples with "
                f"with_sequences=True (missing for {missing[:3]})"
            )
        return self.encoder([e.sequence for e in batch], device=self.device)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def train(self) -> None:
        self.segmentation.train()
        if self.classifier is not None:
            self.classifier.train()
        if self.encoder is not None:
            self.encoder.train()

    def eval(self) -> None:
        self.segmentation.eval()
        if self.classifier is not None:
            self.classifier.eval()
        if self.encoder is not None:
            self.encoder.eval()

    def state_dict(self) -> Dict[str, Any]:
        state = {"segmentation": self.segmentation.state_dict()}
        if self.classifier is not None:
            state["classifier"] = self.classifier.state_dict()
            state["hierarchy"] = self.hierarchy.as_dict()  # type: ignore[union-attr]
        state["seg_config"] = asdict(self.seg_config)
        state["architecture"] = self.architecture
        if self.encoder is not None:
            # The fine-tuned weights are the point of such a run, so the
            # checkpoint carries them even though it triples in size.
            state["encoder"] = self.encoder.esm.state_dict()
            state["encoder_name"] = self.config.encoder_name
        return state


def _sampled_pairs(model: CompleteModel, batch, config, source_aware: bool):
    """Supervised residue pairs for a batch: indices, targets and weights.

    One bounded sample per chain, which is T2.7's pair sampling. When
    `source_aware` is on, a chain whose source cannot answer "are these two
    residues in the same domain?" contributes no pairs at all rather than
    pairs with a zero weight, so it costs nothing to score either.
    """
    import torch

    pair_index: List[Any] = []
    pair_values = []
    pair_weights = []
    skipped = 0
    for row, example in enumerate(batch):
        supervision = example.effective_supervision if source_aware else None
        if supervision is not None and not supervision.pairwise:
            skipped += 1
            continue
        target, supervised = seg.pair_targets(example.length, example.domains)
        limit = seg.pair_budget(
            example.length,
            config.pairs_per_chain,
            config.pairs_per_residue,
            config.max_pairs_per_chain,
        )
        if config.pair_sampling == "structured":
            rows, cols = seg.sample_pairs_structured(
                target, supervised, example.domains, limit=limit,
                seed=config.seed + row, hard_fraction=config.hard_pair_fraction,
            )
        elif config.pair_sampling == "balanced":
            rows, cols = seg.sample_pairs_balanced(
                target, supervised, limit=limit, seed=config.seed + row
            )
        else:
            rows, cols = seg.sample_pairs(
                supervised, limit=limit, seed=config.seed + row
            )
        if not len(rows):
            continue
        pair_index.append(
            torch.stack(
                [
                    torch.from_numpy(rows.astype("int64")),
                    torch.from_numpy(cols.astype("int64")),
                ]
            )
        )
        pair_values.append(torch.from_numpy(target[rows, cols].astype("float32")))
        weight = supervision.weight if supervision is not None else 1.0
        pair_weights.append(torch.full((len(rows),), float(weight)))
    return pair_index, pair_values, pair_weights, skipped


def residue_metrics(residue_logits, residue_target, mask) -> Dict[str, float]:
    """Training-batch accuracy of the residue head, and how it finds boundaries.

    Boundary recall is the share of true boundary-band residues the head calls
    boundary; precision the share of its boundary calls that are right. Low
    recall is the residue-side signature of under-splitting.
    """
    import torch

    with torch.no_grad():
        predicted = residue_logits.argmax(dim=-1)
        valid = mask > 0
        target = residue_target
        correct = (predicted == target) & valid
        true_boundary = (target == seg.BOUNDARY) & valid
        called_boundary = (predicted == seg.BOUNDARY) & valid
        hits = (true_boundary & called_boundary).sum().float()
        return {
            "residue_accuracy": float(correct.sum().float() / valid.sum().clamp(min=1)),
            "boundary_recall": float(hits / true_boundary.sum().clamp(min=1)),
            "boundary_precision": float(hits / called_boundary.sum().clamp(min=1)),
        }


def pair_metrics(pair_logits, pair_target) -> Dict[str, float]:
    """Training-batch accuracy of the pair head, separately per pair kind.

    Different-domain accuracy is the share of residue pairs from two domains
    that the head keeps apart: the number under-splitting drags down, and the
    one balanced pair sampling exists to raise.
    """
    import torch

    with torch.no_grad():
        same_predicted = pair_logits.reshape(-1) > 0
        target = pair_target.reshape(-1) > 0.5
        out: Dict[str, float] = {}
        if target.any():
            out["pair_accuracy_same_domain"] = float(same_predicted[target].float().mean())
        if (~target).any():
            out["pair_accuracy_different_domain"] = float(
                (~same_predicted[~target]).float().mean()
            )
        return out


def cath_accuracy(logits: Dict[str, Any], encoded: Dict[str, Any]) -> Dict[str, float]:
    """Per-level accuracy of the classifier on a batch's true segments."""
    import torch

    out: Dict[str, float] = {}
    with torch.no_grad():
        for level, level_logits in logits.items():
            target = encoded.get(level)
            if target is None:
                continue
            valid = target != -100
            if valid.any():
                hits = (level_logits.argmax(dim=-1) == target) & valid
                out[f"cath_accuracy_{level}"] = float(hits.sum().float() / valid.sum())
    return out


def run_segmentation(model: CompleteModel, features, mask, structure=None):
    """The segmentation network's forward, with AlphaFold structure when given."""
    if structure is None:
        return model.segmentation(features, mask=mask)
    return model.segmentation(features, mask=mask, structure=structure)


def _segmentation_step(
    model: CompleteModel, features, mask, batch, config, out=None, with_metrics=False,
    structure=None,
):
    """Segmentation loss for one batch, per architecture.

    Two losses live here. The default is T2.3's combined one: a 3-way residue
    cross-entropy plus binary cross-entropy over sampled pairs, with every
    record treated alike. `config.source_aware` selects T2.6's instead, which
    splits the residue term into separate assignment and boundary losses and
    masks each term by what the record's source is entitled to supervise.
    """
    import torch

    if out is None:
        out = run_segmentation(model, features, mask, structure)

    if config.source_aware:
        return _source_aware_step(model, features, mask, batch, config, out)

    if model.architecture == "pairwise":
        residue_targets = []
        longest = features.shape[1]
        for example in batch:
            labels = seg.residue_targets(example.length, example.domains)
            residue_targets.append(labels + [0] * (longest - example.length))
        residue_target = torch.tensor(residue_targets, device=features.device)
        pair_index, pair_values, _, _ = _sampled_pairs(
            model, batch, config, source_aware=False
        )
        # Pair logits for the sampled pairs of every chain in the batch.
        pair_logits = _gather_pairs(model, out, pair_index)
        pair_target = (
            torch.cat(pair_values).to(features.device)
            if pair_values
            else torch.zeros(1, device=features.device)
        )

        total = seg.segmentation_loss(
            out["residue_logits"],
            residue_target,
            pair_logits,
            pair_target,
            mask=mask,
            class_weights=getattr(model, "residue_class_weights", None),
        )
        parts = {"residue": float(total["residue_loss"]),
                 "pair": float(total["pair_loss"])}
        if with_metrics:
            parts.update(residue_metrics(out["residue_logits"], residue_target, mask))
            if pair_values:
                parts.update(pair_metrics(pair_logits, pair_target))
        return total["loss"], out, parts

    targets = [qs.mask_targets(e.length, e.domains) for e in batch]
    result = qs.query_segmentation_loss(
        out["class_logits"],
        out["mask_logits"],
        targets,
        config=model.seg_config,
        lengths=[e.length for e in batch],
    )
    return result["loss"], out, {
        "class": float(result["class_loss"]),
        "mask": float(result["mask_loss"]),
        "dice": float(result["dice_loss"]),
    }


def _source_aware_step(model: CompleteModel, features, mask, batch, config, out):
    """T2.6's composite loss for one batch."""
    import torch

    supervisions = [e.effective_supervision for e in batch]
    weights = config.loss_weights()

    if model.architecture == "query":
        # A per-chain gate, not a per-residue mask: see the reasoning in
        # `query_segmentation_loss`.
        chain_weights = [
            s.weight if s.complete_partition and s.residue_labels else 0.0
            for s in supervisions
        ]
        result = qs.query_segmentation_loss(
            out["class_logits"],
            out["mask_logits"],
            [qs.mask_targets(e.length, e.domains) for e in batch],
            config=model.seg_config,
            lengths=[e.length for e in batch],
            chain_weights=chain_weights,
        )
        parts = {
            "class": float(result["class_loss"]),
            "mask": float(result["mask_loss"]),
            "dice": float(result["dice_loss"]),
            "chains_masked_out": sum(1 for w in chain_weights if w <= 0.0),
        }
        return result["loss"], out, parts

    targets = loss_terms.build_residue_targets(
        [e.length for e in batch],
        [e.domains for e in batch],
        supervisions,
        boundary_width=config.boundary_width,
        longest=features.shape[1],
    ).to(features.device)

    pair_index, pair_values, pair_weights, skipped = _sampled_pairs(
        model, batch, config, source_aware=True
    )
    pair_logits = pair_target = pair_weight = None
    if pair_index:
        pair_logits = _gather_pairs(model, out, pair_index)
        pair_target = torch.cat(pair_values).to(features.device)
        pair_weight = torch.cat(pair_weights).to(features.device)

    result = loss_terms.source_aware_loss(
        out["residue_logits"],
        targets,
        pair_logits=pair_logits,
        pair_target=pair_target,
        pair_weight=pair_weight,
        weights=weights,
    )
    parts = dict(result["parts"])
    parts["chains_without_pairs"] = skipped
    return result["loss"], out, parts


def _gather_pairs(model: CompleteModel, out, pair_index):
    """Score each chain's sampled pairs with the shared pair head."""
    import torch

    if not pair_index:
        return torch.zeros(1, device=out["features"].device)
    scores = []
    for row, pairs in enumerate(pair_index):
        rows, cols = pairs[0], pairs[1]
        scores.append(model.segmentation.score_pair_set(out, row, rows, cols))
    return torch.cat(scores)


def _classification_step(model: CompleteModel, features, batch, config, with_metrics=False):
    """Classifier loss on ground-truth segments, pooled from trunk features."""
    import torch

    if model.classifier is None or model.hierarchy is None:
        return None, {}

    pooled, labels = [], {level: [] for level in ("C", "A", "T", "H")}
    for row, example in enumerate(batch):
        # T2.6's source mask for this term: a record whose source grants no
        # CATH labels contributes nothing here. Pfam records carry family
        # identifiers, not CATH nodes, so training on them would mean inventing
        # a mapping the dataset does not have.
        if config.source_aware and not example.effective_supervision.cath_labels:
            continue
        for index, segments in enumerate(example.domains):
            codes = {
                level: (example.labels.get(level) or [""] * example.n_domains)[index]
                for level in labels
            }
            if not codes.get("C"):
                continue
            pooled.append(clf.pool_domain(features[row], segments))
            for level in labels:
                labels[level].append(codes.get(level, ""))
    if not pooled:
        return None, {}

    stacked = torch.stack(pooled)
    encoded = {
        level: torch.as_tensor(values, device=features.device)
        for level, values in model.hierarchy.encode(labels).items()
    }
    logits = model.classifier(stacked)
    loss, parts = model.classifier.loss(logits, encoded)
    if with_metrics:
        parts = {**{f"cath_loss_{k}": v for k, v in parts.items()},
                 **cath_accuracy(logits, encoded)}
    return loss, parts


def _decode_batch(
    model: CompleteModel, out, batch, decoders: Optional[Sequence[Any]] = None
):
    """Predicted domains for every chain in a batch.

    With several decoders (pairwise only), returns one list of predictions per
    decoder; the network outputs are computed once and shared, so comparing
    decoders costs decoding time only.
    """
    import torch

    predictions = []
    if model.architecture == "pairwise":
        decoders = list(decoders) if decoders else [dec.DomainDecoder()]
        per_decoder: List[List[Any]] = [[] for _ in decoders]
        residue = torch.softmax(out["residue_logits"].float(), dim=-1).cpu().numpy()
        for row, example in enumerate(batch):
            pair = torch.sigmoid(
                model.segmentation.pair_matrix(out, row, example.length).float()
            ).cpu().numpy()
            for index, decoder in enumerate(decoders):
                result = decoder.decode(residue[row, : example.length], pair)
                per_decoder[index].append([list(d) for d in result.domains])
        return per_decoder if len(decoders) > 1 else per_decoder[0]
    else:
        for row, example in enumerate(batch):
            predictions.append(
                [
                    list(d)
                    for d in qs.decode_queries(
                        out["class_logits"][row].float().cpu(),
                        out["mask_logits"][row].float().cpu(),
                        example.length,
                    )
                ]
            )
    return predictions


def structure_for(batcher, batch, config: TrainConfig):
    """The batch's structure tensors, or None when its pair maps would not fit.

    `batch_by_tokens` lets a chain longer than the pixel budget form a batch of
    its own, and the pair maps of a 4,128-residue chain are 17 million pixels
    per channel: gigabytes once the 2-D branch runs over them. Such a batch
    trains and scores on the sequence alone, which is the path a chain with no
    AlphaFold model takes anyway.
    """
    if not config.structure_inputs:
        return None
    budget = config.pixel_budget()
    longest = max(example.length for example in batch)
    if budget and longest * longest * len(batch) > budget:
        return None
    return batcher.structure(batch)


def evaluate(
    model: CompleteModel,
    examples: Sequence[ChainExample],
    batcher: EmbeddingBatcher,
    config: TrainConfig,
) -> Dict[str, Any]:
    """Score a split: segmentation per group, plus classification both ways."""
    import torch

    model.eval()
    # The configured decoder decides the checkpoint metric; for the pairwise
    # architecture the other decoder method is scored alongside, at its
    # defaults, so each decoder's contribution is visible in every epoch.
    primary = dec.DomainDecoder(config.decoder_config())
    decoders = [primary]
    alt_method = "likelihood" if primary.config.method == "boundary" else "boundary"
    if model.architecture == "pairwise":
        decoders.append(dec.DomainDecoder(dec.DecoderConfig(method=alt_method)))
    # Batching sorts by length, so a prediction is kept next to its own
    # example rather than matched back by position later.
    rows: List[Tuple[ChainExample, Any]] = []
    alt_rows: List[Tuple[ChainExample, Any]] = []
    true_labels = {level: [] for level in ("C", "A", "T", "H")}
    true_predicted = {level: [] for level in ("C", "A", "T", "H")}
    abstained = 0
    classified = 0

    with torch.no_grad():
        for batch in iter_epoch(
            examples, config.max_tokens, config.seed, shuffle=False,
            max_pixels=config.pixel_budget(),
        ):
            features, mask, _ = (
                model.encode(batch) if model.encoder is not None
                else batcher.build(batch)
            )
            structure = structure_for(batcher, batch, config)
            out = run_segmentation(model, features, mask, structure)
            decoded = _decode_batch(model, out, batch, decoders)
            if len(decoders) > 1:
                decoded, alternative = decoded[0], decoded[1]
                alt_rows.extend(zip(batch, alternative))
            for example, prediction in zip(batch, decoded):
                rows.append((example, prediction))

            if model.classifier is not None and model.hierarchy is not None:
                pooled, wanted = [], {l: [] for l in true_labels}
                for row, example in enumerate(batch):
                    for index, segments in enumerate(example.domains):
                        code = (example.labels.get("H") or [""] * example.n_domains)[index]
                        if not code:
                            continue
                        pooled.append(clf.pool_domain(out["features"][row], segments))
                        for level in wanted:
                            wanted[level].append(
                                (example.labels.get(level) or [""] * example.n_domains)[index]
                            )
                if pooled:
                    # Deliberately not named `rows`: that holds the
                    # (example, prediction) pairs this loop is filling.
                    predicted = model.classifier.predict(torch.stack(pooled))
                    for position, row_result in enumerate(predicted):
                        labels = row_result["labels"]
                        classified += 1
                        if labels.get("H") == clf.UNRESOLVED:
                            abstained += 1
                        for level in true_labels:
                            true_labels[level].append(wanted[level][position])
                            true_predicted[level].append(
                                labels.get(level, clf.UNRESOLVED)
                            )

    results: Dict[str, Any] = {"segmentation": _score_groups(rows)}
    if alt_rows:
        results["segmentation_alt_decoder"] = _score_groups(alt_rows)
        results["alt_decoder"] = alt_method
    if classified:
        scores = metrics.score_classification(true_labels, true_predicted)
        results["classification_true_segments"] = {
            "domains": classified,
            "levels": scores.levels,
            "h_coverage": round((classified - abstained) / classified, 4),
        }
    return results


def _score_groups(rows) -> Dict[str, Any]:
    """Segmentation, overall and per reporting group.

    A chain belongs to several groups ("all", "multidomain", "discontinuous",
    ...), so it is emitted once per group it belongs to.
    """
    keys: List[str] = []
    expanded_predictions: List[Any] = []
    expanded_targets: List[Any] = []
    for example, prediction in rows:
        for group in protocol.chain_groups(
            example.n_domains, example.discontinuous, example.length
        ):
            keys.append(group)
            expanded_predictions.append(prediction)
            expanded_targets.append(example.domains)

    grouped: Dict[str, Any] = {}
    for group, (preds, truths) in metrics.stratify(
        keys, expanded_predictions, expanded_targets
    ).items():
        grouped[group] = metrics.score_segmentation(preds, truths).as_dict()
    if "all" not in grouped:
        grouped["all"] = metrics.score_segmentation([], []).as_dict()
    return grouped


def train(
    config: TrainConfig,
    train_examples: Sequence[ChainExample],
    val_examples: Sequence[ChainExample],
    batcher: EmbeddingBatcher,
    val_batcher: EmbeddingBatcher,
    hierarchy: Optional[clf.CathHierarchy],
    record: protocol.RunRecord,
    registry: protocol.ExperimentRegistry,
    checkpoint_dir: str,
    feature_dim: Optional[int] = None,
    log=print,
    on_step=None,
    on_epoch=None,
) -> protocol.RunRecord:
    """Train one model, selecting the checkpoint on validation mean IoU.

    `on_step` and `on_epoch` are optional observers (wandb, in `run.py`):
    `on_step(metrics)` every few optimiser steps and `on_epoch(entry, scores)`
    after each validation. They only read; nothing they do affects training.
    """
    import torch

    torch.manual_seed(config.seed)

    # A fine-tuning run has no batcher: its features come from the encoder in
    # the graph, so the device and feature width are passed in instead.
    device = batcher.device if batcher is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if feature_dim is None:
        if batcher is None:
            raise ValueError("feature_dim is required without a batcher")
        feature_dim = batcher.dim
    model = CompleteModel(config, feature_dim, hierarchy, device)
    loaded = load_pretrained(model, config.init_checkpoint) if config.init_checkpoint else None
    if loaded:
        log(f"initialised from pretraining: {loaded}")
    if config.residue_class_weighting == "sqrt_inverse" and config.architecture == "pairwise":
        model.residue_class_weights = seg.residue_class_weights(
            [(e.length, e.domains) for e in train_examples]
        )
        log(f"residue class weights (linker, domain, boundary): {model.residue_class_weights}")
    log(
        f"{config.architecture}: {model.parameter_count():,} parameters "
        f"(classifier {'on' if model.classifier is not None else 'off'})"
    )

    groups = [
        {
            "params": list(model.head_parameters()),
            "lr": config.learning_rate,
            "name": "heads",
        }
    ]
    encoder_params = list(model.encoder_parameters())
    if encoder_params:
        # A pretrained encoder at the heads' learning rate is destroyed in the
        # first epoch, so it gets its own group two orders of magnitude lower.
        groups.append(
            {
                "params": encoder_params,
                "lr": config.encoder_learning_rate,
                "name": "encoder",
            }
        )
        log(
            f"encoder: {model.encoder.trainable_count():,} trainable of "
            f"{sum(p.numel() for p in model.encoder.esm.parameters()):,} "
            f"parameters, lr {config.encoder_learning_rate}, "
            f"checkpointing {'on' if config.gradient_checkpointing else 'off'}"
        )
    optimiser = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    scheduler = None
    if config.lr_schedule == "plateau":
        # Stepped on the checkpoint metric after each validation, so the
        # learning rate falls when the model stops improving rather than on a
        # fixed timetable. The encoder group, when present, keeps its own
        # floor two orders of magnitude below its starting rate.
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser,
            mode=protocol.CHECKPOINT_MODE,
            factor=config.lr_factor,
            patience=config.lr_patience,
            min_lr=[
                config.min_learning_rate if group["name"] == "heads"
                else group["lr"] * 0.01
                for group in groups
            ],
        )
    elif config.lr_schedule == "cosine":
        floor = config.min_learning_rate / config.learning_rate
        horizon = max(1, config.epochs - 1)

        def cosine(epoch: int) -> float:
            import math

            progress = min(epoch, horizon) / horizon
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, cosine)
    ema = ParameterEMA(model.parameters(), config.ema_decay) if config.ema_decay else None
    use_amp = config.mixed_precision and device is not None and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    os.makedirs(checkpoint_dir, exist_ok=True)

    watch = protocol.Stopwatch(gpus=1)
    best: Optional[float] = None
    stale = 0

    global_step = 0
    reweighted = (
        config.multidomain_weight != 1.0 or config.discontinuous_weight != 1.0
        or bool(config.epoch_size)
    )
    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        batches = 0
        optimiser.zero_grad(set_to_none=True)
        pool = (
            epoch_examples(
                train_examples, config.seed + epoch,
                config.multidomain_weight, config.epoch_size,
                discontinuous_weight=config.discontinuous_weight,
            )
            if reweighted
            else train_examples
        )
        for step, batch in enumerate(
            iter_epoch(pool, config.max_tokens, config.seed + epoch,
                       max_pixels=config.pixel_budget())
        ):
            features, mask, _ = (
                model.encode(batch) if model.encoder is not None
                else batcher.build(batch)
            )
            structure = structure_for(batcher, batch, config)
            if structure is not None:
                structure = drop_structures(structure, config.structure_dropout)
            # Training-batch metrics are only computed on the steps that log
            # them, so they cost nothing on the others.
            want_metrics = on_step is not None and (global_step + 1) % 50 == 0
            with torch.amp.autocast("cuda", enabled=use_amp):
                seg_loss, out, seg_parts = _segmentation_step(
                    model, features, mask, batch, config, with_metrics=want_metrics,
                    structure=structure,
                )
                loss = seg_loss
                clf_loss, clf_parts = _classification_step(
                    model, out["features"], batch, config, with_metrics=want_metrics
                )
                if clf_loss is not None:
                    # The fourth of T2.6's terms. It keeps its own weight
                    # rather than going through `source_aware_loss`, because
                    # it is computed on pooled ground-truth segments and so
                    # has no residue-level mask to apply.
                    loss = loss + config.classifier_weight * clf_loss
            # Divide by the accumulation count so the effective batch is an
            # average, not a sum, and the step size does not depend on it.
            scaler.scale(loss / config.accumulate_steps).backward()

            if (step + 1) % config.accumulate_steps == 0:
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()), config.grad_clip
                )
                scaler.step(optimiser)
                scaler.update()
                optimiser.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update()

            total_loss += float(loss)
            batches += 1
            global_step += 1
            if on_step is not None and global_step % 50 == 0:
                metrics_now = {
                    "train/loss": float(loss),
                    "train/epoch": epoch,
                    "train/step": global_step,
                    "train/learning_rate": float(optimiser.param_groups[0]["lr"]),
                }
                for key, value in {**(seg_parts or {}), **(clf_parts or {})}.items():
                    if isinstance(value, (int, float)):
                        metrics_now[f"train/{key}"] = float(value)
                if clf_loss is not None:
                    metrics_now["train/classifier"] = float(clf_loss)
                on_step(metrics_now)

        # Flush a partial accumulation window so its gradient is not discarded.
        if batches % config.accumulate_steps:
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()), config.grad_clip)
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update()

        # Validation and the checkpoint use the averaged weights; training
        # resumes on the live ones after the checkpoint decision below.
        if ema is not None:
            ema.swap()
        scores = evaluate(model, val_examples, val_batcher, config)
        value = float(scores["segmentation"]["all"]["mean_iou"])
        entry = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(batches, 1), 5),
            protocol.CHECKPOINT_METRIC: value,
            "elapsed_minutes": round(watch.seconds / 60, 2),
        }
        if "classification_true_segments" in scores:
            levels = scores["classification_true_segments"]["levels"]
            entry["val_h_accuracy"] = levels.get("H", {}).get("accuracy")
            entry["val_h_macro_f1"] = levels.get("H", {}).get("macro_f1")
            entry["val_h_coverage"] = scores["classification_true_segments"][
                "h_coverage"
            ]
        if "segmentation_alt_decoder" in scores:
            entry["alt_decoder"] = scores["alt_decoder"]
            entry["val_mean_iou_alt_decoder"] = float(
                scores["segmentation_alt_decoder"]["all"]["mean_iou"]
            )
        multidomain = scores["segmentation"].get("multidomain")
        if multidomain:
            entry["val_multidomain_iou"] = float(multidomain["mean_iou"])
        entry["learning_rate"] = float(optimiser.param_groups[0]["lr"])
        record.history.append(entry)
        log(f"  epoch {epoch:2d} {json.dumps(entry)}")
        if on_epoch is not None:
            on_epoch(entry, scores)

        if protocol.is_better(value, best):
            best = value
            stale = 0
            path = os.path.join(checkpoint_dir, f"{record.run_id}-best.pt")
            torch.save(
                {
                    "state": model.state_dict(),
                    "config": config.as_dict(),
                    "epoch": epoch,
                    protocol.CHECKPOINT_METRIC: value,
                    "run_id": record.run_id,
                },
                path,
            )
            record.selected = {
                "epoch": epoch,
                protocol.CHECKPOINT_METRIC: value,
                "checkpoint": path,
            }
            record.results = scores
        else:
            stale += 1
        if ema is not None:
            ema.swap()

        record.epochs_run = epoch + 1
        record.runtime_seconds = round(watch.seconds, 1)
        record.gpu_hours = watch.gpu_hours
        registry.save(record)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(value)
        elif scheduler is not None:
            scheduler.step()

        if stale >= config.early_stopping_patience:
            record.notes.append(
                f"early stopped at epoch {epoch}: no improvement in "
                f"{protocol.CHECKPOINT_METRIC} for {stale} epochs"
            )
            break
        if config.max_run_hours is not None and watch.exceeded(config.max_run_hours):
            record.notes.append(
                f"stopped at epoch {epoch}: run exceeded the "
                f"{config.max_run_hours}h per-run cap"
            )
            break

    record.status = "completed"
    record.finished_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    record.runtime_seconds = round(watch.seconds, 1)
    record.gpu_hours = watch.gpu_hours
    registry.save(record)
    return record
