"""Train the CATH-only reference and complete models (task T3.2).

    python -m domaino.train.run --config configs/train_v1.json \
        --architecture pairwise

    python -m domaino.train.run --config configs/train_v1.json \
        --architecture query --smoke

Each invocation trains one model under the fixed protocol in `protocol.py`,
writes its run record to the experiment registry, and saves the checkpoint the
validation metric selected. `--smoke` runs the same code on a small subset, so
a failure shows up in minutes rather than hours.

The reference model is the T2.1 baseline set, already reported in
`reports/baselines_v1/`; this trains the complete models that have to beat it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from ..model import classifier as clf
from ..model.embed import load_config, split_members
from ..model.embedding_store import EmbeddingStore
from . import protocol
from .data import EmbeddingBatcher, load_examples, open_structure_stores
from .trainer import ARCHITECTURES, TrainConfig, train


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def build_hierarchy(examples) -> clf.CathHierarchy:
    """The label space, built from the training split only.

    Built from training labels alone on purpose: a classifier that could emit a
    superfamily it never trained on would be scored on a label space the
    validation split defined, which is a quiet form of leakage.
    """
    labels: Dict[str, List[str]] = {level: [] for level in ("C", "A", "T", "H")}
    for example in examples:
        for level in labels:
            labels[level].extend(c for c in (example.labels.get(level) or []) if c)
    return clf.CathHierarchy.from_labels(labels)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--seed", type=int, default=protocol.SEEDS[0])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--set", action="append", default=[], metavar="FIELD=VALUE",
        help="override one training field, e.g. --set ema_decay=0.999 or "
        "--set lr_schedule=cosine; VALUE is read as JSON, else as a string. "
        "Repeatable. The run record stores the resulting config.",
    )
    parser.add_argument(
        "--max-run-hours", type=float, default=None,
        help="stop gracefully after the first epoch that ends past this many hours",
    )
    parser.add_argument(
        "--no-classifier", action="store_true",
        help="train segmentation only, leaving the hierarchical classifier off",
    )
    parser.add_argument(
        "--source-aware", action="store_true",
        help="use T2.6's source-aware composite loss (required for Pfam/TED)",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="small subset and few epochs: exercises the whole path quickly",
    )
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--wandb", nargs="?", const="domaino", default=None, metavar="PROJECT",
        help="log the run to Weights & Biases (project name, default 'domaino'); "
        "WANDB_MODE=offline logs locally for a later `wandb sync`",
    )
    args = parser.parse_args(argv)

    import torch

    file_config = load_config(args.config)
    records_path = str(file_config["records"])
    manifest_dir = str(file_config["manifest_dir"])
    embeddings_root = str(file_config["embeddings_root"])
    model_name = str(dict(file_config["encoder"])["model_name"])

    overrides: Dict[str, Any] = dict(file_config.get("training", {}))
    overrides["architecture"] = args.architecture
    overrides["seed"] = args.seed
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.dropout is not None:
        overrides["dropout"] = args.dropout
    if args.max_run_hours is not None:
        overrides["max_run_hours"] = args.max_run_hours
    for assignment in args.set:
        field_name, _, raw = assignment.partition("=")
        if not field_name or not _:
            parser.error(f"--set expects FIELD=VALUE, got {assignment!r}")
        try:
            overrides[field_name] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[field_name] = raw
    if args.no_classifier:
        overrides["train_classifier"] = False
    if args.source_aware:
        overrides["source_aware"] = True
    if args.smoke:
        # Sized so the loss has to move: ~4000 chains at a smaller token
        # budget with no accumulation gives hundreds of optimiser steps, where
        # the first attempt managed about three and learned nothing.
        overrides.update(
            {
                "epochs": 6,
                "train_limit": 4000,
                "val_limit": 500,
                "max_tokens": 12000,
                "accumulate_steps": 1,
                # A fixed epoch size is sized for the full split; on the
                # smoke subset an epoch is one weighted pass instead.
                "epoch_size": None,
            }
        )
    config = TrainConfig(**overrides)

    # A fine-tuning run encodes from sequence inside the training graph, so
    # the T2.2 cache is not only unnecessary but unusable: a cached vector
    # carries no gradient.
    finetuning = bool(config.finetune_encoder)
    if finetuning:
        encoder_block = dict(file_config["encoder"])
        config.encoder_name = str(encoder_block["model_name"])
        if encoder_block.get("torch_home"):
            config.torch_home = str(encoder_block["torch_home"])
        from ..model.finetune import FinetuneConfig

        feature_dim = FinetuneConfig(model_name=config.encoder_name).embed_dim
        stores = {}
        log(f"encoder {config.encoder_name} trains in the graph; cache unused")
    else:
        # Caches were built per split by T2.2; a frozen run refuses to start
        # without them rather than silently embedding on the fly at
        # unpredictable speed.
        stores = {}
        for split in ("train", "validation"):
            path = os.path.join(embeddings_root, f"{model_name}-{split}")
            if not os.path.exists(os.path.join(path, "index.json")):
                log(f"missing embedding cache for {split} at {path}")
                log("build it first: sbatch scripts/embed_split.slurm <split>")
                return 1
            store = EmbeddingStore(path)
            store.verify(model_name)
            stores[split] = store
            log(f"{split} cache: {len(store)} chains, dim {store.meta.dim}")
        feature_dim = stores["train"].meta.dim

    train_examples = load_examples(
        records_path, split_members(manifest_dir, "train"),
        stores.get("train"), config.train_limit, with_sequences=finetuning,
        unique_sequences=config.unique_sequences,
    )
    val_examples = load_examples(
        records_path, split_members(manifest_dir, "validation"),
        stores.get("validation"), config.val_limit, with_sequences=finetuning,
    )
    log(
        f"train {len(train_examples)} chains"
        + (" (one per distinct sequence)" if config.unique_sequences else "")
        + f" | validation {len(val_examples)} chains"
    )
    if config.multidomain_weight != 1.0 or config.epoch_size:
        multi = sum(1 for e in train_examples if e.n_domains > 1)
        log(
            f"epoch sampling: multidomain x{config.multidomain_weight} "
            f"({multi} of {len(train_examples)} chains are multidomain), "
            f"epoch size {config.epoch_size or 'one weighted pass'}"
        )
    if config.discontinuous_weight != 1.0:
        disc = sum(1 for e in train_examples if any(len(d) > 1 for d in e.domains))
        log(f"epoch sampling: discontinuous x{config.discontinuous_weight} "
            f"({disc} of {len(train_examples)} chains hold a discontinuous domain)")
    log(
        "loss: "
        + (
            "source-aware composite, T2.6 (assignment "
            f"{config.assignment_weight} / boundary {config.boundary_weight} / "
            f"pairwise {config.pairwise_weight})"
            if config.source_aware
            else "combined residue+pair, T2.3"
        )
    )
    if not train_examples or not val_examples:
        log("no usable chains; check the caches and manifests")
        return 1

    hierarchy = build_hierarchy(train_examples) if config.train_classifier else None
    if hierarchy is not None:
        log(f"label space from the training split: {hierarchy.sizes()}")
        log(
            f"superfamilies with at least {config.label_min_h_support} domains: "
            f"{len(hierarchy.well_supported_h(config.label_min_h_support))}"
        )

    registry = protocol.ExperimentRegistry(str(file_config["registry_dir"]))
    # A config may set "budget_gpu_hours" to null to run without a total
    # budget; otherwise T3.1's budget applies to its registry.
    budget = file_config.get("budget_gpu_hours", protocol.BUDGET_GPU_HOURS)
    spent = registry.spent_gpu_hours()
    remaining = float("inf") if budget is None else round(float(budget) - spent, 3)
    log(
        f"budget: {spent} GPU-hours spent"
        + (", no total budget" if budget is None else f" of {budget}, {remaining} left")
    )
    if remaining <= 0 and not args.smoke:
        log(
            f"the computing budget of {file_config['registry_dir']} is "
            "exhausted; not starting another run"
        )
        return 1

    # Read from the config rather than taken from `protocol`: a run on a
    # different dataset must say so in its own record, or the registry quietly
    # attributes every result to dataset_v1.
    dataset_version = str(file_config.get("dataset_version", protocol.DATASET_VERSION))
    identity = {
        "config": config.as_dict(),
        "dataset_version": dataset_version,
        "encoder": model_name,
    }
    # Each experiment family keeps its own registry and prefix (T3.2's runs
    # are "t32-..."), so later tasks neither mix with nor spend T3.2's budget.
    prefix = str(file_config.get("run_prefix", "t32"))
    task = f"{prefix[:2].upper()}.{prefix[2:]}"  # "t34" -> "T3.4"
    record = protocol.RunRecord(
        run_id=protocol.run_id(identity, prefix=f"{prefix}-{args.architecture}"),
        name=args.name or f"{task} {args.architecture}"
        + (" (smoke)" if args.smoke else ""),
        architecture=args.architecture,
        dataset_version=dataset_version,
        seed=config.seed,
        config=identity,
        code=protocol.code_revision("."),
        environment=protocol.environment(),
        started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    if record.code.get("dirty") == "yes":
        record.notes.append(
            "working tree was dirty at launch, so the recorded revision does "
            "not fully describe the code that ran"
        )
    log(f"run id {record.run_id} | revision {record.code.get('revision')[:12]}")
    log(f"dataset {dataset_version}")
    registry.save(record)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    structure_stores = {
        split: open_structure_stores(embeddings_root, split) for split in ("train", "validation")
    } if config.structure_inputs and stores else {}
    for split, opened in structure_stores.items():
        log(f"AlphaFold structure for {split}: {len(opened[0])} chains in the store")
    batcher = (
        EmbeddingBatcher(stores["train"], device=device,
                         structure_stores=structure_stores.get("train")) if stores else None
    )
    val_batcher = (
        EmbeddingBatcher(stores["validation"], device=device,
                         structure_stores=structure_stores.get("validation")) if stores else None
    )

    on_step = on_epoch = None
    wandb_run = None
    if args.wandb:
        wandb_run, on_step, on_epoch = _start_wandb(
            args.wandb, record, identity, log, label=args.name
        )

    record = train(
        config=config,
        train_examples=train_examples,
        val_examples=val_examples,
        batcher=batcher,
        val_batcher=val_batcher,
        hierarchy=hierarchy,
        record=record,
        registry=registry,
        checkpoint_dir=str(file_config["checkpoint_dir"]),
        feature_dim=feature_dim,
        log=log,
        on_step=on_step,
        on_epoch=on_epoch,
    )
    if wandb_run is not None:
        wandb_run.summary["selected_epoch"] = record.selected.get("epoch")
        wandb_run.summary["selected_val_mean_iou"] = record.selected.get(
            protocol.CHECKPOINT_METRIC
        )
        wandb_run.finish()

    log("")
    log(f"selected: {json.dumps(record.selected)}")
    seg = dict(record.results.get("segmentation", {}))
    for group in protocol.REPORT_GROUPS:
        row = seg.get(group)
        if not row:
            continue
        log(
            f"  {group:<14}n={row['chains']:5d}  IoU={row['mean_iou']:.4f}  "
            f"correct@0.8={row['pct_correct_at_080']:.4f}  "
            f"countMAE={row['domain_count_mae']:.4f}  "
            f"boundary={row['mean_boundary_error']}"
        )
    classification = record.results.get("classification_true_segments")
    if classification:
        log(f"  classification on true segments ({classification['domains']} domains), "
            f"H coverage {classification['h_coverage']}")
        for level, row in dict(classification["levels"]).items():
            log(
                f"    {level}: accuracy={row['accuracy']:.4f} "
                f"macro_f1={row['macro_f1']:.4f} classes={row['classes']}"
            )
    log(f"runtime {record.runtime_seconds / 60:.1f} min, {record.gpu_hours} GPU-hours")
    log(f"record: {registry.path_for(record.run_id)}")
    return 0


def _start_wandb(project: str, record, identity: Dict[str, Any], log, label=None):
    """Open a Weights & Biases run and return it with the trainer's observers.

    Only metrics and the run's configuration are sent, never sequences. Files
    go under logs/, which git ignores. On a node without internet, set
    WANDB_MODE=offline and run `wandb sync` from the login node.
    """
    import wandb

    run = wandb.init(
        project=project,
        # The run id ties the dashboard to reports/; a --name, when given, is
        # appended so sweep arms are readable at a glance.
        name=f"{record.run_id} {label}" if label else record.run_id,
        config={**identity["config"], "dataset_version": identity["dataset_version"],
                "encoder": identity["encoder"]},
        dir=os.path.abspath("logs"),
        tags=[record.architecture, identity["dataset_version"]],
    )
    log(f"wandb: logging to project {project!r} as {record.run_id} "
        f"(mode {os.environ.get('WANDB_MODE', 'online')})")

    def on_step(metrics: Dict[str, Any]) -> None:
        wandb.log(metrics)

    def on_epoch(entry: Dict[str, Any], scores: Dict[str, Any]) -> None:
        logged: Dict[str, Any] = {"epoch": entry["epoch"],
                                  "train/epoch_loss": entry["train_loss"],
                                  "train/epoch_learning_rate": entry.get("learning_rate")}
        alt = scores.get("alt_decoder", "alt")
        for key, decoder in (("segmentation", "val"),
                             ("segmentation_alt_decoder", f"val_{alt}_decoder")):
            for group, row in dict(scores.get(key, {})).items():
                for metric in ("mean_iou", "pct_correct_at_080", "domain_count_mae",
                               "domain_count_exact", "mean_boundary_error"):
                    if row.get(metric) is not None:
                        logged[f"{decoder}/{group}/{metric}"] = row[metric]
                if row.get("domains_true"):
                    logged[f"{decoder}/{group}/predicted_to_true_domains"] = round(
                        row["domains_predicted"] / row["domains_true"], 4
                    )
        classification = scores.get("classification_true_segments")
        if classification:
            logged["val_cath/h_coverage"] = classification["h_coverage"]
            for level, row in dict(classification["levels"]).items():
                logged[f"val_cath/{level}_accuracy"] = row["accuracy"]
        wandb.log(logged)

    return run, on_step, on_epoch


if __name__ == "__main__":
    sys.exit(main())
