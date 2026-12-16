"""Retrain the CATH classifier on a frozen segmentation checkpoint (T3.4).

    python -m domaino.train.train_classifier_head --config configs/finetune_cath_alphafold.json \\
        --checkpoint data/processed/dataset_v3/checkpoints_t46/<run-id>-best.pt

A complete model is selected on segmentation IoU, which can peak epochs before
the classifier stops improving: run t34-pairwise-02af0fd608a1 was selected at
epoch 7, when its superfamily accuracy was 0.555, and that accuracy reached
0.636 by epoch 15 while segmentation had stopped improving. This decouples the
two. The selected trunk is frozen, every training and validation domain is
pooled through it once, and the classifier alone keeps training on those
vectors -- seconds per epoch -- until validation superfamily accuracy stops
improving. Segmentation is untouched: the result is a copy of the checkpoint,
`<checkpoint>-clf.pt`, whose classifier is the retrained one.

Only validation data decides when to stop; the benchmark is not read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from .. import metrics
from ..model import classifier as clf
from ..model.embed import load_config, split_members
from ..model.embedding_store import EmbeddingStore
from .data import EmbeddingBatcher, iter_epoch, load_examples, open_structure_stores

LEVELS = ("C", "A", "T", "H")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def pooled_domains(model, examples, batcher, max_tokens: int):
    """Pooled trunk features and CATH labels for every labelled domain."""
    import torch

    from .trainer import run_segmentation

    vectors: List[Any] = []
    labels: Dict[str, List[str]] = {level: [] for level in LEVELS}
    with torch.no_grad():
        for batch in iter_epoch(examples, max_tokens, seed=0, shuffle=False,
                                max_pixels=model.config.pixel_budget()):
            features, mask, _ = batcher.build(batch)
            structure = batcher.structure(batch) if model.config.structure_inputs else None
            out = run_segmentation(model, features, mask, structure)
            for row, example in enumerate(batch):
                for index, segments in enumerate(example.domains):
                    codes = {
                        level: (example.labels.get(level) or [""] * example.n_domains)[index]
                        for level in LEVELS
                    }
                    if not codes["C"]:
                        continue
                    vectors.append(clf.pool_domain(out["features"][row], segments).float().cpu())
                    for level in LEVELS:
                        labels[level].append(codes[level])
    return torch.stack(vectors), labels


def evaluate_classifier(classifier, vectors, labels, device, batch: int = 4096):
    """Per-level scores with H abstention counted as a miss, as in training."""
    import torch

    classifier.eval()
    predicted: Dict[str, List[str]] = {level: [] for level in LEVELS}
    abstained = 0
    with torch.no_grad():
        for start in range(0, len(vectors), batch):
            for row in classifier.predict(vectors[start : start + batch].to(device)):
                path = row["labels"]
                if path.get("H") == clf.UNRESOLVED:
                    abstained += 1
                for level in LEVELS:
                    predicted[level].append(path.get(level, clf.UNRESOLVED))
    scores = metrics.score_classification(labels, predicted)
    coverage = round((len(vectors) - abstained) / max(len(vectors), 1), 4)
    return scores.levels, coverage


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=24000)
    args = parser.parse_args(argv)

    import torch

    from .trainer import CompleteModel, TrainConfig

    file_config = load_config(args.config)
    model_name = str(dict(file_config["encoder"])["model_name"])
    root = str(file_config["embeddings_root"])
    records = str(file_config["records"])
    manifest = str(file_config["manifest_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = payload["state"]
    config = TrainConfig(**dict(payload["config"]))
    hierarchy = clf.CathHierarchy.from_dict(state["hierarchy"])
    stores = {split: EmbeddingStore(os.path.join(root, f"{model_name}-{split}"))
              for split in ("train", "validation")}
    model = CompleteModel(config, stores["train"].meta.dim, hierarchy, device)
    model.segmentation.load_state_dict(state["segmentation"])
    model.classifier.load_state_dict(state["classifier"])
    model.segmentation.eval()

    train_examples = load_examples(
        records, split_members(manifest, "train"), stores["train"],
        unique_sequences=config.unique_sequences,
    )
    val_examples = load_examples(records, split_members(manifest, "validation"),
                                 stores["validation"])
    started = time.time()
    structure_stores = {split: open_structure_stores(root, split)
                        for split in ("train", "validation")} if config.structure_inputs else {}
    train_x, train_labels = pooled_domains(
        model, train_examples,
        EmbeddingBatcher(stores["train"], device, structure_stores=structure_stores.get("train")),
        args.max_tokens)
    val_x, val_labels = pooled_domains(
        model, val_examples,
        EmbeddingBatcher(stores["validation"], device,
                         structure_stores=structure_stores.get("validation")),
        args.max_tokens)
    log(f"pooled {len(train_x)} training and {len(val_x)} validation domains "
        f"in {(time.time() - started) / 60:.1f} min")
    encoded = {level: torch.as_tensor(values)
               for level, values in hierarchy.encode(train_labels).items()}

    classifier = model.classifier
    before, before_coverage = evaluate_classifier(classifier, val_x, val_labels, device)
    log(f"checkpoint classifier: H accuracy {before['H']['accuracy']:.4f}, "
        f"coverage {before_coverage}")

    optimiser = torch.optim.AdamW(classifier.parameters(), lr=args.learning_rate,
                                  weight_decay=config.weight_decay)
    best_value = before["H"]["accuracy"]
    best_state = {k: v.detach().clone() for k, v in classifier.state_dict().items()}
    best_epoch, stale, history = -1, 0, []
    generator = torch.Generator().manual_seed(config.seed)
    for epoch in range(args.epochs):
        classifier.train()
        order = torch.randperm(len(train_x), generator=generator)
        total, steps = 0.0, 0
        for start in range(0, len(order), args.batch_size):
            index = order[start : start + args.batch_size]
            logits = classifier(train_x[index].to(device))
            targets = {level: values[index].to(device) for level, values in encoded.items()}
            loss, _ = classifier.loss(logits, targets)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += float(loss)
            steps += 1
        levels, coverage = evaluate_classifier(classifier, val_x, val_labels, device)
        value = levels["H"]["accuracy"]
        history.append({"epoch": epoch, "train_loss": round(total / max(steps, 1), 4),
                        "val_h_accuracy": value, "val_h_coverage": coverage,
                        **{f"val_{l}_accuracy": levels[l]["accuracy"] for l in "CAT"}})
        log(f"  epoch {epoch:3d}  loss {total / max(steps, 1):.4f}  H acc {value:.4f}  "
            f"coverage {coverage}  C {levels['C']['accuracy']:.4f}  T {levels['T']['accuracy']:.4f}")
        if value > best_value:
            best_value, best_epoch, stale = value, epoch, 0
            best_state = {k: v.detach().clone() for k, v in classifier.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                log(f"stopped: no validation gain for {stale} epochs")
                break

    classifier.load_state_dict(best_state)
    after, after_coverage = evaluate_classifier(classifier, val_x, val_labels, device)
    out_path = args.checkpoint[: -len(".pt")] + "-clf.pt"
    retrained = dict(payload)
    retrained["state"] = dict(state)
    retrained["state"]["classifier"] = {k: v.cpu() for k, v in best_state.items()}
    retrained["classifier_head"] = {"best_epoch": best_epoch, "val_h_accuracy": best_value}
    torch.save(retrained, out_path)

    report = {
        "task": "T3.4 classifier retraining on a frozen segmentation checkpoint",
        "checkpoint": args.checkpoint,
        "run_id": payload.get("run_id"),
        "selection_metric": "validation H accuracy (abstention counts as a miss)",
        "before": {"levels": before, "h_coverage": before_coverage},
        "after": {"levels": after, "h_coverage": after_coverage},
        "best_epoch": best_epoch,
        "history": history,
        "output_checkpoint": out_path,
    }
    out_dir = str(file_config["registry_dir"])
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, f"classifier_head-{payload.get('run_id', 'checkpoint')}.json")
    with open(report_path, "wt", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    log(f"H accuracy {before['H']['accuracy']:.4f} -> {after['H']['accuracy']:.4f}, "
        f"coverage {before_coverage} -> {after_coverage}")
    log(f"checkpoint: {out_path}")
    log(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
