"""Label a domain by its nearest labelled neighbour, and compare that with the head.

The hierarchical softmax has to carve a long-tailed label space -- 6,448
superfamilies in dataset_v6, 1,397 of them with enough examples to learn -- out
of one pooled 256-dim vector, and its macro-F1 says it only learns the common
ones. Retrieval does not have that problem: it asks which known domain this one
resembles and copies that domain's code, which is how CATH itself is extended.

This measures four policies on the same domains with the same model, so the
comparison is like for like:

    model       the checkpoint's own hierarchical classifier
    embedding   nearest training domain in the trunk's pooled feature space
    sequence    nearest training domain by MMseqs2 (train.homology_classifier)
    hybrid      sequence when it found a homologue, otherwise the model

    PYTHONPATH=src python -m domaino.train.retrieval_classifier \
        --config configs/finetune_timesplit_cathval.json \
        --checkpoint .../v6ft-pairwise-2fef118a4f2d-best-clf.pt \
        --sequence-hits reports/benchmarks/homology_classifier_v6/per_domain.jsonl \
        --out reports/benchmarks/retrieval_classifier

Everything is scored on **true** segments, so segmentation error cannot flatter
or spoil any of the four; this is a question about labels alone.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..model import classifier as clf
from ..model.embed import load_config, split_members
from ..model.embedding_store import EmbeddingStore
from .data import EmbeddingBatcher, iter_epoch, load_examples, open_structure_stores
from .train_classifier_head import LEVELS

Code = Tuple[str, ...]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def pooled_with_names(model, examples, batcher, max_tokens: int):
    """Pooled trunk features, CATH codes and `<chain>_<n>` names per domain.

    Same pooling as `train_classifier_head.pooled_domains`, but it also returns
    the domain's name so a row can be joined to the sequence search's answer,
    and it keeps the code as a tuple rather than per-level lists.
    """
    import torch

    from .trainer import run_segmentation, structure_for

    vectors: List[Any] = []
    codes: List[Code] = []
    names: List[str] = []
    with torch.no_grad():
        for batch in iter_epoch(examples, max_tokens, seed=0, shuffle=False,
                                max_pixels=model.config.pixel_budget()):
            features, mask, _ = batcher.build(batch)
            structure = structure_for(batcher, batch, model.config)
            out = run_segmentation(model, features, mask, structure)
            for row, example in enumerate(batch):
                for index, segments in enumerate(example.domains):
                    code = tuple(
                        (example.labels.get(level) or [""] * example.n_domains)[index]
                        for level in LEVELS
                    )
                    if not code[0] or not code[-1]:
                        continue
                    vectors.append(
                        clf.pool_domain(out["features"][row], segments).float().cpu())
                    codes.append(code)
                    names.append(f"{example.chain_id}_{index + 1}")
    return torch.stack(vectors), codes, names


def nearest(index, queries, batch: int = 512):
    """Cosine nearest neighbour of each query row in `index`; returns (row, score)."""
    import torch

    index = torch.nn.functional.normalize(index, dim=1)
    out: List[Tuple[int, float]] = []
    for start in range(0, queries.shape[0], batch):
        chunk = torch.nn.functional.normalize(queries[start:start + batch], dim=1)
        similarity = chunk @ index.T
        best = similarity.max(dim=1)
        out.extend(zip(best.indices.tolist(), best.values.tolist()))
    return out


def as_paths(components: Sequence[str]) -> Code:
    """``['1','10','1300','10']`` -> ``('1','1.10','1.10.1300','1.10.1300.10')``.

    `homology_classifier` writes a CATH code as its four components, while an
    example's labels are the cumulative path at each level. Comparing the two
    without this matches at C and nowhere below it.
    """
    out: List[str] = []
    for part in components:
        out.append(f"{out[-1]}.{part}" if out else str(part))
    return tuple(out)


def read_sequence_hits(path: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[row["domain"]] = row
    return out


def accuracy(rows: Sequence[Tuple[Code, Optional[Code]]]) -> Dict[str, float]:
    """Cumulative accuracy down C -> A -> T -> H; no answer counts as a miss."""
    total = len(rows)
    out: Dict[str, float] = {}
    for depth, level in enumerate(LEVELS, start=1):
        right = sum(1 for truth, predicted in rows
                    if predicted is not None and predicted[:depth] == truth[:depth])
        out[level] = round(right / total, 4) if total else 0.0
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sequence-hits", default=None,
                        help="per-domain JSONL from train.homology_classifier")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=24000)
    parser.add_argument("--index-chains", type=int, default=0,
                        help="cap the number of training chains in the index (0: all)")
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
    model.classifier.eval()

    train_examples = load_examples(records, split_members(manifest, "train"),
                                   stores["train"], unique_sequences=config.unique_sequences)
    if args.index_chains:
        train_examples = train_examples[: args.index_chains]
    val_examples = load_examples(records, split_members(manifest, "validation"),
                                 stores["validation"])
    structure_stores = ({split: open_structure_stores(root, split)
                         for split in ("train", "validation")}
                        if config.structure_inputs else {})
    log(f"{len(train_examples)} training chains for the index, "
        f"{len(val_examples)} to label")

    batcher = EmbeddingBatcher(stores["validation"], device=device,
                               structure_stores=structure_stores.get("validation"))
    val_x, val_codes, val_names = pooled_with_names(model, val_examples, batcher, args.max_tokens)
    log(f"{len(val_codes)} labelled evaluation domains")
    batcher = EmbeddingBatcher(stores["train"], device=device,
                               structure_stores=structure_stores.get("train"))
    index_x, index_codes, _ = pooled_with_names(model, train_examples, batcher, args.max_tokens)
    log(f"{len(index_codes)} domains in the index")

    log("the checkpoint's own classifier")
    model_codes: List[Optional[Code]] = []
    with torch.no_grad():
        for start in range(0, val_x.shape[0], 512):
            for row in model.classifier.predict(val_x[start:start + 512].to(device)):
                path = row["labels"]
                code = tuple(str(path.get(level, "")) for level in LEVELS)
                model_codes.append(None if any(
                    not part or part == clf.UNRESOLVED for part in code) else code)

    log("nearest neighbour in the trunk's feature space")
    neighbours = nearest(index_x, val_x)
    embedding_codes = [index_codes[row] for row, _ in neighbours]
    similarity = [score for _, score in neighbours]

    sequence_rows = read_sequence_hits(args.sequence_hits) if args.sequence_hits else {}
    sequence_codes: List[Optional[Code]] = []
    strata: List[str] = []
    for name in val_names:
        row = sequence_rows.get(name)
        transferred = (row or {}).get("transferred")
        sequence_codes.append(as_paths(transferred) if transferred else None)
        strata.append((row or {}).get("stratum", "not searched"))

    policies: Dict[str, List[Optional[Code]]] = {
        "model": model_codes,
        "embedding": list(embedding_codes),
        "sequence": sequence_codes,
        # Retrieval first, the learned head only where no homologue was found.
        "hybrid": [s if s is not None else m for s, m in zip(sequence_codes, model_codes)],
        "hybrid_embedding": [s if s is not None else e
                             for s, e in zip(sequence_codes, embedding_codes)],
    }
    result: Dict[str, Any] = {
        "task": "CATH labels on true segments: learned head versus retrieval",
        "checkpoint": os.path.basename(args.checkpoint),
        "domains": len(val_codes),
        "index_domains": len(index_codes),
        "policies": {}, "by_stratum": {},
    }
    for name, predicted in policies.items():
        result["policies"][name] = accuracy(list(zip(val_codes, predicted)))
        result["policies"][name]["answered"] = round(
            sum(1 for p in predicted if p is not None) / len(predicted), 4)
    groups: Dict[str, List[int]] = collections.defaultdict(list)
    for position, stratum in enumerate(strata):
        groups[stratum].append(position)
    for stratum, positions in sorted(groups.items()):
        result["by_stratum"][stratum] = {"domains": len(positions)}
        for name, predicted in policies.items():
            result["by_stratum"][stratum][name] = accuracy(
                [(val_codes[i], predicted[i]) for i in positions])["H"]
    result["mean_neighbour_similarity"] = round(sum(similarity) / len(similarity), 4)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "retrieval_classifier.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    log(f"wrote {path}")
    for name in policies:
        row = result["policies"][name]
        log(f"  {name:18} " + "  ".join(f"{level} {row[level]:.4f}" for level in LEVELS)
            + f"   answered {row['answered']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
