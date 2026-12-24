"""Score finished models on our own benchmark, a held-out CATH split.

    PYTHONPATH=src python -m domaino.train.evaluate_split \
        --config configs/finetune_cath_alphafold.json --split test \
        --subset test_post_af2 --checkpoint A.pt --checkpoint B.pt \
        --out reports/benchmarks/own_test

The benchmark is dataset_v3's `test` split: CATH 4.4 chains, one per distinct
sequence, none related (>= 30% identity over >= 50 residues, MMseqs2 both ways)
to any training, validation or TED pretraining sequence, and never used to
choose anything. Boundaries are scored exactly as on the Chainsaw benchmark
(`benchmark.grouped_scores`: our metrics and the papers'). Chainsaw's benchmark
does not score classification, so this also scores the CATH code of every
labelled true domain (C/A/T/H accuracy, an H abstention counted as a miss).

Subsets, each scored on its own:
  --subset NAME     chains listed in <manifest>/splits/NAME.txt, e.g. the
                    chains deposited after AlphaFold2's training cutoff
                    (`domaino.data.time_split`), which AlphaFold never saw
  with/without AF   for a model reading AlphaFold structure: chains with and
                    without a usable AlphaFold DB model
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from ..model import classifier as clf
from ..model import decode as dec
from ..model.embed import load_config, split_members
from ..model.embedding_store import EmbeddingStore
from .benchmark import BenchmarkRow, grouped_scores, label_accuracy
from .data import EmbeddingBatcher, iter_epoch, load_examples, open_structure_stores
from .train_classifier_head import LEVELS, evaluate_classifier


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run_checkpoint(path: str, examples, store, file_config, split: str, device, max_tokens: int,
                   read_structure: bool = True):
    """Predicted domains per chain, classification scores, and the model's facts.

    `read_structure=False` withholds the AlphaFold input from a checkpoint that
    reads it. The network is still BUILT from the checkpoint's own config, so
    its weights load unchanged; only the data is withheld, and the network then
    substitutes `missing_structure` -- the all-missing input that training
    already showed it through `drop_structures`. That is what makes this a
    controlled ablation: identical weights over identical chains, differing only
    in whether the structure channels carry anything. The
    with_alphafold/without_alphafold subsets are not that, since they compare
    different chains against each other.
    """
    import torch

    from .trainer import CompleteModel, TrainConfig, run_segmentation, structure_for

    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["state"]
    config = TrainConfig(**dict(payload["config"]))
    hierarchy = clf.CathHierarchy.from_dict(state["hierarchy"]) if state.get("hierarchy") else None
    model = CompleteModel(config, store.meta.dim, hierarchy, device)
    model.segmentation.load_state_dict(state["segmentation"])
    if model.classifier is not None and state.get("classifier"):
        model.classifier.load_state_dict(state["classifier"])
    model.segmentation.eval()

    root = str(file_config["embeddings_root"])
    batcher = EmbeddingBatcher(
        store, device=device,
        structure_stores=(
            open_structure_stores(root, split)
            if config.structure_inputs and read_structure else None
        ),
    )
    decoder = dec.DomainDecoder(config.decoder_config())
    predicted: Dict[str, List[Any]] = {}
    predicted_codes: Dict[str, List[str]] = {}
    vectors, labels = [], {level: [] for level in LEVELS}
    with torch.no_grad():
        for batch in iter_epoch(examples, max_tokens, seed=0, shuffle=False,
                                max_pixels=config.pixel_budget()):
            features, mask, _ = batcher.build(batch)
            structure = structure_for(batcher, batch, config) if read_structure else None
            out = run_segmentation(model, features, mask, structure)
            residue = torch.softmax(out["residue_logits"].float(), dim=-1).cpu().numpy()
            for row, example in enumerate(batch):
                pair = torch.sigmoid(
                    model.segmentation.pair_matrix(out, row, example.length).float()
                ).cpu().numpy()
                decoded = decoder.decode(residue[row, : example.length], pair)
                predicted[example.chain_id] = decoded.domains
                if model.classifier is None:
                    continue
                # The CATH code of each predicted domain, for end-to-end scoring:
                # the deepest level the classifier commits to.
                codes = []
                if decoded.domains:
                    pooled = torch.stack([clf.pool_domain(out["features"][row], d).float()
                                          for d in decoded.domains])
                    for result in model.classifier.predict(pooled.to(device)):
                        path = result["labels"]
                        deepest = ""
                        for level in LEVELS:
                            if path.get(level) in (None, clf.UNRESOLVED):
                                break
                            deepest = path[level]
                        codes.append(deepest)
                predicted_codes[example.chain_id] = codes
                for index, segments in enumerate(example.domains):
                    codes = {level: (example.labels.get(level) or [""] * example.n_domains)[index]
                             for level in LEVELS}
                    if not codes["C"]:
                        continue
                    vectors.append(clf.pool_domain(out["features"][row], segments).float().cpu())
                    for level in LEVELS:
                        labels[level].append(codes[level])
    classification = None
    if vectors:
        levels, coverage = evaluate_classifier(model.classifier, torch.stack(vectors), labels, device)
        classification = {"domains": len(vectors), "h_coverage": coverage,
                          "accuracy": {level: levels[level]["accuracy"] for level in LEVELS}}
    facts = {"checkpoint": path, "run_id": payload.get("run_id"),
             "structure_inputs": bool(config.structure_inputs), "decoder": config.decoder}
    return predicted, predicted_codes, classification, facts


def true_codes(example) -> List[str]:
    """A chain's true CATH code per domain (the H code where labelled)."""
    return list(example.labels.get("H") or [""] * example.n_domains)


def summarise(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mean and SD over the runs of each model family (run id prefix)."""
    families: Dict[str, List[Dict[str, Any]]] = {}
    for result in results:
        family = str(result["facts"]["run_id"] or result["facts"]["checkpoint"]).split("-pairwise")[0]
        families.setdefault(family, []).append(result)
    table = []
    for family, members in families.items():
        for subset in members[0]["subsets"]:
            for group in ("all", "single_domain", "multidomain", "discontinuous"):
                rows = [m["subsets"][subset].get(group) for m in members]
                if any(r is None for r in rows):
                    continue

                def stat(get):
                    values = [get(r) for r in rows]
                    values = [v for v in values if v is not None]
                    if not values:
                        return None
                    return [round(statistics.mean(values), 4),
                            round(statistics.stdev(values), 4) if len(values) > 1 else None]

                table.append({
                    "model": family, "runs": len(members), "subset": subset, "group": group,
                    "chains": rows[0]["chains"],
                    "iou": stat(lambda r: r["mean_iou"]),
                    "iou_length_weighted": stat(lambda r: r["paper_metrics"]["iou_length_weighted"]),
                    "domains_correct": stat(lambda r: r["paper_metrics"]["proportion_correct"]),
                    "ndo": stat(lambda r: r["paper_metrics"]["ndo"]),
                    "boundary_mcc_20": stat(lambda r: r["paper_metrics"]["boundary_mcc_20"]),
                })
        e2e = [m["end_to_end"] for m in members if m.get("end_to_end")]
        if e2e:
            for subset in e2e[0]:
                for level in LEVELS:
                    values = [e[subset][level] for e in e2e if e[subset][level] is not None]
                    if values:
                        table.append({"model": family, "runs": len(values), "subset": f"end_to_end:{subset}",
                                      "group": level, "chains": e2e[0][subset]["domains"],
                                      "accuracy": [round(statistics.mean(values), 4),
                                                   round(statistics.stdev(values), 4) if len(values) > 1 else None]})
        cls = [m["classification"] for m in members if m["classification"]]
        if cls:
            for level in LEVELS:
                values = [c["accuracy"][level] for c in cls]
                table.append({"model": family, "runs": len(cls), "subset": "classification",
                              "group": level, "chains": cls[0]["domains"],
                              "accuracy": [round(statistics.mean(values), 4),
                                           round(statistics.stdev(values), 4) if len(values) > 1 else None]})
    return table


def write_markdown(path: str, table: List[Dict[str, Any]], header: str) -> None:
    def fmt(cell):
        if not cell:
            return "n/a"
        mean, sd = cell
        return f"{mean:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")

    lines = [f"# {header}", "",
             "| Model | Runs | Subset | Group | Chains | IoU | IoU (length-weighted) | Domains correct | NDO | Boundary MCC ±20 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        if r["subset"] == "classification" or str(r["subset"]).startswith("end_to_end:"):
            continue
        lines.append(f"| {r['model']} | {r['runs']} | {r['subset']} | {r['group']} | {r['chains']} | "
                     f"{fmt(r['iou'])} | {fmt(r['iou_length_weighted'])} | {fmt(r['domains_correct'])} | "
                     f"{fmt(r['ndo'])} | {fmt(r['boundary_mcc_20'])} |")
    e2e = [r for r in table if str(r["subset"]).startswith("end_to_end:")]
    if e2e:
        lines += ["", "End to end: a labelled true domain is right at a level when a predicted domain matches it "
                  "at IoU >= 0.8 and carries the right code (missed, abstained or wrong = wrong):", "",
                  "| Model | Runs | Subset | Level | Domains | Accuracy |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['model']} | {r['runs']} | {r['subset'].split(':', 1)[1]} | {r['group']} | {r['chains']} | "
                  f"{fmt(r['accuracy'])} |" for r in e2e]
    cls = [r for r in table if r["subset"] == "classification"]
    if cls:
        lines += ["", "CATH code of each labelled true domain (true boundaries; H abstention counted wrong):", "",
                  "| Model | Runs | Level | Domains | Accuracy |", "|---|---|---|---|---|"]
        lines += [f"| {r['model']} | {r['runs']} | {r['group']} | {r['chains']} | {fmt(r['accuracy'])} |"
                  for r in cls]
    with open(path, "wt") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--subset", action="append", default=[])
    parser.add_argument("--max-tokens", type=int, default=24000)
    parser.add_argument("--limit", type=int, default=None, help="first N chains only (smoke tests)")
    parser.add_argument(
        "--no-structure", action="store_true",
        help="withhold the AlphaFold input from a checkpoint that reads it, so "
        "the same weights are scored on sequence alone (controlled ablation)",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    import torch

    file_config = load_config(args.config)
    model_name = str(dict(file_config["encoder"])["model_name"])
    root = str(file_config["embeddings_root"])
    manifest = str(file_config["manifest_dir"])
    store = EmbeddingStore(os.path.join(root, f"{model_name}-{args.split}"))
    store.verify(model_name)
    examples = load_examples(str(file_config["records"]), split_members(manifest, args.split), store)
    if args.limit:
        examples = examples[: args.limit]
    log(f"{args.split}: {len(examples)} chains")
    subsets = {"all": None}
    for name in args.subset:
        subsets[name] = set(split_members(manifest, name))
    structure_chains = set()
    try:
        structure_chains = set(open_structure_stores(root, args.split)[0].keys())
    except FileNotFoundError:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    results = []
    for path in args.checkpoint:
        log(f"running {path}")
        predicted, predicted_codes, classification, facts = run_checkpoint(
            path, examples, store, file_config, args.split, device, args.max_tokens,
            read_structure=not args.no_structure)
        rows = [BenchmarkRow(e.chain_id, e.length, e.domains, predicted[e.chain_id]) for e in examples]
        named = dict(subsets)
        if structure_chains:
            named["with_alphafold"] = structure_chains
            named["without_alphafold"] = {e.chain_id for e in examples} - structure_chains
        scored = {name: grouped_scores([r for r in rows if members is None or r.chain_id in members])
                  for name, members in named.items()}
        end_to_end = None
        if predicted_codes:
            end_to_end = {}
            for name, members in named.items():
                chosen = [e for e in examples if members is None or e.chain_id in members]
                end_to_end[name] = label_accuracy(
                    [e.domains for e in chosen],
                    [true_codes(e) for e in chosen],
                    [predicted[e.chain_id] for e in chosen],
                    [predicted_codes.get(e.chain_id, []) for e in chosen])
        results.append({"facts": facts, "subsets": scored, "classification": classification,
                        "end_to_end": end_to_end})
        with open(os.path.join(args.out, f"{args.split}.{facts['run_id']}.predictions.json"), "wt") as handle:
            json.dump({c: {"domains": predicted[c], "codes": predicted_codes.get(c, [])}
                       for c in predicted}, handle)
        log(f"  {facts['run_id']}: IoU {scored['all']['all']['mean_iou']:.4f}"
            + (f", H {classification['accuracy']['H']:.4f}" if classification else ""))

    os.makedirs(args.out, exist_ok=True)
    table = summarise(results)
    with open(os.path.join(args.out, f"{args.split}.json"), "wt") as handle:
        json.dump({"split": args.split, "chains": len(examples), "results": results,
                   "summary": table}, handle, indent=1)
    write_markdown(os.path.join(args.out, f"{args.split}.md"), table,
                   f"Own benchmark: dataset_v3 {args.split} ({len(examples)} chains)")
    log(f"wrote {args.out}/{args.split}.json and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
