"""Tune the decoder's post-processing thresholds on validation data (task T3.5).

    python -m domaino.train.tune_decoder --config configs/finetune_cath_alphafold.json \\
        --checkpoint data/processed/dataset_v3/checkpoints_t46/<run-id>-best.pt

The network runs once over a validation subset (one chain per distinct
sequence, evenly spaced), and every chain is decoded with each setting in a
small grid covering both decoders. Settings are ranked by validation mean IoU,
the protocol's selection metric; the best one is then checked on the whole
validation split and written into a copy of the checkpoint,
`<run-id>-best-tuned.pt`, which the benchmark runner and the service decode
with. Only validation data is read here: the benchmark must not influence any
choice it is later used to judge.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

from ..model import decode as dec
from ..model.embed import load_config, split_members
from ..model.embedding_store import EmbeddingStore
from .data import EmbeddingBatcher, iter_epoch, load_examples, open_structure_stores


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def decoder_grid() -> List[Dict[str, Any]]:
    """The settings tried: T3.2's boundary decoder and the likelihood decoder.

    Each also tries an easier rule for joining blocks that are not next to
    each other (a discontinuous domain): a lower threshold for the boundary
    decoder, an extra log-odds bias for the likelihood decoder.
    """
    grid: List[Dict[str, Any]] = []
    for boundary, same, nonadjacent in itertools.product(
        (0.15, 0.2, 0.25, 0.35, 0.5), (0.5, 0.6, 0.7, 0.8), (None, 0.4, 0.5)
    ):
        if nonadjacent is not None and nonadjacent >= same:
            continue
        setting = {"method": "boundary", "boundary_threshold": boundary,
                   "same_domain_threshold": same}
        if nonadjacent is not None:
            setting["nonadjacent_threshold"] = nonadjacent
        grid.append(setting)
    for candidate, window, bias, nonadjacent in itertools.product(
        (0.1, 0.25), (20, 30, 40, 60), (-0.5, 0.0, 0.5, 1.0, 1.5), (0.0, 0.5)
    ):
        setting = {"method": "likelihood", "candidate_threshold": candidate,
                   "window": window, "merge_bias": bias}
        if nonadjacent:
            setting["nonadjacent_bias"] = nonadjacent
        grid.append(setting)
    return grid


def load_network(checkpoint_path: str, device):
    """The segmentation network of a checkpoint, plus the raw checkpoint."""
    import torch

    from ..model import segmentation as seg

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload["state"]
    if state["architecture"] != "pairwise":
        raise ValueError("decoder tuning applies to the pairwise architecture only")
    network = seg.build_network(seg.SegmentationConfig(**state["seg_config"]))
    network.load_state_dict(state["segmentation"])
    return network.eval().to(device), payload


def decode_all(network, examples, batcher, settings, max_tokens: int,
               max_pixels: Optional[int] = None):
    """Predictions per setting, network outputs computed once per chain."""
    import torch

    decoders = [dec.DomainDecoder(dec.DecoderConfig(**s)) for s in settings]
    rows: List[List[Any]] = [[] for _ in settings]
    with torch.no_grad():
        for batch in iter_epoch(examples, max_tokens, seed=0, shuffle=False,
                                max_pixels=max_pixels):
            features, mask, _ = batcher.build(batch)
            structure = batcher.structure(batch) if network.uses_structure else None
            out = network(features, mask=mask, structure=structure)
            residue = torch.softmax(out["residue_logits"].float(), dim=-1).cpu().numpy()
            for row, example in enumerate(batch):
                pair = torch.sigmoid(
                    network.pair_matrix(out, row, example.length).float()
                ).cpu().numpy()
                for index, decoder in enumerate(decoders):
                    result = decoder.decode(residue[row, : example.length], pair)
                    rows[index].append((example, [list(d) for d in result.domains]))
    return rows


def summarise(grouped: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for group in ("all", "single_domain", "multidomain", "discontinuous"):
        row = grouped.get(group)
        if not row:
            continue
        out[group] = {
            "chains": row["chains"],
            "mean_iou": row["mean_iou"],
            "pct_correct_at_080": row["pct_correct_at_080"],
            "domain_count_mae": row["domain_count_mae"],
            "predicted_to_true_domains": round(
                row["domains_predicted"] / max(row["domains_true"], 1), 4
            ),
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--limit", type=int, default=6000,
                        help="validation chains in the sweep (distinct sequences)")
    parser.add_argument("--max-tokens", type=int, default=24000)
    parser.add_argument("--no-full-check", action="store_true",
                        help="skip re-scoring the winner on the whole validation split")
    args = parser.parse_args(argv)

    import torch

    from .trainer import _score_groups

    file_config = load_config(args.config)
    model_name = str(dict(file_config["encoder"])["model_name"])
    root = str(file_config["embeddings_root"])
    store = EmbeddingStore(os.path.join(root, f"{model_name}-validation"))
    store.verify(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network, payload = load_network(args.checkpoint, device)
    batcher = EmbeddingBatcher(store, device=device)
    max_pixels = None
    if network.uses_structure:
        batcher.structure_stores = open_structure_stores(root, "validation")
        max_pixels = int((payload.get("config") or {}).get("max_pair_pixels", 8_000_000))
    members = split_members(str(file_config["manifest_dir"]), "validation")
    records = str(file_config["records"])

    distinct = load_examples(records, members, store, unique_sequences=True)
    step = max(1, len(distinct) // args.limit)
    subset = distinct[::step][: args.limit]
    settings = decoder_grid()
    log(f"sweep: {len(settings)} decoder settings x {len(subset)} validation chains "
        f"(of {len(distinct)} distinct sequences)")

    started = time.time()
    per_setting = decode_all(network, subset, batcher, settings, args.max_tokens, max_pixels)
    results = []
    for setting, rows in zip(settings, per_setting):
        results.append({"decoder": setting, "scores": summarise(_score_groups(rows))})
    results.sort(key=lambda r: -r["scores"]["all"]["mean_iou"])
    log(f"sweep done in {(time.time() - started) / 60:.1f} min")
    for entry in results[:8]:
        s = entry["scores"]
        log(f"  IoU {s['all']['mean_iou']:.4f}  multi {s.get('multidomain', {}).get('mean_iou', 0):.4f}  "
            f"pred/true {s['all']['predicted_to_true_domains']:.3f}  {entry['decoder']}")

    best = results[0]["decoder"]
    report: Dict[str, Any] = {
        "task": "T3.5 decoder threshold tuning",
        "checkpoint": args.checkpoint,
        "run_id": payload.get("run_id"),
        "selection_metric": "validation mean IoU (all chains of the sweep subset)",
        "subset_chains": len(subset),
        "settings": results,
        "selected": best,
    }

    if not args.no_full_check:
        full = load_examples(records, members, store)
        trained = dict((payload.get("config") or {}).get("decoder") or {})
        check = [trained, best] if trained != best else [best]
        rows = decode_all(network, full, batcher, check, args.max_tokens, max_pixels)
        report["full_validation"] = {
            "chains": len(full),
            "trained_decoder": summarise(_score_groups(rows[0])),
            "selected_decoder": summarise(_score_groups(rows[-1])),
        }
        log(f"full validation ({len(full)} chains): trained decoder IoU "
            f"{report['full_validation']['trained_decoder']['all']['mean_iou']:.4f} -> "
            f"selected {report['full_validation']['selected_decoder']['all']['mean_iou']:.4f}")

    tuned_path = args.checkpoint[: -len(".pt")] + "-tuned.pt"
    tuned = dict(payload)
    tuned["config"] = dict(payload.get("config") or {})
    tuned["config"]["decoder"] = best
    tuned["decoder_tuning"] = {"selected": best, "subset_chains": len(subset)}
    torch.save(tuned, tuned_path)
    report["tuned_checkpoint"] = tuned_path

    out_dir = str(file_config["registry_dir"])
    os.makedirs(out_dir, exist_ok=True)
    name = f"decoder_sweep-{payload.get('run_id', 'checkpoint')}.json"
    with open(os.path.join(out_dir, name), "wt", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    log(f"selected decoder: {json.dumps(best)}")
    log(f"tuned checkpoint: {tuned_path}")
    log(f"report: {os.path.join(out_dir, name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
