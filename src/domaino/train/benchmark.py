"""Evaluate a trained model on the CHAINSAW CATH1363 benchmark (task T3.7).

Chainsaw's repository publishes not only its CATH1363 test split but its own
**per-chain predictions and per-chain metric values** on that split. That
changes what is possible here: instead of comparing our numbers to a figure
copied out of a paper, we can re-score Chainsaw's own predictions with our
metric code and put both models on one definition.

Why that matters
----------------
Their `iou` is a domain-length-weighted mean, not the equal-weight mean of
`metrics`, and it reproduces exactly from the file (`paper_metrics`). An earlier
version of this module found a much larger gap because it read the truth from
the `true_chopping` column, which disagrees with the named domain columns
(`true_dbounds` with `true_dnames`) for 257 of the 1,357 scored chains: it drops
domains, merges others and mislabels segments. The named columns are the truth
their own scores are computed from, so they are what is read here.

Two numbers are reported for Chainsaw: the one they published, and the one our
code gives for the same predictions. Both methods are also scored with the
definitions the papers report, so those figures can be put side by side.

What is **not** controlled
--------------------------
* Chainsaw reads **3D structure** (pairwise Cα distances plus predicted
  secondary structure). Domaino reads sequence alone. This is the comparison
  the proposal exists to make, not a like-for-like contest, and the gap is the
  result.
* The two ground truths live in different coordinate spaces: Chainsaw's
  choppings index observed structure residues, ours index SEQRES. Each model
  is scored against the ground truth in its own space, and
  `ground_truth_agreement` measures how far apart the two are so the reader
  can judge the comparison rather than take it on trust.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .. import metrics, paper_metrics
from ..data.benchmarks import load_chainsaw_splits

Intervals = List[Tuple[int, int]]

# Chainsaw's chopping syntax: '|' between domains, '_' inside a discontinuous
# one, and 0-based inclusive residue indices.
DOMAIN_SEP = "|"
SEGMENT_SEP = "_"

# Their per-chain metric columns, for the published-versus-recomputed table.
PUBLISHED_COLUMNS = (
    "iou",
    "proportion_correct_domains",
    "boundary_dist_score",
    "ndo",
    "d_count_acc",
)


def parse_chopping(chopping: str, offset: int = 0) -> List[Intervals]:
    """Parse a Chainsaw chopping into domains of intervals.

    `offset` shifts the coordinates; pass 1 to turn their 0-based indices into
    our 1-based convention. Returns an empty list for an empty chopping, which
    is how they record a chain their model declined.
    """
    chopping = (chopping or "").strip()
    if not chopping:
        return []
    domains: List[Intervals] = []
    for part in chopping.split(DOMAIN_SEP):
        segments: Intervals = []
        for piece in part.split(SEGMENT_SEP):
            piece = piece.strip()
            if not piece:
                continue
            start, _, end = piece.partition("-")
            segments.append((int(start) + offset, int(end) + offset))
        if segments:
            domains.append(sorted(segments))
    return domains


def named_domains(bounds: str, names: str, offset: int = 0) -> List[Intervals]:
    """Domains from a `*_dbounds` column and its matching `*_dnames` column.

    Each bound is one segment and the name beside it says which domain it
    belongs to, so a discontinuous domain repeats its name. Returns an empty
    list when either column is empty.
    """
    domains: Dict[str, Intervals] = {}
    for bound, name in zip((bounds or "").split(DOMAIN_SEP), (names or "").split(DOMAIN_SEP)):
        bound = bound.strip()
        if not bound:
            continue
        start, _, end = bound.partition("-")
        domains.setdefault(name, []).append((int(start) + offset, int(end or start) + offset))
    return [sorted(segments) for segments in domains.values()]


def chainsaw_domains(row: Dict[str, Any], side: str, offset: int = 1) -> List[Intervals]:
    """One side ("true" or "pred") of a Chainsaw CSV row, from its named columns.

    Falls back to the chopping column only when the named ones are missing;
    `true_chopping` is not trustworthy (see the module docstring).
    """
    domains = named_domains(row.get(f"{side}_dbounds", ""), row.get(f"{side}_dnames", ""), offset)
    return domains or parse_chopping(row.get(f"{side}_chopping", ""), offset)


@dataclass
class BenchmarkRow:
    """One chain's ground truth and whatever each method predicted for it."""

    chain_id: str
    length: int
    truth: List[Intervals] = field(default_factory=list)
    predicted: List[Intervals] = field(default_factory=list)

    @property
    def n_true(self) -> int:
        return len(self.truth)

    @property
    def multidomain(self) -> bool:
        return len(self.truth) > 1

    @property
    def discontinuous(self) -> bool:
        return any(len(d) > 1 for d in self.truth)


def load_published(path: str) -> Dict[str, Dict[str, Any]]:
    """Chainsaw's per-chain results, keyed by chain id."""
    rows: Dict[str, Dict[str, Any]] = {}
    with open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            chain = (row.get("chain_id") or "").strip()
            if chain:
                rows[chain] = row
    return rows


def published_means(
    rows: Iterable[Dict[str, Any]], columns: Sequence[str] = PUBLISHED_COLUMNS
) -> Dict[str, Optional[float]]:
    """Mean of each published column, over the rows that carry a value."""
    out: Dict[str, Optional[float]] = {}
    for column in columns:
        values = []
        for row in rows:
            text = (row.get(column) or "").strip()
            if text:
                try:
                    values.append(float(text))
                except ValueError:
                    continue
        out[column] = round(statistics.mean(values), 4) if values else None
    return out


def chain_proportion_correct(
    predicted: Sequence[Intervals], truth: Sequence[Intervals], threshold: float = 0.8
) -> Optional[float]:
    """Share of *this chain's* true domains matched at IoU >= threshold.

    Chainsaw averages this per chain, so a 7-domain chain counts once rather
    than seven times. `score_segmentation` pools over all domains instead, so
    both are reported and neither is silently substituted for the other.
    """
    if not truth:
        return None
    matched = {ti: score for _, ti, score in metrics.match_domains(predicted, truth)}
    hits = sum(1 for ti in range(len(truth)) if matched.get(ti, 0.0) >= threshold)
    return hits / len(truth)


def score_rows(rows: Sequence[BenchmarkRow]) -> Dict[str, Any]:
    """Our metrics over a set of chains, plus Chainsaw's per-chain averaging."""
    if not rows:
        return {"chains": 0}
    scores = metrics.score_segmentation(
        [r.predicted for r in rows], [r.truth for r in rows]
    ).as_dict()
    per_chain = [
        value
        for value in (chain_proportion_correct(r.predicted, r.truth) for r in rows)
        if value is not None
    ]
    scores["pct_correct_at_080_per_chain"] = (
        round(statistics.mean(per_chain), 4) if per_chain else None
    )
    scores["chains_with_no_prediction"] = sum(1 for r in rows if not r.predicted)
    # The metrics the published methods report (see paper_metrics).
    scores["paper_metrics"] = paper_metrics.score_chains(
        [(r.predicted, r.truth, r.length) for r in rows]
    )
    return scores


def label_accuracy(
    truth: Sequence[Sequence[Intervals]],
    true_codes: Sequence[Sequence[str]],
    predicted: Sequence[Sequence[Intervals]],
    predicted_codes: Sequence[Sequence[str]],
    min_iou: float = 0.8,
) -> Dict[str, Any]:
    """End-to-end CATH labelling: boundaries and labels judged together.

    A labelled true domain counts as right at a level when a predicted domain
    is matched to it (greedy one-to-one, as everywhere) at IoU >= `min_iou`
    and the predicted code agrees with the true one at that level. A missed
    domain, a poor match, an abstention or a wrong code are all wrong, so a
    method that predicts nothing for a chain scores zero on its domains.
    Codes are dotted CATH codes; a shorter predicted code (an abstention at H)
    is wrong at the levels it does not reach.
    """
    levels = ("C", "A", "T", "H")
    hits = {level: 0 for level in levels}
    total = 0
    for t_domains, t_codes, p_domains, p_codes in zip(truth, true_codes, predicted, predicted_codes):
        matched = {ti: (pi, score) for pi, ti, score in metrics.match_domains(p_domains, t_domains)}
        for ti, code in enumerate(t_codes):
            fields = (code or "").split(".")
            if len(fields) < 4:
                continue                      # judged only on fully labelled domains
            total += 1
            if ti not in matched or matched[ti][1] < min_iou:
                continue
            guess = (p_codes[matched[ti][0]] or "").split(".")
            for depth, level in enumerate(levels, 1):
                if len(guess) >= depth and guess[:depth] == fields[:depth]:
                    hits[level] += 1
    out: Dict[str, Any] = {"domains": total, "min_iou": min_iou}
    for level in levels:
        out[level] = round(hits[level] / total, 4) if total else None
    return out


def grouped_scores(rows: Sequence[BenchmarkRow]) -> Dict[str, Any]:
    """Scores for the whole set and for the groups the proposal requires."""
    groups = {
        "all": list(rows),
        "single_domain": [r for r in rows if r.n_true == 1],
        "multidomain": [r for r in rows if r.multidomain],
        "continuous": [r for r in rows if not r.discontinuous],
        "discontinuous": [r for r in rows if r.discontinuous],
    }
    return {name: score_rows(member) for name, member in groups.items() if member}


def ground_truth_agreement(
    ours: Dict[str, List[Intervals]], theirs: Dict[str, List[Intervals]]
) -> Dict[str, Any]:
    """How far apart the two ground truths are on the chains both cover.

    Their choppings index observed structure residues and ours index SEQRES,
    so the intervals cannot be compared directly. The domain **count** can,
    and so can each domain's share of the annotated residues, which is
    coordinate-free. If those agree, scoring each method in its own space is
    reasonable; if they do not, the comparison is confounded and this says so.
    """
    shared = sorted(set(ours) & set(theirs))
    if not shared:
        return {"chains": 0}

    same_count = 0
    count_delta: List[int] = []
    shape_distance: List[float] = []
    for chain in shared:
        mine, other = ours[chain], theirs[chain]
        same_count += int(len(mine) == len(other))
        count_delta.append(len(mine) - len(other))
        if len(mine) == len(other) and mine and other:
            # Each domain's fraction of all annotated residues, largest first:
            # a scale-free description of how the chain was carved up.
            def shares(domains: List[Intervals]) -> List[float]:
                sizes = [sum(e - s + 1 for s, e in d) for d in domains]
                total = sum(sizes) or 1
                return sorted((size / total for size in sizes), reverse=True)

            a, b = shares(mine), shares(other)
            shape_distance.append(sum(abs(x - y) for x, y in zip(a, b)) / 2.0)

    return {
        "chains": len(shared),
        "same_domain_count": same_count,
        "same_domain_count_pct": round(same_count / len(shared), 4),
        "mean_signed_count_delta": round(statistics.mean(count_delta), 4),
        "mean_shape_distance": (
            round(statistics.mean(shape_distance), 4) if shape_distance else None
        ),
        "note": (
            "shape distance is total-variation between the two ground truths' "
            "domain-size distributions, on chains where they agree on the "
            "domain count; 0 means identical proportions"
        ),
    }


def format_report(result: Dict[str, Any]) -> str:
    """A readable report, which is what actually gets read."""
    lines: List[str] = []
    lines.append("# CHAINSAW CATH1363 benchmark (task T3.7)")
    lines.append("")
    lines.append(f"Generated {result['generated_at']}")
    lines.append("")
    coverage = result["coverage"]
    lines.append(
        f"Chains: {coverage['scored']} of Chainsaw's {coverage['chainsaw_test']} "
        f"test chains scored. "
        f"{coverage['missing_from_dataset']} are absent from `dataset_v1` "
        "(their PDB entries were obsoleted after CATH 4.4.0 was built) and "
        f"{coverage['missing_embedding']} had no cached embedding."
    )
    lines.append("")

    lines.append("## Headline, all scored chains")
    lines.append("")
    lines.append("| Method | Input | mean IoU | correct@0.8 (per chain) | count MAE |")
    lines.append("|---|---|---|---|---|")
    for name, entry in result["methods"].items():
        row = entry["groups"].get("all", {})
        lines.append(
            f"| {name} | {entry['input']} | {row.get('mean_iou')} | "
            f"{row.get('pct_correct_at_080_per_chain')} | "
            f"{row.get('domain_count_mae')} |"
        )
    published = result.get("chainsaw_published")
    if published:
        lines.append(
            f"| Chainsaw v3, as published | structure | {published.get('iou')} | "
            f"{published.get('proportion_correct_domains')} | — |"
        )
    lines.append("")
    if published:
        lines.append(
            "The last row is Chainsaw's own published column. The first row "
            "is Chainsaw's **same predictions** re-scored with our metric code, "
            "against the truth in the named columns of their file. Compare "
            "Domaino with that row; the published column weights domains by length."
        )
        lines.append("")

    lines.append("## With the published methods' metrics")
    lines.append("")
    lines.append(
        "Definitions reproduced from CHAINSAW's released per-chain scores (see "
        "`domaino.paper_metrics`). Boundary precision, recall and MCC follow DeepDom, "
        "pooled over residues within +-20 of an inter-domain boundary."
    )
    lines.append("")
    lines.append(
        "| Method | IoU (length-weighted) | correct domains | NDO | boundary distance "
        "| precision +-20 | recall +-20 | MCC +-20 | count MAE |"
    )
    lines.append("|---" * 9 + "|")
    for group in ("all", "single_domain", "multidomain", "discontinuous"):
        for name, entry in result["methods"].items():
            row = entry["groups"].get(group, {})
            paper = row.get("paper_metrics")
            if not paper:
                continue
            lines.append(
                f"| {name} ({group.replace('_', ' ')}, n={row.get('chains')}) | "
                f"{paper['iou_length_weighted']} | {paper['proportion_correct']} | {paper['ndo']} | "
                f"{paper['boundary_distance']} | {paper['boundary_precision_20']} | "
                f"{paper['boundary_recall_20']} | {paper['boundary_mcc_20']} | "
                f"{row.get('domain_count_mae')} |"
            )
    lines.append("")

    lines.append("## By chain category, mean IoU")
    lines.append("")
    groups = ["all", "single_domain", "multidomain", "continuous", "discontinuous"]
    lines.append("| Method | " + " | ".join(g.replace("_", " ") for g in groups) + " |")
    lines.append("|---" * (len(groups) + 1) + "|")
    for name, entry in result["methods"].items():
        cells = []
        for group in groups:
            row = entry["groups"].get(group, {})
            value = row.get("mean_iou")
            count = row.get("chains")
            cells.append(f"{value} (n={count})" if value is not None else "—")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")

    agreement = result.get("ground_truth_agreement", {})
    if agreement.get("chains"):
        lines.append("## How comparable are the two ground truths")
        lines.append("")
        lines.append(
            f"On the {agreement['chains']} chains both cover, the two ground "
            f"truths agree on the domain count for "
            f"{agreement['same_domain_count']} "
            f"({100 * agreement['same_domain_count_pct']:.1f}%). Mean signed "
            f"difference in domain count, ours minus theirs: "
            f"{agreement['mean_signed_count_delta']}. Mean shape distance "
            f"{agreement['mean_shape_distance']}."
        )
        lines.append("")
        lines.append(
            "Their choppings index observed structure residues and ours index "
            "SEQRES, so each method is scored against the ground truth in its "
            "own coordinate space. These figures are what makes that defensible "
            "or not."
        )
        lines.append("")

    lines.append("## Caveats")
    lines.append("")
    for caveat in result["caveats"]:
        lines.append(f"- {caveat}")
    lines.append("")
    return "\n".join(lines)
