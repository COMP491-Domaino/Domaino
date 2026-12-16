"""The segmentation metrics the published methods report, reproduced.

`metrics` scores with Domaino's own definitions. This module scores with the
definitions CHAINSAW, Merizo, UniDoc and DeepDom use, so a number can be put
beside theirs. They were fitted against CHAINSAW's released per-chain file,
`chainsaw_model_v3_on_cath1363_test.csv`, where every chain has a truth, a
prediction and the published scores (test_paper_metrics.py checks this):

  length_weighted_iou   their `iou` column, 1,355 of 1,357 chains exactly.
                        Greedy one-to-one matching, then the mean over true
                        domains weighted by domain length. Merizo describes
                        the same weighting.
  proportion_correct    their `proportion_correct_domains`, 1,355 of 1,357.
                        True domains matched at IoU >= 0.8, per chain.
  ndo                   their `ndo` column, all 1,357. Normalised domain
                        overlap (Tai et al. 2005), where residues the truth
                        leaves unassigned count against a predicted domain,
                        but residues the prediction leaves unassigned do not
                        count against a true one. (The function in their
                        repository penalises both and does not reproduce the
                        column they published.)
  boundary_distance     their `boundary_dist_score`, 1,345 of 1,357. The CASP7
                        boundary distance score: 8 points at the exact
                        residue down to 1 at seven away, divided by the larger
                        boundary count, so over-prediction costs.

`boundary_region_counts` follows DeepDom: each residue is a boundary or not,
within +-20 residues of a true inter-domain boundary, and precision, recall and
MCC are pooled over residues. Merizo reports a boundary MCC at +-20 too, but its
exact formula is in a supplement we do not have, so this is not claimed to
equal it.

Intervals are 1-based and inclusive, as everywhere in Domaino.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import metrics

Intervals = Sequence[Tuple[int, int]]
Domains = Sequence[Intervals]

BOUNDARY_WINDOW = 20


def length_weighted_iou(predicted: Domains, truth: Domains) -> Optional[float]:
    """Mean matched IoU over true domains, weighted by true domain length."""
    if not truth:
        return None
    matched = {ti: score for _, ti, score in metrics.match_domains(predicted, truth)}
    lengths = [len(metrics.residues(domain)) for domain in truth]
    total = sum(lengths)
    return sum(matched.get(i, 0.0) * n for i, n in enumerate(lengths)) / total if total else None


def proportion_correct(predicted: Domains, truth: Domains, threshold: float = 0.8) -> Optional[float]:
    """Share of true domains matched at IoU >= `threshold`."""
    if not truth:
        return None
    matched = {ti: score for _, ti, score in metrics.match_domains(predicted, truth)}
    return sum(matched.get(i, 0.0) >= threshold for i in range(len(truth))) / len(truth)


def ndo(predicted: Domains, truth: Domains) -> Optional[float]:
    """Normalised domain overlap, at most 1; a wrong split or merge lowers it."""
    true_sets = [metrics.residues(d) for d in truth]
    pred_sets = [metrics.residues(d) for d in predicted]
    total = sum(len(t) for t in true_sets)
    if not total:
        return None
    if not pred_sets:
        return 0.0
    assigned = set().union(*true_sets)
    overlap = [[len(p & t) for t in true_sets] for p in pred_sets]
    score = 0.0
    for row, p in zip(overlap, pred_sets):
        best = max(row)
        score += best - (sum(row) + len(p - assigned) - best)
    for column in zip(*overlap):
        best = max(column)
        score += best - (sum(column) - best)
    return score / 2 / total


def _segment_bounds(domains: Domains) -> Set[int]:
    """Start and one-past-end of every contiguous run of each domain."""
    bounds: Set[int] = set()
    for domain in domains:
        residues = sorted(metrics.residues(domain))
        if not residues:
            continue
        bounds.update((residues[0], residues[-1] + 1))
        for left, right in zip(residues, residues[1:]):
            if right - left > 1:
                bounds.update((left + 1, right))
    return bounds


def boundary_distance(predicted: Domains, truth: Domains, length: int) -> Optional[float]:
    """CASP7 domain boundary distance score."""
    true_bounds = _segment_bounds(truth)
    if not true_bounds:
        return None
    pred_bounds = _segment_bounds(predicted)
    assigned = set().union(*(metrics.residues(d) for d in truth))
    linker = set(range(1, length + 1)) - assigned
    anchors = true_bounds | linker
    points = []
    for bound in pred_bounds:
        distance = min(abs(anchor - bound) for anchor in anchors)
        if distance < 8:
            points.append(8 - distance)
    # Extra boundaries that cannot be mapped to a real one earn nothing.
    points = sorted(points)[-len(true_bounds):]
    return sum(points) / (8 * max(len(pred_bounds), len(true_bounds)))


def inter_domain_boundaries(domains: Domains) -> List[float]:
    """Midpoints of the gaps between neighbouring segments of different domains."""
    segments = sorted((start, end, index) for index, domain in enumerate(domains) for start, end in domain)
    return [(left[1] + right[0]) / 2 for left, right in zip(segments, segments[1:]) if left[2] != right[2]]


def boundary_region_counts(predicted: Domains, truth: Domains, length: int,
                           window: int = BOUNDARY_WINDOW) -> Dict[str, int]:
    """Residue counts for DeepDom's boundary precision, recall and MCC."""
    def near(boundaries: List[float]) -> List[bool]:
        return [any(abs(position - b) <= window for b in boundaries) for position in range(1, length + 1)]

    actual = near(inter_domain_boundaries(truth))
    called = near(inter_domain_boundaries(predicted))
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for a, c in zip(actual, called):
        counts["tp" if a and c else "fp" if c else "fn" if a else "tn"] += 1
    return counts


def boundary_scores(counts: Iterable[Dict[str, int]]) -> Dict[str, Optional[float]]:
    """Precision, recall and MCC from pooled residue counts."""
    tp = fp = fn = tn = 0
    for row in counts:
        tp, fp, fn, tn = tp + row["tp"], fp + row["fp"], fn + row["fn"], tn + row["tn"]
    denominator = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "boundary_precision_20": round(tp / (tp + fp), 4) if tp + fp else None,
        "boundary_recall_20": round(tp / (tp + fn), 4) if tp + fn else None,
        "boundary_mcc_20": round((tp * tn - fp * fn) / denominator, 4) if denominator else None,
    }


def score_chains(rows: Sequence[Tuple[Domains, Domains, int]]) -> Dict[str, Optional[float]]:
    """Every metric averaged over chains; `rows` hold (predicted, truth, length)."""
    def mean(values: Iterable[Optional[float]]) -> Optional[float]:
        kept = [v for v in values if v is not None]
        return round(sum(kept) / len(kept), 4) if kept else None

    out: Dict[str, Optional[float]] = {
        "iou_length_weighted": mean(length_weighted_iou(p, t) for p, t, _ in rows),
        "proportion_correct": mean(proportion_correct(p, t) for p, t, _ in rows),
        "ndo": mean(ndo(p, t) for p, t, _ in rows),
        "boundary_distance": mean(boundary_distance(p, t, n) for p, t, n in rows),
    }
    out.update(boundary_scores(boundary_region_counts(p, t, n) for p, t, n in rows))
    return out
