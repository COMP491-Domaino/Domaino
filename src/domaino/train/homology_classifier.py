"""Label a domain by copying the CATH code of its closest known domain.

This is the baseline the learned classifier has to beat. Any examiner will ask
it: if a predicted domain can be matched to a training domain by sequence
alone, why learn a 1,900-way softmax at all? The honest answer has to be a
number, so this runs the comparison.

    PYTHONPATH=src python -m domaino.train.homology_classifier \
        --records data/processed/dataset_v2/chains.cath.jsonl.gz \
        --train-members data/manifests/dataset_v3/splits/train.txt \
        --eval-members data/manifests/dataset_v3/splits/validation.txt \
        --out reports/benchmarks/homology_classifier

A domain's sequence is its segments concatenated, which is how CATH defines a
domain's sequence, so a discontinuous domain is searched as the one piece it
is. MMseqs2 returns the best hit per evaluation domain and its CATH code is
transferred whole; accuracy is then reported per level and per identity bin,
because transfer is nearly free above 50% identity and the twilight zone below
30% is the only place a learned model can earn its keep.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

from ..data.schema import read_jsonl

LEVELS = ("C", "A", "T", "H")
# The bins `domaino.data.identity_strata` uses, so the two tables line up.
BINS = ((90.0, ">=90%"), (50.0, "50-90%"), (30.0, "30-50%"), (0.0, "<30%"))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def domain_sequence(sequence: str, segments) -> str:
    """A domain's residues, its segments concatenated in order."""
    return "".join(sequence[start - 1:end] for start, end in segments)


def code_of(label) -> Optional[Tuple[str, ...]]:
    """A CathLabel as the (C, A, T, H) strings, or None when it has no H."""
    if label is None:
        return None
    values = (label.c, label.a, label.t, label.h)
    if any(v is None for v in values):
        return None
    return tuple(str(v) for v in values)


def collect(records_path: str, members: Dict[str, str]) -> Dict[str, List[Tuple[str, str, Tuple[str, ...]]]]:
    """Per split name: (domain id, sequence, CATH code) for every labelled domain."""
    out: Dict[str, List[Tuple[str, str, Tuple[str, ...]]]] = collections.defaultdict(list)
    for record in read_jsonl(records_path):
        split = members.get(record.chain_id)
        if split is None:
            continue
        for index, domain in enumerate(record.domains, start=1):
            code = code_of(domain.cath)
            if code is None:
                continue
            segments = [s.as_tuple() for s in domain.segments]
            sequence = domain_sequence(record.sequence, segments)
            if len(sequence) < 10:
                continue
            out[split].append((f"{record.chain_id}_{index}", sequence, code))
    return out


def write_fasta(path: str, domains: Sequence[Tuple[str, str, Tuple[str, ...]]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for name, sequence, _ in domains:
            handle.write(f">{name}\n{sequence}\n")


def best_hits(query_fasta: str, target_fasta: str, work: str, mmseqs: str,
              sensitivity: float, max_evalue: float) -> Dict[str, Tuple[str, float]]:
    """Best target per query: (target name, percent identity)."""
    hits = os.path.join(work, "hits.m8")
    command = [
        mmseqs, "easy-search", query_fasta, target_fasta, hits,
        os.path.join(work, "tmp"),
        "-s", str(sensitivity), "-e", str(max_evalue),
        "--max-seqs", "50", "--threads", str(os.cpu_count() or 8),
        "--format-output", "query,target,fident,bits",
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    best: Dict[str, Tuple[str, float, float]] = {}
    with open(hits, encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                continue
            query, target, identity, bits = fields[0], fields[1], float(fields[2]), float(fields[3])
            if query not in best or bits > best[query][2]:
                best[query] = (target, identity * 100.0, bits)
    return {q: (t, i) for q, (t, i, _) in best.items()}


def bin_of(identity: float) -> str:
    for threshold, name in BINS:
        if identity >= threshold:
            return name
    return "<30%"


def score(evaluation, training, hits) -> Dict[str, object]:
    """Accuracy per level overall and per identity bin, plus coverage."""
    labels = {name: code for name, _, code in training}
    per_bin: Dict[str, Dict[str, int]] = collections.defaultdict(collections.Counter)
    totals: Dict[str, int] = collections.Counter()
    for name, _, truth in evaluation:
        totals["domains"] += 1
        hit = hits.get(name)
        if hit is None:
            totals["no_hit"] += 1
            per_bin["no hit"]["domains"] += 1
            continue
        target, identity = hit
        predicted = labels.get(target)
        if predicted is None:
            totals["no_hit"] += 1
            continue
        totals["with_hit"] += 1
        group = bin_of(identity)
        per_bin[group]["domains"] += 1
        for depth, level in enumerate(LEVELS, start=1):
            if predicted[:depth] == truth[:depth]:
                totals[level] += 1
                per_bin[group][level] += 1

    def table(counts: Dict[str, int], denominator: int) -> Dict[str, float]:
        return {level: round(counts.get(level, 0) / denominator, 4) if denominator else 0.0
                for level in LEVELS}

    domains = totals["domains"]
    return {
        "domains": domains,
        "with_hit": totals["with_hit"],
        "coverage": round(totals["with_hit"] / domains, 4) if domains else 0.0,
        # Accuracy over every evaluation domain: a domain with no hit counts as
        # a miss, exactly as the classifier's abstention does.
        "accuracy_all": table(totals, domains),
        "accuracy_with_hit": table(totals, totals["with_hit"]),
        "by_identity": {
            group: {"domains": counts["domains"], **table(counts, counts["domains"])}
            for group, counts in sorted(per_bin.items())
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True)
    parser.add_argument("--train-members", required=True)
    parser.add_argument("--eval-members", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mmseqs", default=os.path.expanduser("~/.conda/envs/domaino/bin/mmseqs"))
    parser.add_argument("--sensitivity", type=float, default=7.5)
    parser.add_argument("--max-evalue", type=float, default=1e-3)
    parser.add_argument("--keep-work", default=None,
                        help="directory to keep the FASTAs and hit table in")
    parser.add_argument("--per-domain", default=None,
                        help="also write one JSON line per evaluation domain, so a "
                             "model's own prediction for the same domain can be "
                             "joined to it (see train.retrieval_classifier)")
    args = parser.parse_args(argv)

    members: Dict[str, str] = {}
    for split, path in (("train", args.train_members), ("evaluation", args.eval_members)):
        with open(path, encoding="utf-8") as handle:
            for chain in handle.read().split():
                members[chain] = split
    domains = collect(args.records, members)
    training, evaluation = domains["train"], domains["evaluation"]
    log(f"{len(training)} labelled training domains, {len(evaluation)} to label")
    if not training or not evaluation:
        parser.error("one of the splits has no labelled domain")

    work = args.keep_work or tempfile.mkdtemp(prefix="homology-")
    os.makedirs(work, exist_ok=True)
    query_fasta = os.path.join(work, "evaluation.fasta")
    target_fasta = os.path.join(work, "training.fasta")
    write_fasta(query_fasta, evaluation)
    write_fasta(target_fasta, training)
    log("searching with MMseqs2")
    hits = best_hits(query_fasta, target_fasta, work, args.mmseqs,
                     args.sensitivity, args.max_evalue)
    log(f"{len(hits)} of {len(evaluation)} domains have a hit")

    result = {
        "task": "CATH labels transferred from the closest training domain",
        "records": os.path.basename(args.records),
        "train_members": os.path.basename(args.train_members),
        "eval_members": os.path.basename(args.eval_members),
        "search": {"tool": "mmseqs2 easy-search", "sensitivity": args.sensitivity,
                   "max_evalue": args.max_evalue},
        **score(evaluation, training, hits),
    }
    if args.per_domain:
        labels = {name: code for name, _, code in training}
        os.makedirs(os.path.dirname(args.per_domain) or ".", exist_ok=True)
        with open(args.per_domain, "w", encoding="utf-8") as handle:
            for name, _, truth in evaluation:
                hit = hits.get(name)
                target, identity = hit if hit else (None, None)
                handle.write(json.dumps({
                    "domain": name,
                    "truth": list(truth),
                    "target": target,
                    "identity": identity,
                    "stratum": bin_of(identity) if identity is not None else "no hit",
                    "transferred": list(labels[target]) if target in labels else None,
                }) + "\n")
        log(f"wrote {args.per_domain}")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "homology_transfer.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    log(f"wrote {path}")
    for level in LEVELS:
        log(f"  {level}: {result['accuracy_all'][level]:.4f} over all domains, "
            f"{result['accuracy_with_hit'][level]:.4f} over the {result['with_hit']} with a hit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
