"""Write benchmark sequences, and read what the sequence-only parsers return.

A user of a domain parser supplies a sequence. Whether the method then predicts
a structure internally is its own business, so the comparison that matters to a
user puts every method that accepts a sequence in one table. Two published
methods qualify besides ours, and neither ships its answer in the form this
project scores, so each needs a reader:

**DCTdomain** (Iovino, Tang & Ye, Genome Research 2024) is published as a
domain-level embedding method for similarity search; the component benchmarked
here is RecCut, the domain cutter it runs on an ESM-2 contact map. Its output is
already a list of ranges, one line per protein::

    Q9VFJ2 3 1-62;63-130;131-196;

**DeepDom** (Jiang, Wang & Xu, PSB 2019) returns one score per residue, not
domains. Its training labels mark a window of +-20 residues around each true
boundary, so the score is a boundary probability: peaks in the profile are cuts,
and the domains are what lies between them. Turning a profile into domains needs
a threshold and a minimum domain length, and the choice changes the score, so
`tune` chooses them on a validation split and the benchmark never participates.

    PYTHONPATH=src python -m domaino.train.run_sequence_parsers fasta \
        --records data/processed/ecod_v296/chains.ecod.jsonl.gz \
        --members data/manifests/ecod_v296/splits/benchmark_ecod.txt \
        --out data/processed/ecod_v296/benchmark.fasta
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..data.schema import read_jsonl

Intervals = List[Tuple[int, int]]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# -- writing the input ------------------------------------------------------

def write_fasta(records_path: str, members: Iterable[str], out: str) -> int:
    wanted = set(members)
    written = 0
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for record in read_jsonl(records_path):
            if record.chain_id in wanted:
                handle.write(f">{record.chain_id}\n{record.sequence}\n")
                written += 1
    return written


# -- DCTdomain --------------------------------------------------------------

def read_dctdomain(path: str) -> Dict[str, Intervals]:
    """`<id> <n> 1-62;63-130;131-196;` -> domains, one continuous span each.

    RecCut's ranges are 1-based over the submitted sequence. A protein it leaves
    whole is written with a single range covering everything, which is a
    prediction of one domain and is read as such.
    """
    out: Dict[str, Intervals] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 3:
                continue
            domains: Intervals = []
            for piece in fields[2].split(";"):
                piece = piece.strip()
                if not piece:
                    continue
                head, _, tail = piece.partition("-")
                try:
                    domains.append((int(head), int(tail)))
                except ValueError:
                    continue
            if domains:
                out[fields[0]] = domains
    return out


# -- DeepDom ----------------------------------------------------------------

def read_profiles(path: str) -> Dict[str, List[float]]:
    """DeepDom's output: `>id_length` then one line of per-residue scores."""
    out: Dict[str, List[float]] = {}
    name: Optional[str] = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                # The writer appends `_<length>` to the identifier it was given.
                name = line[1:].rsplit("_", 1)[0]
            elif name is not None:
                out[name] = [float(v) for v in line.split()]
                name = None
    return out


def peaks(profile: Sequence[float], threshold: float, separation: int) -> List[int]:
    """Positions of the profile's maxima above `threshold`, greedily spaced.

    Taking every position above the threshold would cut a chain dozens of times
    inside one broad peak, so the highest-scoring position is taken first and
    everything within `separation` of it is suppressed, then the next.
    """
    candidates = sorted(
        (index for index, value in enumerate(profile) if value >= threshold),
        key=lambda index: profile[index], reverse=True,
    )
    chosen: List[int] = []
    for index in candidates:
        if all(abs(index - other) >= separation for other in chosen):
            chosen.append(index)
    return sorted(chosen)


def domains_from_profile(profile: Sequence[float], threshold: float,
                         min_length: int) -> Intervals:
    """A boundary profile -> domains, as the spans between the chosen cuts."""
    length = len(profile)
    if length < min_length:
        return []
    cuts = peaks(profile, threshold, min_length)
    out: Intervals = []
    start = 1
    for cut in cuts:
        end = cut  # the cut residue closes the preceding domain (1-based)
        if end - start + 1 >= min_length and length - end >= min_length:
            out.append((start, end))
            start = end + 1
    if length - start + 1 >= min_length:
        out.append((start, length))
    return out or [(1, length)]


def write_chopping(out: str, domains: Dict[str, Intervals]) -> int:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for name, spans in sorted(domains.items()):
            if spans:
                handle.write(f"{name}\t" + ",".join(f"{s}-{e}" for s, e in spans) + "\n")
    return sum(1 for spans in domains.values() if spans)


# -- tuning -----------------------------------------------------------------

def tune(profiles: Dict[str, List[float]], truth: Dict[str, List[Intervals]],
         thresholds: Sequence[float], lengths: Sequence[int]) -> Dict[str, object]:
    """Pick DeepDom's threshold and minimum length on a validation split.

    Scored with the same metric as everything else, so the setting chosen is the
    one that serves the method best under the measure it will be judged by.
    """
    from . import benchmark as bench

    best: Dict[str, object] = {"mean_iou": -1.0}
    shared = [c for c in truth if c in profiles]
    for threshold in thresholds:
        for min_length in lengths:
            rows = []
            for chain in shared:
                predicted = domains_from_profile(profiles[chain], threshold, min_length)
                rows.append(bench.BenchmarkRow(
                    chain_id=chain, length=len(profiles[chain]),
                    truth=truth[chain], predicted=[[span] for span in predicted]))
            scores = bench.score_rows(rows)
            value = float(scores["mean_iou"])
            if value > best["mean_iou"]:
                best = {"mean_iou": round(value, 4), "threshold": threshold,
                        "min_length": min_length, "chains": len(shared)}
    return best


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("fasta", help="write a split's sequences for a sequence parser")
    p.add_argument("--records", required=True)
    p.add_argument("--members", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("dctdomain", help="convert RecCut's .dom file")
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("deepdom", help="convert a boundary profile into domains")
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--min-length", type=int, default=40)

    p = sub.add_parser("tune-deepdom", help="choose the threshold on a validation split")
    p.add_argument("--predictions", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--members", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.stage == "fasta":
        with open(args.members, encoding="utf-8") as handle:
            members = handle.read().split()
        log(f"wrote {write_fasta(args.records, members, args.out)} sequences to {args.out}")
        return 0

    if args.stage == "dctdomain":
        domains = read_dctdomain(args.predictions)
        log(f"{write_chopping(args.out, domains)} chains written to {args.out}")
        return 0

    if args.stage == "deepdom":
        profiles = read_profiles(args.predictions)
        domains = {name: domains_from_profile(profile, args.threshold, args.min_length)
                   for name, profile in profiles.items()}
        log(f"{write_chopping(args.out, domains)} chains written to {args.out}")
        return 0

    profiles = read_profiles(args.predictions)
    with open(args.members, encoding="utf-8") as handle:
        wanted = set(handle.read().split())
    truth = {record.chain_id: [[s.as_tuple() for s in d.segments] for d in record.domains]
             for record in read_jsonl(args.records) if record.chain_id in wanted}
    best = tune(profiles, truth, [round(0.3 + 0.05 * i, 2) for i in range(13)],
                [30, 40, 50, 60])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(best, handle, indent=1)
    log(f"best on validation: {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
