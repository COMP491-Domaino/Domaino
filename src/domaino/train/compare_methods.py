"""Score every domain parser on the ECOD benchmark with one metric code path.

    PYTHONPATH=src python -m domaino.train.compare_methods \
        --records data/processed/ecod_v296/chains.ecod.jsonl.gz \
        --members data/manifests/ecod_v296/splits/benchmark_ecod.txt \
        --strata data/manifests/ecod_v296/strata_benchmark_ecod.json \
        --method "Chainsaw=chainsaw:structure:data/processed/ecod_v296/results/chainsaw.tsv" \
        --method "Domaino T4.6=domaino:sequence + AlphaFold:.../predictions.json" \
        --method "One domain per chain=baseline:none:" \
        --out reports/benchmarks/ecod_v296

Each method is read from whatever its own tool writes, converted to this
project's convention (1-based inclusive intervals into the SEQRES sequence) and
scored by `benchmark.grouped_scores` plus `paper_metrics`, so no number in the
table comes from a different definition than its neighbour.

`domaino.data.benchmark_structures` writes the structures these tools read with
`label_seq_id` as the residue number, which is the SEQRES index, so a structure
method's answer needs no coordinate conversion either.

Every table is also broken down by `--strata`, the highest sequence identity
each benchmark chain has to a method's training source
(`domaino.data.identity_strata`): a time cutoff alone does not make a chain
novel, and the <30% stratum is where generalisation is actually measured.
Several seeds of one model are given as repeated paths and reported as a mean
with its standard deviation.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..data.schema import read_jsonl
from . import benchmark as bench

Intervals = List[Tuple[int, int]]


def log(message: str) -> None:
    print(message, flush=True)


def parse_chopping(text: str) -> List[Intervals]:
    """``12-80_120-140,150-200`` -> two domains, the first discontinuous."""
    domains: List[Intervals] = []
    for piece in text.split(","):
        piece = piece.strip()
        if not piece or piece.upper() == "NULL":
            continue
        segments: Intervals = []
        for segment in piece.split("_"):
            if not segment:
                continue
            head, _, tail = segment.partition("-")
            try:
                start, end = int(head), int(tail or head)
            except ValueError:
                segments = []
                break
            segments.append((start, end))
        if segments:
            domains.append(sorted(segments))
    return domains


def read_chainsaw(path: str) -> Dict[str, List[Intervals]]:
    out: Dict[str, List[Intervals]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if not fields or fields[0] in ("chain_id", ""):
                continue
            name = os.path.basename(fields[0])
            name = name[:-4] if name.endswith(".pdb") else name
            out[name] = parse_chopping(fields[4] if len(fields) > 4 else "")
    return out


def read_merizo(path: str) -> Dict[str, List[Intervals]]:
    out: Dict[str, List[Intervals]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 8 and fields[0].endswith(".pdb"):
                out[os.path.basename(fields[0])[:-4]] = parse_chopping(fields[7])
    return out


def read_domaino(path: str) -> Dict[str, List[Intervals]]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return {chain: [[tuple(s) for s in domain] for domain in entry["domains"]]
            for chain, entry in payload.items()}


def read_tsv_chopping(path: str) -> Dict[str, List[Intervals]]:
    """``<chain id>\\t<chopping>`` per line: what the simpler tools are wrapped to write."""
    out: Dict[str, List[Intervals]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 2 and fields[0] not in ("chain_id", ""):
                name = os.path.basename(fields[0])
                out[name[:-4] if name.endswith(".pdb") else name] = parse_chopping(fields[1])
    return out


READERS = {"chainsaw": read_chainsaw, "merizo": read_merizo, "domaino": read_domaino,
           "tsv": read_tsv_chopping}


def to_sequence_numbers(predictions: Dict[str, List[Intervals]],
                        index: Dict[str, List[int]]) -> Dict[str, List[Intervals]]:
    """Turn answers numbered 1..n over the residues given into sequence positions.

    Each reported segment's two ends are mapped through the order the structure
    file was written in, which keeps the number of segments the method reported:
    a residue the experiment did not resolve stays inside the domain that
    surrounds it, exactly as ECOD's ranges treat it, instead of splitting one
    domain into several.

    Needed only by a tool that renumbers what it is given. Chainsaw's
    documentation says it uses "residue consecutive indexing starting from 1",
    but it echoes the residue numbers of the file it read, and
    `domaino.data.benchmark_structures` writes those as `label_seq_id`, so its
    answers are already sequence positions: on 7,760 of the 9,939 gapped
    benchmark chains its chopping ends past the number of resolved residues,
    which consecutive numbering cannot do. Merizo behaves the same way. Check a
    new tool the same way before passing `+consecutive`; using it where it is
    not wanted shifts every boundary by the size of the leading gap.
    """
    out: Dict[str, List[Intervals]] = {}
    for chain, domains in predictions.items():
        numbers = index.get(chain)
        if not numbers:
            continue
        converted: List[Intervals] = []
        for domain in domains:
            segments: Intervals = []
            for start, end in domain:
                if start > len(numbers):
                    continue
                first = numbers[max(start, 1) - 1]
                last = numbers[min(end, len(numbers)) - 1]
                if last >= first:
                    segments.append((first, last))
            if segments:
                converted.append(sorted(segments))
        out[chain] = converted
    return out


def flatten(scores: Dict[str, Any]) -> Dict[str, Any]:
    """`score_rows` output with the published methods' metrics lifted alongside ours."""
    out = {k: v for k, v in scores.items() if isinstance(v, (int, float))}
    for key, value in (scores.get("paper_metrics") or {}).items():
        if isinstance(value, (int, float)):
            out[key] = value
    return out


def mean_sd(values: Sequence[Optional[float]]) -> Optional[List[float]]:
    present = [v for v in values if v is not None]
    if not present:
        return None
    if len(present) == 1:
        return [round(present[0], 4), 0.0]
    return [round(statistics.mean(present), 4), round(statistics.stdev(present), 4)]


# The order a reader wants them in: the whole benchmark, then the groups where
# the number says something a one-domain guess cannot, then the identity strata.
TABLE_ORDER = ("group:all", "group:single_domain", "group:multidomain",
               "group:discontinuous", "group:continuous", "identity:<30%",
               "identity:30-50%", "identity:50-90%", "identity:>=90%")
COLUMNS = (("mean_iou", "IoU", 3), ("iou_length_weighted", "IoU (length-weighted)", 3),
           ("ndo", "NDO", 3), ("pct_correct_at_080", "Domains correct", 3),
           ("domain_count_exact", "Domain count exact", 3),
           ("domains_predicted", "Domains predicted", 0), ("domains_true", "Domains true", 0))


def write_markdown(result: Dict[str, Any], path: str) -> None:
    """The same numbers as a table per group, for a report or a slide."""
    lines = [f"# Domain parsers on {result['benchmark']} ({result['chains']} chains)", "",
             f"Ground truth: {result['ground_truth']}. A method is scored on the chains it "
             "answered; `Chains` says how many those were.", ""]
    for key in TABLE_ORDER:
        present = [(name, method) for name, method in result["methods"].items()
                   if key in method["scores"]]
        if not present:
            continue
        lines.append(f"## {key.replace('group:', '').replace('identity:', 'identity ')}")
        lines.append("| Method | Input | Runs | Chains | "
                     + " | ".join(label for _, label, _ in COLUMNS) + " |")
        lines.append("|" + "---|" * (4 + len(COLUMNS)))
        for name, method in present:
            scores = method["scores"][key]
            cells = []
            for field, _, digits in COLUMNS:
                value = scores.get(field)
                if value is None:
                    cells.append("n/a")
                    continue
                mean, deviation = value[0], value[1]
                cells.append(f"{mean:.{digits}f}" + (f" ± {deviation:.{digits}f}"
                                                     if deviation else ""))
            chains = scores.get("chains") or [0, 0]
            lines.append(f"| {name} | {method['input']} | {method['runs']} | "
                         f"{int(chains[0])} | " + " | ".join(cells) + " |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", required=True)
    parser.add_argument("--members", required=True)
    parser.add_argument("--strata", default=None)
    parser.add_argument("--index", default=None,
                        help="residue_index.json from domaino.data.benchmark_structures; needed for "
                             "methods that number the residues they were given consecutively")
    parser.add_argument("--stratum-against", default="ours",
                        help="which reference set in the strata file to break the tables down by")
    parser.add_argument("--method", action="append", required=True,
                        metavar="NAME=KIND:INPUT:PATH[,PATH...]",
                        help="KIND is one of " + ", ".join(sorted(READERS)) + " or baseline")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    with open(args.members, encoding="utf-8") as handle:
        wanted = set(handle.read().split())
    truth: Dict[str, List[Intervals]] = {}
    lengths: Dict[str, int] = {}
    for record in read_jsonl(args.records):
        if record.chain_id in wanted:
            truth[record.chain_id] = [[s.as_tuple() for s in d.segments] for d in record.domains]
            lengths[record.chain_id] = record.length
    log(f"{len(truth)} benchmark chains")

    index: Dict[str, List[int]] = {}
    if args.index:
        with open(args.index, encoding="utf-8") as handle:
            index = {c: list(map(int, v)) for c, v in json.load(handle).items()}
        log(f"residue order known for {len(index)} chains")

    strata: Dict[str, str] = {}
    if args.strata:
        with open(args.strata, encoding="utf-8") as handle:
            payload = json.load(handle)
        from ..data.identity_strata import stratum
        for chain, against in payload.get("max_identity", {}).items():
            if args.stratum_against in against:
                strata[chain] = stratum(against[args.stratum_against])
        log(f"identity strata against {args.stratum_against}: "
            + json.dumps(dict(collections.Counter(strata.values()))))

    methods: Dict[str, Dict[str, Any]] = {}
    for spec in args.method:
        name, _, rest = spec.partition("=")
        kind, _, rest = rest.partition(":")
        inputs, _, paths = rest.partition(":")
        consecutive = kind.endswith("+consecutive")
        kind = kind[: -len("+consecutive")] if consecutive else kind
        if kind != "baseline" and kind not in READERS:
            parser.error(f"unknown method kind {kind!r}")
        if consecutive and not index:
            parser.error(f"{name}: numbering is consecutive, so --index is required")
        runs: List[Dict[str, List[Intervals]]] = []
        if kind == "baseline":
            runs = [{chain: [[(1, lengths[chain])]] for chain in truth}]
        else:
            for path in [p for p in paths.split(",") if p]:
                predictions = READERS[kind](path)
                if consecutive:
                    predictions = to_sequence_numbers(predictions, index)
                runs.append(predictions)
        if not runs:
            parser.error(f"{name}: no predictions given")

        scored: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        covered = 0
        for predictions in runs:
            shared = [c for c in sorted(truth) if c in predictions]
            covered = max(covered, len(shared))
            rows = [bench.BenchmarkRow(chain_id=c, length=lengths[c], truth=truth[c],
                                       predicted=predictions[c]) for c in shared]
            for group, members in bench.grouped_scores(rows).items():
                scored[f"group:{group}"].append(flatten(members))
            if strata:
                by_stratum: Dict[str, List[bench.BenchmarkRow]] = collections.defaultdict(list)
                for row in rows:
                    by_stratum[strata.get(row.chain_id, "unknown")].append(row)
                for stratum_name, members in by_stratum.items():
                    scored[f"identity:{stratum_name}"].append(flatten(bench.score_rows(members)))
        summary: Dict[str, Any] = {}
        for key, runs_scores in scored.items():
            keys = {k for one in runs_scores for k, v in one.items() if isinstance(v, (int, float))}
            summary[key] = {"chains": runs_scores[0].get("chains")}
            summary[key].update({k: mean_sd([one.get(k) for one in runs_scores]) for k in sorted(keys)})
        methods[name] = {"input": inputs, "runs": len(runs), "scored_chains": covered,
                         "missing": len(truth) - covered, "scores": summary}
        head = summary.get("group:all", {})
        log(f"{name}: {covered} chains, IoU {head.get('mean_iou')}, "
            f"length-weighted {head.get('iou_length_weighted')}")

    os.makedirs(args.out, exist_ok=True)
    result = {"benchmark": os.path.basename(args.members), "chains": len(truth),
              "ground_truth": "ECOD, PDB entries deposited after every method's training data",
              "methods": methods}
    with open(os.path.join(args.out, "comparison.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    write_markdown(result, os.path.join(args.out, "comparison.md"))
    log(f"wrote {os.path.join(args.out, 'comparison.json')} and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
