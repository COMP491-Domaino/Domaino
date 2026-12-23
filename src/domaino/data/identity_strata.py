"""How close each benchmark sequence is to the data a method was trained on.

    PYTHONPATH=src python -m domaino.data.identity_strata \
        --records data/processed/ecod_v296/chains.ecod.jsonl.gz \
        --members data/manifests/ecod_v296/splits/benchmark_ecod.txt \
        --against ours=data/processed/dataset_v5/chains.jsonl.gz:data/manifests/dataset_v5/splits/train.txt \
        --against cath43=data/processed/dataset_v2/chains.cath.jsonl.gz \
        --out data/manifests/ecod_v296/strata_benchmark_ecod.json

The benchmark keeps homologues rather than deleting them (see
`domaino.data.ecod_benchmark`), so the report has to say how much of each result
could be recall. For every benchmark sequence this records the highest sequence
identity to each named reference set, over alignments of at least
`--min-aligned` residues, and bins it:

    <30%   no detectable relative: what generalisation actually costs
    30-50% a remote relative
    50-90% a close relative, often another member of the same family
    >=90%  the same protein, solved before and already classified

A time cutoff alone does not make a benchmark novel -- most new PDB entries are
re-solved known proteins -- so these strata are what make the comparison
readable. Pointing `--against` at each method's own training source shows
whether anyone's advantage is larger than anyone else's.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from .clean_splits import log, write_fasta
from .schema import read_jsonl

BINS: Tuple[Tuple[str, float], ...] = (("<30%", 0.30), ("30-50%", 0.50), ("50-90%", 0.90), (">=90%", 1.01))


def sequences_of(records_path: str, members_path: Optional[str] = None) -> Dict[str, str]:
    """``chain_id -> sequence`` for a records file, optionally one split of it."""
    members = None
    if members_path:
        with open(members_path, encoding="utf-8") as handle:
            members = set(handle.read().split())
    out: Dict[str, str] = {}
    for record in read_jsonl(records_path):
        if not record.sequence:
            continue
        if members is not None and record.chain_id not in members:
            continue
        out[record.chain_id] = record.sequence
    return out


def best_identity(hits_path: str, min_aligned: int) -> Dict[str, float]:
    """Highest identity per query over alignments of at least `min_aligned`."""
    best: Dict[str, float] = collections.defaultdict(float)
    with open(hits_path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4:
                continue
            query, identity, aligned = fields[0], float(fields[2]), int(fields[3])
            if aligned >= min_aligned and identity > best[query]:
                best[query] = identity
    return dict(best)


def stratum(identity: float) -> str:
    for name, upper in BINS:
        if identity < upper:
            return name
    return BINS[-1][0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", required=True)
    parser.add_argument("--members", default=None, help="split list of the chains to measure")
    parser.add_argument("--against", action="append", required=True, metavar="NAME=RECORDS[:MEMBERS]",
                        help="a reference set to measure against; repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", default=None, help="scratch directory for the searches")
    parser.add_argument("--min-aligned", type=int, default=50)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)

    work = args.work or os.path.join(os.path.dirname(args.out) or ".", "strata_work")
    os.makedirs(work, exist_ok=True)
    queries = sequences_of(args.records, args.members)
    log(f"{len(queries)} chains to measure")
    query_fasta = os.path.join(work, "queries.fasta")
    write_fasta(query_fasta, queries)

    result: Dict[str, Dict[str, object]] = {}
    per_chain: Dict[str, Dict[str, float]] = {chain: {} for chain in queries}
    for spec in args.against:
        name, _, source = spec.partition("=")
        if not source:
            parser.error(f"--against expects NAME=RECORDS[:MEMBERS], got {spec!r}")
        records_path, _, members_path = source.partition(":")
        targets = sequences_of(records_path, members_path or None)
        log(f"{name}: {len(targets)} reference sequences")
        target_fasta = os.path.join(work, f"{name}.fasta")
        write_fasta(target_fasta, targets)
        hits = os.path.join(work, f"hits_{name}.m8")
        subprocess.run(
            [args.mmseqs, "easy-search", query_fasta, target_fasta, hits, os.path.join(work, f"tmp_{name}"),
             "-s", "7.5", "-e", "1e-3", "--min-seq-id", "0.0", "--max-seqs", "2000",
             "--threads", str(args.threads), "-v", "1",
             "--format-output", "query,target,fident,alnlen,evalue"],
            check=True)
        best = best_identity(hits, args.min_aligned)
        counts: collections.Counter = collections.Counter()
        for chain in queries:
            identity = best.get(chain, 0.0)
            per_chain[chain][name] = round(identity, 4)
            counts[stratum(identity)] += 1
        result[name] = {
            "reference_sequences": len(targets),
            "strata": {name_: counts[name_] for name_, _ in BINS},
        }
        log(f"{name}: " + ", ".join(f"{k} {v}" for k, v in result[name]["strata"].items()))  # type: ignore[union-attr]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"chains": len(queries), "min_aligned": args.min_aligned,
                   "summary": result, "max_identity": per_chain}, handle, indent=1)
    log(f"wrote {args.out}")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
