"""Remove TED pretraining chains related to any CATH evaluation sequence.

    PYTHONPATH=src python -m domaino.data.clean_ted \
        --ted-records data/processed/ted_pretrain_v2/chains.ted.jsonl.gz \
        --ted-manifest data/manifests/ted_pretrain_v2 \
        --out data/manifests/ted_pretrain_v3

`ted_pretrain`'s leakage stage searches TED against the evaluation sequences and
keeps MMseqs2's default of 300 candidates per query, so a TED protein from a
very large family can miss its evaluation relative: an independent search in the
other direction found 1,103 such chains among 1,000,000, touching 543 of the
2,296 benchmark sequences. This repeats the search in both directions with a far
larger candidate limit, against dataset_v3's validation, test and benchmark
sequences, and writes filtered split lists. Records and embedding caches are
reused as they are: only the split lists change, so nothing is re-embedded.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from typing import List, Optional, Sequence, Set, Tuple

from .clean_splits import digest, log, related_pairs, search, write_fasta
from .schema import read_jsonl

EVALUATION = ("validation", "test", "benchmark_chainsaw")


def drop_related(chains: Sequence[str], pairs: Set[Tuple[str, str]], evaluation: Set[str]) -> List[str]:
    """Chains not paired with any evaluation sequence id."""
    tainted = set()
    for left, right in pairs:
        if left in evaluation and right not in evaluation:
            tainted.add(right)
        elif right in evaluation and left not in evaluation:
            tainted.add(left)
    return [chain for chain in chains if chain not in tainted]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ted-records", required=True)
    parser.add_argument("--ted-manifest", required=True)
    parser.add_argument("--cath-records", default="data/processed/dataset_v2/chains.cath.jsonl.gz")
    parser.add_argument("--cath-manifest", default="data/manifests/dataset_v3")
    parser.add_argument("--out", required=True)
    parser.add_argument("--work", default="data/processed/dataset_v3/clean_ted_work")
    parser.add_argument("--min-identity", type=float, default=0.3)
    parser.add_argument("--min-aligned", type=int, default=50)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--threads", type=int, default=8)
    # Per query; above the size of the evaluation set, so nothing is cut off.
    parser.add_argument("--max-seqs", type=int, default=20000)
    args = parser.parse_args(argv)
    if os.path.abspath(args.ted_manifest) == os.path.abspath(args.out):
        raise SystemExit("--out must differ from --ted-manifest")
    os.makedirs(args.work, exist_ok=True)

    members = {}
    for split in EVALUATION:
        with open(os.path.join(args.cath_manifest, "splits", f"{split}.txt")) as handle:
            for chain in handle.read().split():
                members[chain] = split
    evaluation = {}
    for record in read_jsonl(args.cath_records):
        if record.chain_id in members and record.sequence:
            evaluation[digest(record.sequence)] = record.sequence
    eval_fasta = os.path.join(args.work, "evaluation.fasta")
    write_fasta(eval_fasta, evaluation)

    ted_fasta = os.path.join(args.work, "ted.fasta")
    identical = {}
    count = 0
    with gzip.open(args.ted_records, "rt") as handle, open(ted_fasta, "wt") as out:
        for line in handle:
            row = json.loads(line)
            out.write(f">{row['chain_id']}\n{row['sequence']}\n")
            count += 1
            key = digest(row["sequence"])
            if key in evaluation:
                identical[row["chain_id"]] = key
    log(f"{len(evaluation):,} evaluation sequences, {count:,} TED chains, "
        f"{len(identical)} identical to an evaluation sequence")

    hits = []
    for query, target in ((ted_fasta, eval_fasta), (eval_fasta, ted_fasta)):
        hits += search(args.mmseqs, query, target,
                       os.path.join(args.work, f"{os.path.basename(query)}-{os.path.basename(target)}.m8"),
                       args)
    pairs = related_pairs(hits, args.min_identity, args.min_aligned)
    pairs |= {tuple(sorted(p)) for p in identical.items()}  # type: ignore[misc]
    log(f"{len(pairs):,} related TED-evaluation pairs")

    os.makedirs(os.path.join(args.out, "splits"), exist_ok=True)
    counts = {}
    for split in ("train", "validation"):
        with open(os.path.join(args.ted_manifest, "splits", f"{split}.txt")) as handle:
            chains = handle.read().split()
        kept = drop_related(chains, pairs, set(evaluation))
        with open(os.path.join(args.out, "splits", f"{split}.txt"), "wt") as handle:
            handle.writelines(f"{chain}\n" for chain in kept)
        counts[split] = {"source": len(chains), "kept": len(kept), "dropped": len(chains) - len(kept)}
    summary = {"source": args.ted_manifest, "against": args.cath_manifest,
               "rule": {"min_identity": args.min_identity, "min_aligned": args.min_aligned},
               "pairs": len(pairs), "splits": counts}
    with open(os.path.join(args.out, "clean_summary.json"), "wt") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
