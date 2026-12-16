"""Homology-clean split lists derived from an existing dataset version.

    PYTHONPATH=src python -m domaino.data.clean_splits \
        --source data/manifests/dataset_v2 --out data/manifests/dataset_v3

dataset_v2 keeps CATH S35 clusters apart between partitions, but that does not
make them free of relatives: S35 is a domain-level clustering with a coverage
requirement, unclassified domains carry no cluster, and the split is made per
chain, so the same sequence can even land in two partitions. Measured with
MMseqs2, 46% of the scored Chainsaw chains had a training sequence at >= 30%
identity over >= 50 residues.

Two sequences are *related* here when they are identical, or when MMseqs2 aligns
them at `--min-identity` or better over at least `--min-aligned` residues (the
rule `ted_pretrain` filters TED sets with). Searches run in both directions and
the results are merged, because prefilter sensitivity depends on direction.

  train       drops every sequence related to a Chainsaw benchmark sequence
  validation  keeps sequences related to no remaining training sequence and no
              benchmark sequence
  test        as validation, and related to no kept validation sequence either
  benchmark   unchanged

Validation and test list one chain per distinct sequence, so redundant proteins
do not count many times. Training lists every chain of a kept sequence. The
source manifest is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

SPLITS = ("train", "validation", "test", "benchmark_chainsaw")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def digest(sequence: str) -> str:
    return hashlib.md5(sequence.encode()).hexdigest()


def related_pairs(hits: Iterable[Tuple[str, str, float, int]], min_identity: float,
                  min_aligned: int) -> Set[Tuple[str, str]]:
    """Unordered pairs of sequence ids that count as related."""
    return {
        tuple(sorted((query, target)))  # type: ignore[misc]
        for query, target, identity, aligned in hits
        if query != target and identity >= min_identity and aligned >= min_aligned
    }


def clean(sequences: Dict[str, Set[str]], pairs: Set[Tuple[str, str]]) -> Dict[str, Set[str]]:
    """Which sequence ids of each split to keep.

    A sequence held by two splits is identical to itself, hence related: it
    stays in the split whose rule gives it priority (benchmark, then train,
    then validation) and is dropped from the others.
    """
    neighbours: Dict[str, Set[str]] = defaultdict(set)
    for left, right in pairs:
        neighbours[left].add(right)
        neighbours[right].add(left)

    benchmark = sequences["benchmark_chainsaw"]
    train = {s for s in sequences["train"]
             if s not in benchmark and not (neighbours[s] & benchmark)}

    def keep(candidates: Set[str], *others: Set[str]) -> Set[str]:
        blocked = set().union(*others)
        return {s for s in candidates if s not in blocked and not (neighbours[s] & blocked)}

    validation = keep(sequences["validation"], train, benchmark)
    test = keep(sequences["test"], train, benchmark, validation)
    return {"train": train, "validation": validation, "test": test,
            "benchmark_chainsaw": set(benchmark)}


def read_hits(path: str) -> Iterable[Tuple[str, str, float, int]]:
    with open(path) as handle:
        for line in handle:
            query, target, identity, aligned, _ = line.split("\t")
            yield query, target, float(identity), int(aligned)


def search(mmseqs: str, query: str, target: str, out: str, args) -> List[Tuple[str, str, float, int]]:
    command = [mmseqs, "easy-search", query, target, out, out + ".tmp", "-s", "7.5",
               "-e", "1e-3", "--min-seq-id", str(args.min_identity), "--max-seqs", str(getattr(args, "max_seqs", 5000)),
               "--threads", str(args.threads),
               "--format-output", "query,target,fident,alnlen,evalue", "-v", "1"]
    log(f"search {os.path.basename(query)} vs {os.path.basename(target)}")
    subprocess.run(command, check=True)
    return list(read_hits(out))


def write_fasta(path: str, sequences: Dict[str, str]) -> None:
    with open(path, "wt") as handle:
        for key, sequence in sorted(sequences.items()):
            handle.write(f">{key}\n{sequence}\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", default="data/processed/dataset_v2/chains.cath.jsonl.gz")
    parser.add_argument("--source", default="data/manifests/dataset_v2")
    parser.add_argument("--out", default="data/manifests/dataset_v3")
    parser.add_argument("--work", default="data/processed/dataset_v3/clean_work")
    parser.add_argument("--min-identity", type=float, default=0.3)
    parser.add_argument("--min-aligned", type=int, default=50)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if os.path.abspath(args.source) == os.path.abspath(args.out):
        raise SystemExit("--out must differ from --source; the source is never modified")

    from .schema import read_jsonl

    members: Dict[str, List[str]] = {}
    for split in SPLITS:
        with open(os.path.join(args.source, "splits", f"{split}.txt")) as handle:
            members[split] = handle.read().split()
    split_of = {chain: split for split in SPLITS for chain in members[split]}

    sequence_of: Dict[str, str] = {}  # chain id -> sequence id
    by_split: Dict[str, Dict[str, str]] = {split: {} for split in SPLITS}
    for record in read_jsonl(args.records):
        split = split_of.get(record.chain_id)
        if split and record.sequence:
            key = digest(record.sequence)
            sequence_of[record.chain_id] = key
            by_split[split][key] = record.sequence
    log("distinct sequences: " + ", ".join(f"{s} {len(by_split[s]):,}" for s in SPLITS))

    os.makedirs(args.work, exist_ok=True)
    paths = {split: os.path.join(args.work, f"{split}.fasta") for split in SPLITS}
    for split in SPLITS:
        write_fasta(paths[split], by_split[split])
    evaluation = {k: v for split in SPLITS[1:] for k, v in by_split[split].items()}
    paths["evaluation"] = os.path.join(args.work, "evaluation.fasta")
    write_fasta(paths["evaluation"], evaluation)

    hits: List[Tuple[str, str, float, int]] = []
    for query, target in (("train", "evaluation"), ("evaluation", "train"),
                          ("evaluation", "evaluation")):
        hits += search(args.mmseqs, paths[query], paths[target],
                       os.path.join(args.work, f"{query}-{target}.m8"), args)
    pairs = related_pairs(hits, args.min_identity, args.min_aligned)
    log(f"{len(hits):,} hits, {len(pairs):,} related pairs")

    kept = clean({s: set(by_split[s]) for s in SPLITS}, pairs)

    os.makedirs(os.path.join(args.out, "splits"), exist_ok=True)
    counts: Dict[str, Dict[str, int]] = {}
    for split in SPLITS:
        seen: Set[str] = set()
        chains: List[str] = []
        for chain in members[split]:
            key = sequence_of.get(chain)
            if split == "benchmark_chainsaw":
                chains.append(chain)
            elif key in kept[split]:
                if split != "train" and key in seen:
                    continue
                seen.add(key)  # type: ignore[arg-type]
                chains.append(chain)
        with open(os.path.join(args.out, "splits", f"{split}.txt"), "wt") as handle:
            handle.writelines(f"{chain}\n" for chain in chains)
        counts[split] = {"source_chains": len(members[split]),
                         "source_sequences": len(by_split[split]),
                         "kept_sequences": len(kept[split]), "kept_chains": len(chains)}
    summary = {"source": args.source, "records": args.records,
               "rule": {"min_identity": args.min_identity, "min_aligned": args.min_aligned,
                        "evalue": 1e-3, "identical_sequences_always_related": True},
               "related_pairs": len(pairs), "splits": counts}
    with open(os.path.join(args.out, "clean_summary.json"), "wt") as handle:
        json.dump(summary, handle, indent=1)
    log(json.dumps(summary["splits"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
