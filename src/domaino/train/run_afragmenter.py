"""Run AFragmenter over the benchmark and write its answer in our numbering.

AFragmenter (Kaptein & Vranken 2025) clusters a chain's predicted aligned
error with the Leiden algorithm, so it needs no structure and no training: it
is the strongest "AlphaFold-only, no learning" competitor we can run, and it
reads exactly the PAE documents the AlphaFold feature build already
downloaded.

    pip install --target <dir> afragmenter        # not in environment.yml:
    PYTHONPATH=src:<dir> python -m domaino.train.run_afragmenter \
        --members data/manifests/ecod_v296/splits/benchmark_ecod.txt \
        --records data/processed/ecod_v296/chains.ecod.jsonl.gz \
        --mapping data/processed/afdb_v6_ecod/mapping.json \
        --afdb-root data/raw/afdb_v6 \
        --out data/processed/ecod_v296/results/afragmenter.tsv

**Numbering.** AFragmenter answers in the AlphaFold model's own numbering,
which is the UniProt sequence, while the benchmark is numbered by the PDB
chain's SEQRES. The two are related by the SIFTS segments that
`domaino.data.afdb map` already wrote, so each clustered position is
translated through those segments and the runs that survive become the
domain's segments. A position the mapping does not cover is dropped, which is
why a chain can come out with fewer domains than AFragmenter found, or none.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import multiprocessing
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

from ..data.afdb import model_path
from ..data.schema import read_jsonl

MIN_DOMAIN = 10          # AFragmenter's own default minimum cluster size


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def chosen_accession(segments: Sequence[Sequence]) -> Optional[str]:
    """The accession covering most of the chain; one answer needs one model."""
    covered: Dict[str, int] = {}
    for accession, chain_start, chain_end, _, _ in segments:
        covered[accession] = covered.get(accession, 0) + chain_end - chain_start + 1
    return max(covered, key=covered.get) if covered else None


def position_map(segments: Sequence[Sequence], accession: str) -> Dict[int, int]:
    """UniProt position -> position in the chain's own sequence."""
    out: Dict[int, int] = {}
    for entry_accession, chain_start, chain_end, uniprot_start, uniprot_end in segments:
        if entry_accession != accession:
            continue
        for offset in range(min(chain_end - chain_start, uniprot_end - uniprot_start) + 1):
            out[uniprot_start + offset] = chain_start + offset
    return out


def runs(positions: Sequence[int]) -> List[Tuple[int, int]]:
    """Sorted positions -> maximal consecutive intervals."""
    out: List[Tuple[int, int]] = []
    for position in sorted(positions):
        if out and position == out[-1][1] + 1:
            out[-1] = (out[-1][0], position)
        else:
            out.append((position, position))
    return out


def chopping(intervals: Dict[int, List[Tuple[int, int]]], mapping: Dict[int, int]) -> str:
    """AFragmenter's clusters -> our `chopping` string in chain numbering."""
    domains = []
    for cluster in sorted(intervals):
        mapped = [
            mapping[uniprot]
            # AFragmenter's intervals are 0-based and inclusive.
            for start, end in intervals[cluster]
            for uniprot in range(start + 1, end + 2)
            if uniprot in mapping
        ]
        if len(mapped) >= MIN_DOMAIN:
            domains.append("_".join(f"{s}-{e}" for s, e in runs(mapped)))
    return ",".join(domains)


def run_one(task: Tuple[str, List[List], str]) -> Tuple[str, str, str]:
    """One chain: cluster its PAE and translate the answer. Never raises."""
    chain_id, segments, root = task
    from afragmenter import AFragmenter

    accession = chosen_accession(segments)
    if accession is None:
        return chain_id, "", "no accession"
    path = model_path(root, accession, "pae")
    if not os.path.exists(path):
        return chain_id, "", "no pae file"
    try:
        with gzip.open(path, "rt") as handle:
            text = handle.read()
        result = AFragmenter(io.StringIO(text)).cluster()
    except Exception as problem:                        # noqa: BLE001 - reported per chain
        return chain_id, "", f"{type(problem).__name__}"
    answer = chopping(result.cluster_intervals, position_map(segments, accession))
    return chain_id, answer, "" if answer else "nothing mapped"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", required=True)
    parser.add_argument("--records", default=None,
                        help="only to report how many benchmark chains were covered")
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--afdb-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    with open(args.members, encoding="utf-8") as handle:
        wanted = [line.strip() for line in handle if line.strip()]
    with open(args.mapping, encoding="utf-8") as handle:
        mapping = json.load(handle)
    tasks = [(chain, mapping[chain]["segments"], args.afdb_root)
             for chain in wanted if chain in mapping]
    log(f"{len(wanted)} benchmark chains, {len(tasks)} with an AlphaFold mapping")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    reasons: Dict[str, int] = {}
    written = 0
    with open(args.out, "w", encoding="utf-8") as out:
        with multiprocessing.Pool(args.workers) as pool:
            for index, (chain, answer, reason) in enumerate(
                    pool.imap_unordered(run_one, tasks, chunksize=8), start=1):
                if answer:
                    out.write(f"{chain}\t{answer}\n")
                    written += 1
                else:
                    reasons[reason] = reasons.get(reason, 0) + 1
                if index % 1000 == 0:
                    log(f"  {index}/{len(tasks)} ({written} with domains)")
    log(f"wrote {written} chains to {args.out}")
    if reasons:
        log(f"no answer: {json.dumps(reasons, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
