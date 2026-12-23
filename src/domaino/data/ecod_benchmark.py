"""A domain benchmark from ECOD entries newer than every method's training data.

    PYTHONPATH=src python -m domaino.data.ecod_benchmark \
        --out data/processed/ecod_v296 --manifest data/manifests/ecod_v296

Comparing domain parsers on each other's test sets is not a fair measurement.
Chainsaw's CATH1363 test chains sit in our training data, ours sit in theirs,
and -- decisively -- the domain boundaries CATH 4.4 added for PDB structures
were produced by Chainsaw itself ("we recently applied our in-house Chainsaw
algorithm to segment protein structures in the PDB not yet classified in CATH",
CATH v4.4, NAR 2024). Every chain in this project's records whose PDB entry was
deposited from 2020 on is one of those, so a CATH 4.4 holdout of recent chains
would score agreement with Chainsaw rather than with a curator.

This builds a benchmark no published method could have trained on:

  ground truth  ECOD (prodata.swmed.edu/ecod), which is curated independently of
                CATH and updates weekly. Boundaries come from `seqid_range`,
                which indexes the SEQRES sequence exactly as the rest of this
                project does.
  cutoff        PDB entries deposited on or after `--test-from`. Every method we
                compare against stops earlier: CATH 4.4 is PDB release
                2024-09-01, ECOD develop292 is September 2024, AlphaFold DB v4
                is older still, and AlphaFold 2 itself was trained on structures
                released before 30 April 2018.
  validation    entries deposited between `--val-from` and `--test-from`, for
                checkpoint selection and decoder tuning, so nothing is chosen on
                the test chains. Its composition is matched to the test set's.

Chains are kept only where ECOD's domains index inside the SEQRES sequence,
do not overlap, and cover at least `--min-coverage` of the chain. Homologues are
NOT removed: `domaino.data.identity_strata` measures each benchmark sequence
against the training data instead, so memorisation is reported rather than
hidden. Two further caveats belong in any report built on this set: ECOD and
CATH draw domain boundaries differently, which favours ECOD-trained methods, and
ECOD's recent assignments come from its own homology pipeline, so DPAM-family
methods are not independent of this ground truth.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import gzip
import json
import os
import random
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .schema import ChainRecord, Domain, Segment, Supervision, write_jsonl
from .time_split import deposition_dates

ECOD_FILE = "data/raw/ecod/ecod.latest.domains.txt"
SEQRES_FILE = "data/raw/pdb/seqres/pdb_seqres.txt.gz"
ENTRIES_FILE = "data/raw/pdb_index/entries.idx"
# ECOD's own columns, by name, so a change of layout fails loudly.
NEEDED = ("ecod_domain_id", "pdb", "chain", "pdb_range", "seqid_range",
          "h_name", "t_name", "f_id", "valid_structure", "t_manual")


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def parse_ranges(field: str) -> Optional[List[Tuple[int, int]]]:
    """``A:12-80,A:120-140`` -> ``[(12, 80), (120, 140)]``; None if malformed.

    Negative and insertion-coded author numbering appears in `pdb_range`, never
    in `seqid_range`, which is a plain 1-based index into SEQRES.
    """
    out: List[Tuple[int, int]] = []
    for piece in field.split(","):
        piece = piece.strip()
        if ":" in piece:
            piece = piece.split(":", 1)[1]
        head, _, tail = piece.rpartition("-")
        if not head or not tail:
            return None
        try:
            start, end = int(head), int(tail)
        except ValueError:
            return None
        if start > end:
            return None
        out.append((start, end))
    return out or None


def read_ecod(path: str, columns: Sequence[str] = NEEDED) -> Iterable[Dict[str, str]]:
    """Stream ECOD's wide domain list as dictionaries of the columns we need."""
    with open(path, encoding="utf-8") as handle:
        index: Dict[str, int] = {}
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if not index:
                index = {name: i for i, name in enumerate(fields)}
                missing = [c for c in columns if c not in index]
                if missing:
                    raise ValueError(f"{path} has no column(s) {missing}; ECOD changed its layout")
                continue
            if len(fields) <= max(index[c] for c in columns):
                continue
            yield {c: fields[index[c]] for c in columns}


def read_seqres(path: str, wanted: Iterable[str]) -> Dict[str, str]:
    """``<pdb>_<chain>`` -> sequence, protein chains only."""
    wanted = set(wanted)
    sequences: Dict[str, str] = {}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:  # type: ignore[operator]
        key: Optional[str] = None
        for line in handle:
            if line.startswith(">"):
                name = line[1:].split(None, 1)[0]
                key = name if name in wanted and " mol:protein" in line else None
            elif key is not None:
                sequences[key] = line.strip()
                key = None
    return sequences


def build(args) -> Dict[str, object]:
    dates = deposition_dates(args.entries)
    val_from = datetime.date.fromisoformat(args.val_from)
    test_from = datetime.date.fromisoformat(args.test_from)
    log(f"deposition dates for {len(dates)} PDB entries, newest {max(dates.values())}")

    excluded_entries = set()
    if args.exclude_records:
        from .schema import read_jsonl

        for record in read_jsonl(args.exclude_records):
            excluded_entries.add(record.chain_id[:4].lower())
        log(f"{len(excluded_entries)} PDB entries are in {args.exclude_records} and are excluded")

    chains: Dict[Tuple[str, str], List[Dict[str, object]]] = collections.defaultdict(list)
    dropped: collections.Counter = collections.Counter()
    rows = 0
    for row in read_ecod(args.ecod):
        rows += 1
        pdb, chain = row["pdb"].lower(), row["chain"]
        if len(pdb) != 4 or not chain or len(chain) > 4:
            continue
        date = dates.get(pdb)
        if date is None or date < val_from:
            continue
        if pdb in excluded_entries:
            dropped["in the training records"] += 1
            continue
        if row["valid_structure"].strip().lower() != "true":
            dropped["ECOD marks the structure invalid"] += 1
            continue
        segments = parse_ranges(row["seqid_range"])
        if segments is None:
            dropped["unparsable seqid_range"] += 1
            continue
        chains[(pdb, chain)].append({
            "domain_id": row["ecod_domain_id"], "segments": segments,
            "h_name": row["h_name"], "t_name": row["t_name"], "f_id": row["f_id"],
            "curated": row["t_manual"].strip().lower() == "true",
        })
    log(f"read {rows} ECOD domains; {sum(len(v) for v in chains.values())} fall in the window, "
        f"over {len(chains)} chains")

    sequences = read_seqres(args.seqres, (f"{p}_{c}" for p, c in chains))
    log(f"SEQRES protein sequences for {len(sequences)} of {len(chains)} chains")

    kept: Dict[str, List[ChainRecord]] = {"validation": [], "benchmark": []}
    for (pdb, chain), domains in sorted(chains.items()):
        sequence = sequences.get(f"{pdb}_{chain}")
        if sequence is None:
            dropped["no protein sequence in SEQRES"] += 1
            continue
        if not args.min_length <= len(sequence) <= args.max_length:
            dropped[f"length outside {args.min_length}-{args.max_length}"] += 1
            continue
        flat = sorted(s for d in domains for s in d["segments"])  # type: ignore[union-attr]
        if flat[0][0] < 1 or flat[-1][1] > len(sequence):
            dropped["domain range outside the sequence"] += 1
            continue
        if any(a[1] >= b[0] for a, b in zip(flat, flat[1:])):
            dropped["domains overlap"] += 1
            continue
        if sum(e - s + 1 for s, e in flat) / len(sequence) < args.min_coverage:
            dropped[f"domains cover under {args.min_coverage:.0%} of the chain"] += 1
            continue
        date = dates[pdb]
        split = "benchmark" if date >= test_from else "validation"
        kept[split].append(ChainRecord(
            record_id=f"ecod:{pdb}{chain}",
            source="ecod",
            source_version=args.ecod_version,
            chain_id=f"{pdb}{chain}",
            length=len(sequence),
            sequence=sequence,
            domains=[
                Domain(domain_id=str(d["domain_id"]),
                       segments=[Segment(s, e) for s, e in d["segments"]],  # type: ignore[union-attr]
                       quality={"h_name": d["h_name"], "t_name": d["t_name"],
                                "f_id": d["f_id"], "curated": d["curated"]})
                for d in domains
            ],
            # ECOD chops the whole chain, as CATH does, so an uncovered residue
            # is genuine linker and pairs are supervised.
            supervision=Supervision(residue_labels=True, pairwise=True, cath_labels=False,
                                    complete_partition=True, weight=1.0),
            extra={"deposited": date.isoformat()},
        ))
    log("dropped: " + json.dumps(dict(dropped.most_common())))

    # One chain per distinct sequence: a protein solved many times must not count
    # many times, and the earliest chain id keeps the choice reproducible.
    unique: Dict[str, Dict[str, ChainRecord]] = {}
    for split, records in kept.items():
        best: Dict[str, ChainRecord] = {}
        for record in records:
            assert record.sequence is not None
            if record.sequence not in best or record.chain_id < best[record.sequence].chain_id:
                best[record.sequence] = record
        unique[split] = best
        log(f"{split}: {len(records)} chains, {len(best)} distinct sequences")

    rng = random.Random(args.seed)
    selected: Dict[str, List[ChainRecord]] = {}
    benchmark = sorted(unique["benchmark"].values(), key=lambda r: r.chain_id)
    if args.size and args.size < len(benchmark):
        # A plain sample keeps the natural mix of chain kinds, which is what the
        # headline number should be measured on; the groups are reported anyway.
        selected["benchmark"] = sorted(rng.sample(benchmark, args.size), key=lambda r: r.chain_id)
    else:
        selected["benchmark"] = benchmark
    selected["validation"] = match_composition(
        sorted(unique["validation"].values(), key=lambda r: r.chain_id),
        selected["benchmark"], args.validation_size, rng)
    return {"selected": selected, "dropped": dict(dropped), "val_from": args.val_from,
            "test_from": args.test_from}


def composition(records: Sequence[ChainRecord]) -> Dict[str, int]:
    """How many chains fall in each reporting group."""
    return {
        "chains": len(records),
        "single_domain": sum(1 for r in records if r.n_domains == 1),
        "multidomain": sum(1 for r in records if r.n_domains > 1),
        "discontinuous": sum(1 for r in records if r.has_discontinuous_domain),
        "curated": sum(1 for r in records if any(d.quality.get("curated") for d in r.domains)),
    }


def match_composition(pool: Sequence[ChainRecord], target: Sequence[ChainRecord],
                      size: int, rng: random.Random) -> List[ChainRecord]:
    """Sample `size` chains from `pool` with the same single/multi/discontinuous
    mix as `target`.

    Decoder thresholds and checkpoint selection are chosen on validation data,
    and both decisions are sensitive to how often chains have more than one
    domain, so a validation set with a different mix moves the result on the
    test set. Matching the mix is what makes the choice transfer.
    """
    if not pool:
        return []
    def kind(record: ChainRecord) -> str:
        if record.n_domains == 1:
            return "single"
        return "discontinuous" if record.has_discontinuous_domain else "multi"

    wanted = collections.Counter(kind(r) for r in target)
    total = sum(wanted.values()) or 1
    groups: Dict[str, List[ChainRecord]] = collections.defaultdict(list)
    for record in pool:
        groups[kind(record)].append(record)
    out: List[ChainRecord] = []
    for name, count in wanted.items():
        want = int(round(size * count / total))
        have = groups.get(name, [])
        out.extend(rng.sample(have, min(want, len(have))))
    return sorted(out, key=lambda r: r.chain_id)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ecod", default=ECOD_FILE)
    parser.add_argument("--ecod-version", default="v296")
    parser.add_argument("--seqres", default=SEQRES_FILE)
    parser.add_argument("--entries", default=ENTRIES_FILE)
    parser.add_argument("--out", default="data/processed/ecod_v296")
    parser.add_argument("--manifest", default="data/manifests/ecod_v296")
    parser.add_argument("--val-from", default="2024-04-01")
    parser.add_argument("--test-from", default="2024-10-01",
                        help="after CATH 4.4 (PDB release 2024-09-01) and ECOD develop292")
    parser.add_argument("--size", type=int, default=4000,
                        help="benchmark chains to keep, sampled at the pool's natural mix; 0 keeps all")
    parser.add_argument("--validation-size", type=int, default=3000)
    parser.add_argument("--min-length", type=int, default=50)
    parser.add_argument("--max-length", type=int, default=4128)
    parser.add_argument("--min-coverage", type=float, default=0.4)
    parser.add_argument("--exclude-records", default=None,
                        help="records file whose PDB entries must not appear, e.g. the CATH records")
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args(argv)

    result = build(args)
    selected = result["selected"]  # type: ignore[index]
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.manifest, "splits"), exist_ok=True)

    records = [r for split in ("benchmark", "validation") for r in selected[split]]
    records_path = os.path.join(args.out, "chains.ecod.jsonl.gz")
    write_jsonl(records_path, records)
    for split, rows in selected.items():
        name = {"benchmark": "benchmark_ecod", "validation": "validation_ecod"}[split]
        with open(os.path.join(args.manifest, "splits", f"{name}.txt"), "w", encoding="utf-8") as handle:
            handle.write("\n".join(r.chain_id for r in rows) + "\n")
    summary = {
        "ground_truth": f"ECOD {args.ecod_version}",
        "window": {"validation": [args.val_from, args.test_from], "benchmark": [args.test_from, None]},
        "composition": {s: composition(rows) for s, rows in selected.items()},
        "dropped": result["dropped"],
        "seed": args.seed,
    }
    with open(os.path.join(args.manifest, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    log(f"wrote {records_path} and {args.manifest}")
    print(json.dumps(summary["composition"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
