"""The training split that goes with the ECOD benchmark: all of CATH, no filter.

    PYTHONPATH=src python -m domaino.data.training_split \
        --out data/processed/dataset_v5 --manifest data/manifests/dataset_v5

`clean_splits` built dataset_v3 by dropping every training sequence related to an
evaluation sequence. That cost 9,361 of 57,773 training sequences and 610,827
TED chains, and it bought less than it looked: the methods we compare against
trained on CATH without such a filter, and CATH 4.4's own boundaries for recent
PDB entries were produced by Chainsaw, so a CATH holdout cannot be clean for
everyone at once.

With the benchmark moved to ECOD entries deposited after every method's training
data (`domaino.data.ecod_benchmark`), the filter is no longer what makes the
measurement honest -- the time cutoff is. So this split keeps **all** CATH chains
except those whose PDB entry appears in the benchmark windows, and
`domaino.data.identity_strata` reports how close each benchmark sequence is to
the training data instead of pretending the distance is always large.

It writes one records file holding the CATH training chains and the ECOD
benchmark records, so a run can train on CATH and select on ECOD validation
chains, which share the benchmark's composition.

  train            CATH 4.4 chains, PDB entries deposited before --val-from
  validation       the ECOD validation window, which the trainer selects on
  benchmark_ecod   the ECOD benchmark, touched once at the end

The validation split is ECOD rather than CATH on purpose: the decoder
thresholds and the selected epoch both depend on how often a chain has more
than one domain, so choosing them on data shaped like the benchmark is what
makes the choice transfer.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

from .schema import ChainRecord, read_jsonl, write_jsonl
from .time_split import deposition_dates

CATH_RECORDS = "data/processed/dataset_v2/chains.cath.jsonl.gz"
ECOD_RECORDS = "data/processed/ecod_v296/chains.ecod.jsonl.gz"
ECOD_MANIFEST = "data/manifests/ecod_v296"
ENTRIES_FILE = "data/raw/pdb_index/entries.idx"


def log(message: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {message}", flush=True)


def split_members(manifest_dir: str, split: str) -> List[str]:
    path = os.path.join(manifest_dir, "splits", f"{split}.txt")
    with open(path, encoding="utf-8") as handle:
        return handle.read().split()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cath-records", default=CATH_RECORDS)
    parser.add_argument("--ecod-records", default=ECOD_RECORDS)
    parser.add_argument("--ecod-manifest", default=ECOD_MANIFEST)
    parser.add_argument("--entries", default=ENTRIES_FILE)
    parser.add_argument("--out", default="data/processed/dataset_v5")
    parser.add_argument("--manifest", default="data/manifests/dataset_v5")
    parser.add_argument("--val-from", default="2024-04-01",
                        help="training keeps PDB entries deposited before this date")
    parser.add_argument("--cath-validation-from", default=None,
                        help="hold CATH sequences first deposited on or after this date out of "
                             "training as a CATH-labelled validation split")
    args = parser.parse_args(argv)

    cutoff = datetime.date.fromisoformat(args.val_from)
    dates = deposition_dates(args.entries)

    ecod_records = {r.chain_id: r for r in read_jsonl(args.ecod_records)}
    ecod_splits = {name: split_members(args.ecod_manifest, name)
                   for name in ("benchmark_ecod", "validation_ecod")}
    ecod_entries = {c[:4].lower() for members in ecod_splits.values() for c in members}
    log(f"ECOD records {len(ecod_records)}; "
        + ", ".join(f"{k} {len(v)}" for k, v in ecod_splits.items()))

    train: List[ChainRecord] = []
    dropped: collections.Counter = collections.Counter()
    for record in read_jsonl(args.cath_records):
        if not record.sequence or not record.domains:
            dropped["no sequence or no domains"] += 1
            continue
        entry = record.chain_id[:4].lower()
        date = dates.get(entry)
        if date is None:
            dropped["no deposition date"] += 1
            continue
        if entry in ecod_entries:
            dropped["PDB entry is in the ECOD splits"] += 1
            continue
        if date >= cutoff:
            dropped[f"deposited on or after {args.val_from}"] += 1
            continue
        train.append(record)
    # A CATH-labelled validation split, separated from training by time rather
    # than by homology. Selecting on ECOD while training on CATH labels makes
    # early stopping fire on the difference between the two definitions: the
    # model fits CATH's conventions and its agreement with ECOD falls, which
    # looks like overfitting and is not. This keeps the selection signal in the
    # same label space as the training data, and leaves ECOD untouched.
    cath_validation: List[ChainRecord] = []
    if args.cath_validation_from:
        held = datetime.date.fromisoformat(args.cath_validation_from)
        first: Dict[str, datetime.date] = {}
        for record in train:
            assert record.sequence is not None
            date = dates[record.chain_id[:4].lower()]
            if record.sequence not in first or date < first[record.sequence]:
                first[record.sequence] = date
        wanted = {s for s, d in first.items() if d >= held}
        keep, best = [], {}
        for record in train:
            if record.sequence in wanted:
                if (record.sequence not in best
                        or record.chain_id < best[record.sequence].chain_id):
                    best[record.sequence] = record
            else:
                keep.append(record)
        cath_validation = sorted(best.values(), key=lambda r: r.chain_id)
        train = keep
        log(f"CATH validation: {len(cath_validation)} sequences first deposited from "
            f"{args.cath_validation_from}, held out of training")

    sequences = {r.sequence for r in train}
    log(f"train {len(train)} chains, {len(sequences)} distinct sequences; "
        f"dropped {json.dumps(dict(dropped.most_common()))}")

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.manifest, "splits"), exist_ok=True)
    records_path = os.path.join(args.out, "chains.jsonl.gz")
    write_jsonl(records_path, train + cath_validation
                + [ecod_records[c] for members in ecod_splits.values()
                   for c in members if c in ecod_records])
    with open(os.path.join(args.manifest, "splits", "train.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(r.chain_id for r in train) + "\n")
    # The trainer reads a split called "validation"; the ECOD manifest keeps its
    # own name so the provenance of each list stays visible.
    renamed = ({"validation_ecod": "validation_ecod", "benchmark_ecod": "benchmark_ecod"}
               if cath_validation else
               {"validation_ecod": "validation", "benchmark_ecod": "benchmark_ecod"})
    for name, members in ecod_splits.items():
        out = os.path.join(args.manifest, "splits", f"{renamed[name]}.txt")
        with open(out, "w", encoding="utf-8") as handle:
            handle.write("\n".join(members) + "\n")

    if cath_validation:
        with open(os.path.join(args.manifest, "splits", "validation.txt"), "w",
                  encoding="utf-8") as handle:
            handle.write("\n".join(r.chain_id for r in cath_validation) + "\n")

    multi = sum(1 for r in train if r.n_domains > 1)
    disc = sum(1 for r in train if r.has_discontinuous_domain)
    summary = {
        "records": records_path,
        "rule": {"training keeps PDB entries deposited before": args.val_from,
                 "homology filter": "none, by design; see domaino.data.identity_strata"},
        "train": {"chains": len(train), "sequences": len(sequences),
                  "multidomain_chains": multi, "discontinuous_chains": disc},
        "evaluation": {renamed[name]: {"chains": len(members), "from": name}
                       for name, members in ecod_splits.items()},
        "dropped": dict(dropped),
    }
    with open(os.path.join(args.manifest, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
