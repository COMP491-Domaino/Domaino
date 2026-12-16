"""Chains deposited after AlphaFold2's training cutoff (T4.6).

    PYTHONPATH=src python -m domaino.data.time_split \
        --manifest data/manifests/dataset_v3 --split test

AlphaFold2 was trained on PDB structures released before 30 April 2018, so for
an older chain the AlphaFold DB model may reproduce the solved structure from
memory. A model that reads AlphaFold structures must therefore also be scored on
chains AlphaFold never saw. This writes `<split>_post_af2.txt` beside the
split: its chains whose PDB entry was deposited after the cutoff. Deposition
precedes release, so the list is conservative. Dates come from the wwPDB's
`entries.idx` (https://files.wwpdb.org/pub/pdb/derived_data/index/entries.idx).
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from typing import Dict, Optional, Sequence

AF2_CUTOFF = datetime.date(2018, 4, 30)


def deposition_dates(path: str) -> Dict[str, datetime.date]:
    """PDB code (lower case) -> deposition date."""
    dates: Dict[str, datetime.date] = {}
    with open(path, encoding="latin-1") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3 or fields[2].count("/") != 2:
                continue
            month, day, year = (int(x) for x in fields[2].split("/"))
            year += 1900 if year >= 70 else 2000
            dates[fields[0].lower()] = datetime.date(year, month, day)
    return dates


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="data/manifests/dataset_v3")
    parser.add_argument("--split", default="test")
    parser.add_argument("--entries", default="data/raw/pdb_index/entries.idx")
    args = parser.parse_args(argv)

    dates = deposition_dates(args.entries)
    with open(os.path.join(args.manifest, "splits", f"{args.split}.txt")) as handle:
        chains = handle.read().split()
    undated = [c for c in chains if c[:4] not in dates]
    after = [c for c in chains if c[:4] in dates and dates[c[:4]] > AF2_CUTOFF]
    out = os.path.join(args.manifest, "splits", f"{args.split}_post_af2.txt")
    with open(out, "wt") as handle:
        handle.writelines(f"{c}\n" for c in after)
    print(f"{args.split}: {len(chains)} chains, {len(after)} deposited after {AF2_CUTOFF}, "
          f"{len(undated)} undated -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
