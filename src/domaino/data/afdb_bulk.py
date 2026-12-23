"""Take AlphaFold models out of the bulk archive instead of fetching them one by one.

    # once, about 3 minutes over 550k members
    PYTHONPATH=src python -m domaino.data.afdb_bulk index
    # then, per accession list
    PYTHONPATH=src python -m domaino.data.afdb_bulk extract \
        --accessions data/processed/afdb_v6_ecod/accessions.txt

The AlphaFold DB answers 429 to bursts, so fetching one entry at a time runs at
well under one accession a second: the 26,294 accessions of the CATH splits took
about thirteen hours. The same models also ship as one archive per proteome plus
`swissprot_pdb_v6.tar` (28.6 GB, 550k reviewed proteins), which downloads in
about an hour in byte ranges and covers roughly 60% of the accessions this
project needs.

The archive carries models only -- no predicted aligned error -- so `extract`
writes the model files into the same layout `domaino.data.afdb` uses and leaves
the PAE to `afdb download`, which then skips every model already present. A
chain whose PAE never arrives is still usable: `afdb features --no-pae` records
distances and pLDDT with the PAE channels marked missing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from typing import Dict, Iterable, List, Optional, Sequence

from .afdb import AFDB_VERSION, model_path

ARCHIVE = "data/raw/afdb_v6_bulk/swissprot_pdb_v6.tar"
INDEX = "data/raw/afdb_v6_bulk/index.json"
RAW = "data/raw/afdb_v6"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def accession_of(name: str) -> Optional[str]:
    """``AF-P02185-F1-model_v6.pdb.gz`` -> ``P02185``."""
    base = os.path.basename(name)
    if not base.startswith("AF-") or "-model_" not in base:
        return None
    parts = base.split("-")
    return parts[1] if len(parts) > 2 else None


def run_index(args) -> int:
    """Record where each member sits, so extraction needs no further scan."""
    entries: Dict[str, List[int]] = {}
    with tarfile.open(args.archive, "r|") as tar:
        for count, member in enumerate(tar, start=1):
            accession = accession_of(member.name)
            if accession and member.isfile():
                entries[accession] = [member.offset_data, member.size]
            if count % 100000 == 0:
                log(f"{count} members, {len(entries)} models")
    with open(args.index, "w", encoding="utf-8") as handle:
        json.dump({"archive": os.path.abspath(args.archive), "version": AFDB_VERSION,
                   "members": entries}, handle)
    log(f"indexed {len(entries)} models -> {args.index}")
    return 0


def load_index(path: str) -> Dict[str, List[int]]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["members"]


def run_extract(args) -> int:
    members = load_index(args.index)
    with open(args.accessions, encoding="utf-8") as handle:
        wanted = [line.strip() for line in handle if line.strip()]
    present = [a for a in wanted if a in members]
    log(f"{len(wanted)} accessions wanted, {len(present)} in the archive "
        f"({100 * len(present) / max(1, len(wanted)):.0f}%)")

    written = skipped = 0
    with open(args.archive, "rb") as archive:
        for accession in present:
            out = model_path(args.raw, accession, "model")
            if os.path.exists(out) and not args.overwrite:
                skipped += 1
                continue
            offset, size = members[accession]
            archive.seek(offset)
            payload = archive.read(size)
            if len(payload) != size:
                raise IOError(f"{accession}: read {len(payload)} of {size} bytes")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            # Written whole, then moved, so an interrupted run leaves no partial file.
            with open(out + ".part", "wb") as handle:
                handle.write(payload)
            os.replace(out + ".part", out)
            written += 1
            if written % 20000 == 0:
                log(f"{written} written")
    missing = [a for a in wanted if a not in members]
    log(f"wrote {written}, already present {skipped}, not in the archive {len(missing)}")
    if args.missing:
        with open(args.missing, "w", encoding="utf-8") as handle:
            handle.write("\n".join(missing) + ("\n" if missing else ""))
        log(f"{args.missing} lists the accessions that still need `afdb download`")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("index", help="record every model's position in the archive")
    p.add_argument("--archive", default=ARCHIVE)
    p.add_argument("--index", default=INDEX)
    p.set_defaults(func=run_index)
    p = sub.add_parser("extract", help="write the wanted accessions' models into the raw tree")
    p.add_argument("--archive", default=ARCHIVE)
    p.add_argument("--index", default=INDEX)
    p.add_argument("--accessions", required=True)
    p.add_argument("--raw", default=RAW)
    p.add_argument("--missing", default=None, help="write the accessions the archive lacks here")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=run_extract)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
