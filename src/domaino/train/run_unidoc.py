"""Run UniDoc over the benchmark and write its answer in our chopping format.

UniDoc is the third parser behind TED, after Merizo and Chainsaw, and TED does
not run it on the raw chain: it feeds it the structure with the residues Merizo
called non-domain already removed. `--trim-from` reproduces that, so the table
can carry UniDoc both as its authors run it and as TED runs it.

    PYTHONPATH=src python -m domaino.train.run_unidoc \
        --structures data/processed/ecod_v296/structures \
        --unidoc /scratch/erkmenerken22/tools/UniDoc/bin \
        --out data/processed/ecod_v296/results/unidoc.tsv

UniDoc writes `231~244,253~497/22~221`: domains separated by `/`, a domain's
segments by `,`, a range by `~`. Like Chainsaw and Merizo it echoes the residue
numbers of the file it read, which `domaino.data.benchmark_structures` writes as
`label_seq_id`, so its answers are already sequence positions.

The prebuilt UniDoc_struct needs a newer glibc than a RHEL 8 node has; build the
shipped source instead:

    g++ -std=c++0x -O3 -ffast-math -o bin/UniDoc_struct src/UniDoc_struct.cpp -lm
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

Intervals = List[Tuple[int, int]]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_unidoc(text: str) -> List[Intervals]:
    """UniDoc's answer -> domains as lists of (start, end), sorted."""
    domains: List[Intervals] = []
    for piece in text.strip().split("/"):
        segments: Intervals = []
        for segment in piece.split(","):
            segment = segment.strip()
            if not segment:
                continue
            head, _, tail = segment.partition("~")
            try:
                segments.append((int(head), int(tail)))
            except ValueError:
                segments = []
                break
        if segments:
            domains.append(sorted(segments))
    return sorted(domains, key=lambda d: d[0][0])


def as_chopping(domains: Sequence[Intervals]) -> str:
    """Domains -> `12-80_120-140,150-200`, what `compare_methods` reads."""
    return ",".join("_".join(f"{s}-{e}" for s, e in domain) for domain in domains)


def read_merizo(path: str) -> Dict[str, Intervals]:
    """Per chain, the residue ranges Merizo put in a domain (its non-NDR part)."""
    kept: Dict[str, Intervals] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 8 or not fields[0].endswith(".pdb"):
                continue
            chain = os.path.basename(fields[0])[:-4]
            spans: Intervals = []
            for domain in fields[7].split(","):
                for segment in domain.split("_"):
                    head, _, tail = segment.partition("-")
                    try:
                        spans.append((int(head), int(tail)))
                    except ValueError:
                        continue
            if spans:
                kept[chain] = sorted(spans)
    return kept


def trim_structure(source: str, target: str, spans: Intervals) -> bool:
    """Copy only the ATOM records whose residue number falls inside `spans`."""
    wanted = spans or []
    written = 0
    with open(source, encoding="utf-8") as handle, open(target, "w", encoding="utf-8") as out:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            try:
                number = int(line[22:26])
            except ValueError:
                continue
            if any(start <= number <= end for start, end in wanted):
                out.write(line)
                written += 1
        out.write("END\n")
    return written > 0


def run_one(task: Tuple[str, str, str, str, Optional[Intervals]]) -> Tuple[str, str, str]:
    """One chain: secondary structure, then UniDoc. Never raises."""
    path, chain_id, chain, bindir, keep = task
    work = tempfile.mkdtemp(prefix="unidoc-")
    try:
        # UniDoc_struct shells out to `./stride` and writes its own `pdb_ss`
        # into the working directory, so each chain runs in a directory of its
        # own with stride linked in: without this it segfaults, and with a
        # shared directory the workers would overwrite each other's file.
        os.symlink(os.path.join(bindir, "stride"), os.path.join(work, "stride"))
        structure = os.path.abspath(path)
        if keep is not None:
            structure = os.path.join(work, "trimmed.pdb")
            if not trim_structure(path, structure, keep):
                return chain_id, "", "nothing left after trimming"
        secondary = os.path.join(work, "ss")
        with open(secondary, "w", encoding="utf-8") as out:
            stride = subprocess.run([os.path.join(bindir, "stride"), structure, f"-r{chain}"],
                                    stdout=out, stderr=subprocess.DEVNULL, check=False)
        if stride.returncode != 0 or os.path.getsize(secondary) == 0:
            return chain_id, "", "stride failed"
        result = subprocess.run(
            [os.path.join(bindir, "UniDoc_struct"), structure, chain, secondary],
            capture_output=True, text=True, check=False, timeout=600, cwd=work,
        )
        if result.returncode != 0:
            return chain_id, "", f"unidoc failed ({result.returncode})"
        domains = parse_unidoc(result.stdout)
        return chain_id, as_chopping(domains), "" if domains else "no domain"
    except (OSError, subprocess.SubprocessError) as problem:
        return chain_id, "", type(problem).__name__
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structures", required=True)
    parser.add_argument("--unidoc", required=True, help="UniDoc's bin directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--chain", default="A", help="chain id inside each file")
    parser.add_argument("--trim-from", default=None,
                        help="a merizo.tsv: run on the structure with Merizo's "
                             "non-domain residues removed, as TED does")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="only the first N chains")
    args = parser.parse_args(argv)

    for name in ("stride", "UniDoc_struct"):
        if not os.access(os.path.join(args.unidoc, name), os.X_OK):
            parser.error(f"{name} is not executable in {args.unidoc}")
    keep = read_merizo(args.trim_from) if args.trim_from else None
    if keep is not None:
        log(f"trimming to Merizo's domain residues for {len(keep)} chains")

    files = sorted(f for f in os.listdir(args.structures) if f.endswith(".pdb"))
    if args.limit:
        files = files[: args.limit]
    tasks = []
    for name in files:
        chain_id = name[:-4]
        if keep is not None and chain_id not in keep:
            continue
        tasks.append((os.path.join(args.structures, name), chain_id, args.chain,
                      args.unidoc, keep.get(chain_id) if keep is not None else None))
    log(f"{len(tasks)} structures, {args.workers} workers")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    reasons: Dict[str, int] = {}
    written = 0
    with open(args.out, "w", encoding="utf-8") as out:
        with multiprocessing.Pool(args.workers) as pool:
            for index, (chain_id, chopping, reason) in enumerate(
                    pool.imap_unordered(run_one, tasks, chunksize=8), start=1):
                if chopping:
                    out.write(f"{chain_id}\t{chopping}\n")
                    written += 1
                else:
                    reasons[reason] = reasons.get(reason, 0) + 1
                if index % 2000 == 0:
                    log(f"  {index}/{len(tasks)} ({written} with domains)")
    log(f"wrote {written} chains to {args.out}")
    if reasons:
        log(f"no answer: {reasons}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
