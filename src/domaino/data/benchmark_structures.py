"""Experimental structures for the benchmark chains, numbered like the sequence.

    PYTHONPATH=src python -m domaino.data.benchmark_structures \
        --records data/processed/ecod_v296/chains.ecod.jsonl.gz \
        --members data/manifests/ecod_v296/splits/benchmark_ecod.txt \
        --out data/processed/ecod_v296/structures

Chainsaw, Merizo, VoroTIDE and the other structure-based parsers read a PDB file
and answer in that file's residue numbers. The benchmark's ground truth is ECOD's
`seqid_range`, which indexes the SEQRES sequence, and Domaino's own predictions
index the same sequence. Comparing them therefore needs the structures numbered
the same way, not in author numbering with its gaps, insertion codes and
negative values.

mmCIF already carries that mapping: `label_seq_id` is the residue's position in
the entity's SEQRES. So each chain is written out with `label_seq_id` as the
residue number, modified residues renamed to the parent they stand for, and
nothing else. Residues the experiment did not resolve are simply absent, which
is what every one of these tools expects.

Chainsaw, though, reports "residue consecutive indexing starting from 1" rather
than the numbers in the file, so `residue_index.json` records each chain's
residue numbers in file order: a tool's i-th residue is that list's i-th entry.
`domaino.train.compare_methods --index` uses it to put such an answer back into
sequence coordinates.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .schema import read_jsonl

RCSB = "https://files.rcsb.org/download"
USER_AGENT = "domaino-research-client/1.0"
# The twenty standard residues plus the modified forms that stand in for them,
# which the parsers would otherwise drop.
PARENT = {
    "MSE": "MET", "SEC": "CYS", "PYL": "LYS", "CSO": "CYS", "CME": "CYS", "CSD": "CYS",
    "OCS": "CYS", "KCX": "LYS", "LLP": "LYS", "MLY": "LYS", "M3L": "LYS", "ALY": "LYS",
    "SEP": "SER", "TPO": "THR", "PTR": "TYR", "HIC": "HIS", "MHS": "HIS", "NEP": "HIS",
    "TYS": "TYR", "HYP": "PRO", "PCA": "GLN", "AYA": "ALA", "FME": "MET", "DAL": "ALA",
    "ABA": "ALA", "SAC": "SER", "CAS": "CYS", "CSS": "CYS", "YCM": "CYS", "SMC": "CYS",
    "4HT": "TRP", "TRQ": "TRP", "MEN": "ASN", "MVA": "VAL", "CGU": "GLU", "TPQ": "TYR",
}
STANDARD = frozenset({"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"})


def trust_store() -> Optional[ssl.SSLContext]:
    """An SSL context that trusts RCSB from this host.

    The cluster's own certificate store does not carry the chain RCSB serves, so
    Python refuses the connection; certifi's bundle does.
    """
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


CONTEXT = trust_store()


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def cif_path(root: str, pdb: str) -> str:
    return os.path.join(root, pdb[1:3], f"{pdb}.cif.gz")


def fetch_cif(root: str, pdb: str, retries: int = 4) -> Optional[str]:
    """Download one entry's mmCIF if it is not cached; return its path."""
    path = cif_path(root, pdb)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    request = urllib.request.Request(f"{RCSB}/{pdb}.cif.gz", headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60, context=CONTEXT) as response:
                payload = response.read()
            with open(path + ".part", "wb") as handle:
                handle.write(payload)
            os.replace(path + ".part", path)
            return path
        except (urllib.error.URLError, OSError) as problem:
            if attempt == retries - 1:
                log(f"{pdb}: {problem}")
                return None
            time.sleep(2 * (attempt + 1))
    return None


def atom_site_rows(path: str) -> Iterable[Dict[str, str]]:
    """Rows of the mmCIF `_atom_site` loop as dictionaries.

    Written out rather than taken from a library because the environment that
    runs the model has no mmCIF parser, and this loop is a plain table: the
    column names come first, then one whitespace-separated row per atom.
    """
    with gzip.open(path, "rt", errors="replace") as handle:
        columns: List[str] = []
        in_loop = False
        for line in handle:
            if line.startswith("_atom_site."):
                columns.append(line.split(".", 1)[1].strip())
                in_loop = True
                continue
            if not in_loop:
                continue
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("loop_"):
                if columns:
                    break
                continue
            if stripped.startswith("_"):
                break
            fields = stripped.split()
            if len(fields) != len(columns):
                continue
            yield dict(zip(columns, fields))


def chain_atoms(path: str, chain: str) -> Tuple[List[str], int]:
    """PDB ATOM lines for one author chain, numbered by `label_seq_id`."""
    lines: List[str] = []
    residues = set()
    serial = 0
    for row in atom_site_rows(path):
        if row.get("pdbx_PDB_model_num", "1") != "1":
            continue
        if row.get("auth_asym_id") != chain and row.get("label_asym_id") != chain:
            continue
        if row.get("group_PDB") not in ("ATOM", "HETATM"):
            continue
        label_seq = row.get("label_seq_id", ".")
        if label_seq in (".", "?"):
            continue            # not part of the polymer, so not in SEQRES
        name = row.get("label_comp_id", row.get("auth_comp_id", ""))
        name = name if name in STANDARD else PARENT.get(name, "")
        if not name:
            continue            # a ligand or a residue with no standard parent
        altloc = row.get("label_alt_id", ".")
        if altloc not in (".", "?", "A"):
            continue
        atom = row.get("label_atom_id", "").strip('"')
        if len(atom) > 4:
            continue
        try:
            number = int(label_seq)
            x, y, z = (float(row[f"Cartn_{axis}"]) for axis in "xyz")
        except (KeyError, ValueError):
            continue
        serial += 1
        residues.add(number)
        element = row.get("type_symbol", atom[:1])
        spaced = f" {atom}" if len(atom) < 4 else atom
        lines.append(
            f"ATOM  {serial:5d} {spaced:<4s}{'':1s}{name:>3s} A{number:4d}{'':4s}"
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}{'':10s}{element:>2s}\n")
    return lines, len(residues)


def residue_numbers(path: str) -> List[int]:
    """The residue numbers a written chain holds, in order."""
    numbers: List[int] = []
    seen = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("ATOM"):
                number = int(line[22:26])
                if number not in seen:
                    seen.add(number)
                    numbers.append(number)
    return numbers


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", required=True)
    parser.add_argument("--members", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cif-root", default="data/raw/pdb/cif")
    parser.add_argument("--min-coverage", type=float, default=0.5,
                        help="skip a chain whose structure resolves less of the sequence than this")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    with open(args.members, encoding="utf-8") as handle:
        wanted = set(handle.read().split())
    lengths = {r.chain_id: r.length for r in read_jsonl(args.records) if r.chain_id in wanted}
    chains = sorted(lengths)[: args.limit] if args.limit else sorted(lengths)
    log(f"{len(chains)} chains over {len({c[:4] for c in chains})} PDB entries")

    os.makedirs(args.out, exist_ok=True)
    counts: collections.Counter = collections.Counter()
    coverage: Dict[str, float] = {}
    order: Dict[str, List[int]] = {}
    started = time.time()
    for done, chain_id in enumerate(chains, 1):
        target = os.path.join(args.out, f"{chain_id}.pdb")
        if os.path.exists(target):
            counts["already written"] += 1
            order[chain_id] = residue_numbers(target)
            continue
        path = fetch_cif(args.cif_root, chain_id[:4])
        if path is None:
            counts["no mmCIF"] += 1
            continue
        lines, residues = chain_atoms(path, chain_id[4:])
        if not lines:
            counts["chain not found in the file"] += 1
            continue
        fraction = residues / lengths[chain_id]
        if fraction < args.min_coverage:
            counts["too little of the sequence resolved"] += 1
            continue
        with open(target + ".part", "w", encoding="utf-8") as handle:
            handle.writelines(lines)
            handle.write("END\n")
        os.replace(target + ".part", target)
        coverage[chain_id] = round(fraction, 4)
        order[chain_id] = sorted({int(line[22:26]) for line in lines})
        counts["written"] += 1
        if done % 500 == 0:
            log(f"{done}/{len(chains)} {dict(counts)} ({(time.time() - started) / 60:.1f} min)")
    with open(os.path.join(args.out, "coverage.json"), "w", encoding="utf-8") as handle:
        json.dump({"counts": dict(counts), "resolved_fraction": coverage}, handle)
    with open(os.path.join(args.out, "residue_index.json"), "w", encoding="utf-8") as handle:
        json.dump(order, handle)
    log(f"done: {dict(counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
