"""Prepare DomBpred's inputs from a sequence, and read what it returns.

DomBpred (Yu et al., IEEE/ACM TCBB 2023) is a sequence-input domain parser, but
it does not read a sequence: it reads four files per chain, and its authors
produce three of them with other tools.

* ``seq.fasta`` -- the sequence.
* ``<chain>.txt`` -- a jackhmmer alignment against SDSL, the single-domain
  sequence library the method ships. This one is not optional and cannot be
  faked. It is the only input to ``classify_single_multi``, the step that
  decides whether a chain is cut at all, so an absent or empty alignment makes
  every chain look as though it has no single-domain homologue. On a benchmark
  that is 75% single-domain that would shred the majority of it and report a
  number that says nothing about the method.
* ``<chain>.ss2`` -- PSIPRED secondary structure, used to nudge candidate cut
  points onto loops. Replacing a real assignment with all-coil moves the
  example's boundaries by 8 residues without changing the domain count, so this
  input refines an answer rather than determining it.
* ``<chain>.npz`` -- an ``L x L`` distance map under the key ``dist``, which the
  authors obtain by collapsing trRosetta's 37-bin distogram. Their example is
  C-beta to C-beta, clipped into [0, 20] angstrom with 20 standing for "further
  than the distogram reaches", and carries no NaN.

This module supplies the secondary structure and the distance map from the
AlphaFold model of the chain's UniProt entry instead of from PSIPRED and
trRosetta. That keeps the method sequence-input -- nobody hands it a structure,
and the model is fetched from an accession the sequence itself resolves to --
and it hands DomBpred a *more* accurate distance map than the one it was built
on, since a predicted structure beats a predicted distogram. The substitution
therefore cannot be the reason for a poor score, which is the direction an
error should run for a competitor. It must still be reported as a deviation.

Residue numbering is the trap here, as it is for every tool in this comparison.
SIFTS segments map a chain's sequence positions onto its entry's UniProt
positions, and `positions_from_segments` mirrors `afdb.chain_features` exactly:
same ``(accession, res_beg, res_end, sp_beg, sp_end)`` reading, same refusal of
segments whose two ranges differ in length, same identity floor. It is not
shared with that function because the shipped T4.6 feature path reads C-alpha
coordinates and must not be perturbed to serve a competitor.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

from ..data.afdb import MIN_IDENTITY, THREE_TO_ONE, model_path

Intervals = List[Tuple[int, int]]

# trRosetta's distogram stops at 20 angstrom and DomBpred's own example clips
# there, so 20.0 is both the ceiling and the value for a pair it knows nothing
# about -- including a residue with no AlphaFold coverage.
NO_CONTACT = 20.0

# stride's one-letter codes, folded to the three states a .ss2 file carries.
SS_THREE = {"H": "H", "G": "H", "I": "H", "E": "E", "B": "E", "b": "E"}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_cb_model(root: str, accession: str):
    """``(sequence, C-beta coordinates (n, 3))`` for an AlphaFold model, or None.

    C-beta rather than C-alpha because trRosetta predicts C-beta distances and
    DomBpred's thresholds were tuned against them. Glycine has no C-beta, so it
    contributes its C-alpha, which is what trRosetta does too.
    """
    import numpy as np

    path = model_path(root, accession, "model")
    if not os.path.exists(path):
        return None
    alpha: Dict[int, Tuple[float, float, float]] = {}
    beta: Dict[int, Tuple[float, float, float]] = {}
    names: Dict[int, str] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom not in ("CA", "CB"):
                continue
            number = int(line[22:26])
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            if atom == "CA":
                alpha[number] = xyz
                names[number] = THREE_TO_ONE.get(line[17:20], "X")
            else:
                beta[number] = xyz
    if not alpha:
        return None
    numbers = sorted(alpha)
    if numbers != list(range(1, len(numbers) + 1)):
        return None  # AlphaFold DB models are complete and numbered from 1
    coords = np.array([beta.get(n, alpha[n]) for n in numbers], dtype=np.float32)
    return "".join(names[n] for n in numbers), coords


def stride_states(root: str, accession: str, stride_binary: str) -> Optional[str]:
    """Three-state secondary structure per model residue, or None.

    AlphaFold DB's PDB files carry no HELIX or SHEET records, so the assignment
    has to be computed. stride writes one ASG record per residue in the model's
    own numbering, which for these models is 1..n.
    """
    path = model_path(root, accession, "model")
    if not os.path.exists(path):
        return None
    with tempfile.TemporaryDirectory() as work:
        plain = os.path.join(work, f"{accession}.pdb")
        with gzip.open(path, "rt") as source, open(plain, "w") as target:
            target.write(source.read())
        try:
            result = subprocess.run([stride_binary, plain], capture_output=True,
                                    text=True, check=False, timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            return None
    if result.returncode != 0:
        return None
    states: Dict[int, str] = {}
    for line in result.stdout.splitlines():
        if not line.startswith("ASG"):
            continue
        try:
            number = int(line[16:20])
        except ValueError:
            continue
        states[number] = SS_THREE.get(line[24:25], "C")
    if not states:
        return None
    return "".join(states.get(n, "C") for n in range(1, max(states) + 1))


def positions_from_segments(sequence: str, segments: Sequence[Sequence],
                            models: Dict[str, object]):
    """``(source, position)`` per chain residue, or None when the model disagrees.

    ``source`` indexes into the accession list and ``position`` is the 0-based
    residue of that accession's model; both are -1 where the chain has no
    coverage. Mirrors `afdb.chain_features`: a segment whose chain range and
    UniProt range differ in length is skipped rather than guessed at, and the
    whole chain is refused when too little of it matches the model's sequence.
    """
    import numpy as np

    length = len(sequence)
    source = np.full(length, -1, dtype=np.int64)
    position = np.full(length, -1, dtype=np.int64)
    accessions: List[str] = []
    matched = compared = 0
    for accession, res_beg, res_end, sp_beg, sp_end in segments:
        model = models.get(accession)
        if model is None or res_end - res_beg != sp_end - sp_beg:
            continue
        model_sequence = model[0]
        if accession not in accessions:
            accessions.append(accession)
        index = accessions.index(accession)
        for offset in range(res_end - res_beg + 1):
            chain_pos, model_pos = res_beg - 1 + offset, sp_beg - 1 + offset
            if not (0 <= chain_pos < length and 0 <= model_pos < len(model_sequence)):
                continue
            compared += 1
            if sequence[chain_pos] == model_sequence[model_pos]:
                matched += 1
            source[chain_pos], position[chain_pos] = index, model_pos
    if not compared or matched / compared < MIN_IDENTITY:
        return None
    return source, position, accessions


def distance_map(sequence: str, source, position, accessions: Sequence[str],
                 models: Dict[str, object]):
    """``L x L`` C-beta distances, clipped the way DomBpred's own example is."""
    import numpy as np

    length = len(sequence)
    out = np.full((length, length), NO_CONTACT, dtype=np.float64)
    for index, accession in enumerate(accessions):
        coords = models[accession][1]
        rows = np.nonzero(source == index)[0]
        if rows.size == 0:
            continue
        xyz = coords[position[rows]]
        block = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
        out[np.ix_(rows, rows)] = block
    np.clip(out, 0.0, NO_CONTACT, out=out)
    np.fill_diagonal(out, 0.0)
    return out


def chain_states(sequence: str, source, position, accessions: Sequence[str],
                 states: Dict[str, str]) -> str:
    """Three-state secondary structure in the chain's own sequence positions."""
    import numpy as np

    out = ["C"] * len(sequence)
    for index, accession in enumerate(accessions):
        assignment = states.get(accession)
        if not assignment:
            continue
        for row in np.nonzero(source == index)[0]:
            at = position[row]
            if 0 <= at < len(assignment):
                out[row] = assignment[at]
    return "".join(out)


def write_ss2(path: str, sequence: str, states: str) -> None:
    """PSIPRED VFORMAT, which is what DomBpred's reader expects.

    The three per-state probabilities are written as a hard 1/0 assignment: the
    source here is a structure, not a predictor with a confidence to report, and
    DomBpred reads the state column.
    """
    column = {"C": (1.0, 0.0, 0.0), "H": (0.0, 1.0, 0.0), "E": (0.0, 0.0, 1.0)}
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# PSIPRED VFORMAT (from the AlphaFold model, via stride)\n\n")
        for index, (residue, state) in enumerate(zip(sequence, states), 1):
            coil, helix, strand = column[state]
            handle.write(f"{index:4d} {residue} {state}   "
                         f"{coil:.3f}  {helix:.3f}  {strand:.3f}\n")


def parse_dombpred(text: str) -> Optional[Intervals]:
    """``<id> <count> 1-130;131-219;220-305;`` -> intervals, or None.

    The count field is ignored in favour of the ranges themselves: they are what
    gets scored, and a disagreement between the two is a reason to distrust the
    line rather than to pick one.
    """
    fields = text.split()
    if len(fields) < 3:
        return None
    intervals: Intervals = []
    for piece in fields[2].split(";"):
        piece = piece.strip()
        if not piece:
            continue
        start, _, end = piece.partition("-")
        try:
            intervals.append((int(start), int(end)))
        except ValueError:
            return None
    return intervals or None


def read_sequences(path: str) -> Dict[str, str]:
    sequences: Dict[str, str] = {}
    name = None
    parts: List[str] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    sequences[name] = "".join(parts)
                name, parts = line[1:].split()[0], []
            elif line:
                parts.append(line)
    if name:
        sequences[name] = "".join(parts)
    return sequences


def run_inputs(args) -> int:
    import numpy as np

    with open(os.path.join(args.data, "mapping.json"), encoding="utf-8") as handle:
        mapping = json.load(handle)
    with open(args.members, encoding="utf-8") as handle:
        wanted = [c for c in handle.read().split() if c in mapping]
    log(f"{len(wanted)} chains with a SIFTS mapping")

    os.makedirs(args.out, exist_ok=True)
    models: Dict[str, object] = {}
    states: Dict[str, str] = {}
    counts: Dict[str, int] = {}
    started = time.time()
    for done, chain_id in enumerate(sorted(wanted), 1):
        entry = mapping[chain_id]
        sequence = entry["sequence"]
        needed = {s[0] for s in entry["segments"]}
        for accession in needed:
            if accession not in models:
                if len(models) > 1500:
                    models.clear()
                    states.clear()
                models[accession] = read_cb_model(args.raw, accession)
                states[accession] = stride_states(args.raw, accession, args.stride)
        available = {a: models[a] for a in needed if models.get(a) is not None}
        placed = positions_from_segments(sequence, entry["segments"], available) \
            if available else None
        if placed is None:
            counts["no_model"] = counts.get("no_model", 0) + 1
            continue
        source, position, accessions = placed
        folder = os.path.join(args.out, chain_id)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "seq.fasta"), "w", encoding="utf-8") as handle:
            handle.write(f">{chain_id}\n{sequence}\n")
        np.savez(os.path.join(folder, f"{chain_id}.npz"),
                 dist=distance_map(sequence, source, position, accessions, available))
        write_ss2(os.path.join(folder, f"{chain_id}.ss2"), sequence,
                  chain_states(sequence, source, position, accessions, states))
        counts["ok"] = counts.get("ok", 0) + 1
        if done % 500 == 0:
            log(f"{done}/{len(wanted)} {counts} ({(time.time() - started) / 60:.1f} min)")
    log(f"done {counts}")
    return 0


def run_collect(args) -> int:
    rows: Dict[str, Intervals] = {}
    missing = 0
    for name in sorted(os.listdir(args.results)):
        if not name.endswith(".txt"):
            continue
        chain_id = name[:-4]
        with open(os.path.join(args.results, name), encoding="utf-8") as handle:
            text = handle.read().strip()
        intervals = parse_dombpred(text) if text else None
        if intervals is None:
            missing += 1
            continue
        rows[chain_id] = intervals
    with open(args.out, "w", encoding="utf-8") as handle:
        for chain_id, intervals in sorted(rows.items()):
            chopping = ",".join(f"{a}-{b}" for a, b in intervals)
            handle.write(f"{chain_id}\t{chopping}\n")
    log(f"{len(rows)} chains written to {args.out}; {missing} without an answer")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inputs", help="write the sequence, .ss2 and .npz per chain")
    p.add_argument("--data", required=True, help="directory holding mapping.json")
    p.add_argument("--raw", required=True, help="AlphaFold model root")
    p.add_argument("--members", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stride", default="/scratch/erkmenerken22/tools/chainsaw/stride/stride")
    p.set_defaults(func=run_inputs)

    p = sub.add_parser("collect", help="read DomBpred's per-chain answers")
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_collect)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
