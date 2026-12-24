"""Render a chain twice -- reference domains and Domaino's prediction -- for a poster.

A one-dimensional boundary diagram cannot show what a discontinuous domain is:
two stretches far apart in sequence folding into one compact unit looks like an
annotation error until you see it in three dimensions. These figures put the
reference parse and the predicted parse side by side on the same structure, in
the same orientation, with the same colour per domain index, so the eye compares
boundaries rather than viewpoints.

Writes one PyMOL script and one ray-traced PNG per chain and per side. PyMOL is
a module on this cluster::

    module load pymol/3.1.7
    PYTHONPATH=src python scripts/poster/render_domains.py \\
        --chains 4n0tA 5vm2A 3f83A 1c1kA --out reports/poster

Residue numbering: the benchmark structure files are written in the chain's own
sequence positions, which is the space both the reference segments and the
predictions use, so the ranges below need no translation. This is the one thing
to re-check if the figures ever look subtly misaligned.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

Intervals = List[Tuple[int, int]]

# A domain keeps its colour between the two panels, so a boundary that moved is
# visible as a colour boundary that moved. Deuteranopia-safe, no orange.
PALETTE = ["0x4878d0", "0x6acc64", "0x956cb4", "0x4fb3a8", "0xd5bb67", "0xb07aa1"]
UNASSIGNED = "0xbfbfbf"


def log(message: str) -> None:
    print(message, flush=True)


def selection(intervals: Intervals) -> str:
    """PyMOL residue selection for a domain, including a discontinuous one."""
    return " or ".join(f"resi {start}-{end}" for start, end in intervals)


def tint(colour: str, amount: float) -> str:
    """`colour` lightened towards white by `amount` (0 = unchanged, 1 = white).

    A discontinuous domain is one domain assembled from two or more stretches of
    sequence, and that is exactly what a single flat colour hides: the panel
    then looks like any two-domain protein. Shading the later stretches as
    lighter tints of the domain's own hue keeps them legible as the same domain
    while showing that the sequence leaves and returns.
    """
    value = int(colour[2:], 16)
    channels = ((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF)
    mixed = (round(c + (0xFF - c) * amount) for c in channels)
    return "0x" + "".join(f"{c:02x}" for c in mixed)


# How much each successive stretch of one domain is lightened. The first keeps
# the domain's colour, so a continuous domain is unaffected by this entirely.
TINTS = (0.0, 0.45, 0.68, 0.80)


def write_script(path: str, structure: str, domains: Sequence[Intervals],
                 image: str, title: str, width: int, height: int) -> None:
    lines = [
        "reinitialize",
        "set ray_opaque_background, 1",
        "bg_color white",
        f"load {structure}, mol",
        "hide everything",
        "show cartoon, mol",
        "set cartoon_transparency, 0",
        f"color {UNASSIGNED}, mol",
    ]
    for index, intervals in enumerate(domains):
        colour = PALETTE[index % len(PALETTE)]
        # Ordered by sequence position, so the darkest stretch is always the
        # N-terminal one and the legend can say so.
        for rank, (start, end) in enumerate(sorted(intervals)):
            shade = tint(colour, TINTS[min(rank, len(TINTS) - 1)])
            lines.append(f"color {shade}, mol and resi {start}-{end}")
    lines += [
        # One orientation for both panels: orient on the whole chain, never on a
        # domain, or the two sides cannot be compared.
        "orient mol",
        "set ray_trace_mode, 1",          # cartoon with outlines reads well in print
        "set ray_trace_gain, 0.1",
        "set antialias, 2",
        "set ambient, 0.25",
        "set specular, 0.2",
        "set cartoon_fancy_helices, 1",
        "set depth_cue, 0",
        "set ray_shadows, 0",
        f"png {image}, width={width}, height={height}, dpi=300, ray=1",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"# {title}\n" + "\n".join(lines) + "\n")


def read_truth(records: str, wanted) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    with gzip.open(records, "rt") as handle:
        for line in handle:
            record = json.loads(line)
            if record["chain_id"] in wanted:
                out[record["chain_id"]] = record
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chains", nargs="+", required=True)
    parser.add_argument("--records", default="data/processed/dataset_v2/chains.cath.jsonl.gz")
    parser.add_argument("--predictions",
                        default="reports/benchmarks/cath1363/"
                                "benchmark_chainsaw.t46ft-pairwise-5ba5bcf9f235.predictions.json")
    parser.add_argument("--structures", default="data/processed/cath1363/structures")
    parser.add_argument("--out", default="reports/poster")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1400)
    parser.add_argument("--pymol", default="pymol")
    parser.add_argument("--no-render", action="store_true",
                        help="write the .pml files but do not ray-trace them")
    args = parser.parse_args(argv)

    wanted = set(args.chains)
    truth = read_truth(args.records, wanted)
    with open(args.predictions, encoding="utf-8") as handle:
        predictions = json.load(handle)

    os.makedirs(args.out, exist_ok=True)
    legend: List[dict] = []
    for chain in args.chains:
        structure = os.path.join(args.structures, f"{chain}.pdb")
        if chain not in truth or chain not in predictions or not os.path.exists(structure):
            log(f"{chain}: missing truth, prediction or structure -- skipped")
            continue
        record = truth[chain]
        reference = [[tuple(s) for s in d["segments"]] for d in record["domains"]]
        reference_codes = [d.get("cath_code") for d in record["domains"]]
        predicted = [[tuple(s) for s in d] for d in predictions[chain]["domains"]]
        predicted_codes = predictions[chain].get("codes", [])

        for side, domains in (("reference", reference), ("domaino", predicted)):
            script = os.path.join(args.out, f"{chain}-{side}.pml")
            image = os.path.join(args.out, f"{chain}-{side}.png")
            write_script(script, os.path.abspath(structure), domains,
                         os.path.abspath(image), f"{chain} {side}",
                         args.width, args.height)
            if args.no_render:
                continue
            result = subprocess.run([args.pymol, "-cq", script],
                                    capture_output=True, text=True, check=False)
            ok = os.path.exists(image)
            log(f"{chain} {side}: {'rendered' if ok else 'FAILED'}"
                + ("" if ok else f" -- {result.stderr.strip()[:160]}"))

        legend.append(dict(chain=chain, length=record["length"],
                           reference=[list(map(list, d)) for d in reference],
                           reference_codes=reference_codes,
                           domaino=[list(map(list, d)) for d in predicted],
                           domaino_codes=predicted_codes,
                           discontinuous=sum(1 for d in reference if len(d) > 1)))

    with open(os.path.join(args.out, "legend.json"), "w", encoding="utf-8") as handle:
        json.dump(legend, handle, indent=1)
    log(f"legend written to {os.path.join(args.out, 'legend.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
