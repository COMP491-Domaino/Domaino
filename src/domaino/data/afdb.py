"""AlphaFold DB models for the CATH chains Domaino trains and tests on (T4.6).

    PYTHONPATH=src python -m domaino.data.afdb map
    PYTHONPATH=src python -m domaino.data.afdb download
    PYTHONPATH=src python -m domaino.data.afdb features --split train

Running AlphaFold on tens of thousands of chains is out of reach on two GPUs,
but the AlphaFold DB already holds an AlphaFold2 prediction for almost every
UniProt protein. Our chains are PDB chains, so each is first mapped to its
UniProt entry and residue range with SIFTS; the full-length model of that entry
is then downloaded once and cut down to the chain.

  map        SIFTS segments for every chain of the chosen splits, and the
             UniProt accessions they need (`mapping.json`, `accessions.txt`)
  download   the model (PDB format, pLDDT in the B-factor column) and the
             predicted aligned error of each accession, gzipped
  features   per chain: pLDDT, C-alpha distances and PAE, written to a
             `StructureStore` (see `domaino.model.structure`)

A chain residue gets structure only where SIFTS maps it and the model's residue
matches the chain's; everything else is marked missing, and a chain with no
usable model at all is simply absent from the store. Pairs whose two residues
come from different UniProt entries (chimeric constructs) are missing too: the
two were predicted separately, so their distance means nothing.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .schema import first_per_sequence, read_jsonl

AFDB_FILES = "https://alphafold.ebi.ac.uk/files"
AFDB_VERSION = 6
# EBI refuses curl's and urllib's default client strings, so we name ourselves.
USER_AGENT = "domaino-research-client/1.0"
SPLITS = ("train", "validation", "test", "benchmark_chainsaw")
# A chain/model residue pair whose letters differ counts against the mapping;
# below this identity the mapping is not trusted for that chain.
MIN_IDENTITY = 0.9

Segment = Tuple[str, int, int, int, int]  # accession, chain start/end, UniProt start/end


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_sifts(path: str, wanted: Iterable[str]) -> Dict[str, List[Segment]]:
    """SIFTS segments per chain id (lower-case PDB code + author chain)."""
    wanted = set(wanted)
    out: Dict[str, List[Segment]] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#") or line.startswith("PDB\t"):
                continue
            pdb, chain, accession, res_beg, res_end, _, _, sp_beg, sp_end = line.rstrip("\n").split("\t")[:9]
            key = pdb.lower() + chain
            if key not in wanted:
                continue
            try:
                segment = (accession, int(res_beg), int(res_end), int(sp_beg), int(sp_end))
            except ValueError:
                continue
            out.setdefault(key, []).append(segment)
    return out


def split_chains(records: str, manifest: str, split: str) -> List[Tuple[str, str]]:
    """(chain id, sequence) of a split, one chain per sequence for train as the trainer reads it."""
    with open(os.path.join(manifest, "splits", f"{split}.txt")) as handle:
        members = set(handle.read().split())
    selected = [r for r in read_jsonl(records) if r.chain_id in members and r.sequence]
    if split == "train":
        selected = first_per_sequence(selected)
    return [(r.chain_id, r.sequence) for r in selected]


def model_path(root: str, accession: str, kind: str) -> str:
    """Where one accession's file lives; `kind` is "model" or "pae"."""
    name = (f"AF-{accession}-F1-model_v{AFDB_VERSION}.pdb.gz" if kind == "model"
            else f"AF-{accession}-F1-predicted_aligned_error_v{AFDB_VERSION}.json.gz")
    return os.path.join(root, accession[-2:], name)


# -- map ----------------------------------------------------------------------


def run_map(args) -> int:
    chains: Dict[str, Dict[str, object]] = {}
    for split in args.splits.split(","):
        rows = split_chains(args.records, args.manifest, split)
        log(f"{split}: {len(rows)} chains")
        for chain_id, sequence in rows:
            entry = chains.setdefault(chain_id, {"sequence": sequence, "splits": []})
            entry["splits"].append(split)
    sifts = read_sifts(args.sifts, chains)
    # Evaluation chains first, so they are complete even if the training
    # chains' downloads are still running.
    order: Dict[str, int] = {}
    for chain_id, entry in chains.items():
        segments = sifts.get(chain_id, [])
        entry["segments"] = segments
        rank = 1 if entry["splits"] == ["train"] else 0
        for segment in segments:
            order[segment[0]] = min(order.get(segment[0], rank), rank)
    accessions = sorted(order, key=lambda a: (order[a], a))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "mapping.json"), "wt") as handle:
        json.dump(chains, handle)
    with open(os.path.join(args.out, "accessions.txt"), "wt") as handle:
        handle.writelines(f"{a}\n" for a in accessions)
    mapped = sum(1 for e in chains.values() if e["segments"])
    log(f"{len(chains)} chains, {mapped} mapped by SIFTS, {len(accessions)} UniProt accessions")
    return 0


# -- download -----------------------------------------------------------------


class RateLimiter:
    """One request rate shared by every download thread.

    The AlphaFold DB answers 429 when a client asks too fast, without saying
    how fast is allowed. So requests are spaced at `rate` per second; a 429
    pauses everyone and slows the rate, and a long run of successes speeds it
    up again, within bounds.
    """

    def __init__(self, rate: float = 2.0, low: float = 0.25, high: float = 8.0) -> None:
        import threading

        self.rate, self.low, self.high = rate, low, high
        self.lock = threading.Lock()
        self.next_at = 0.0
        self.pause_until = 0.0
        self.cooldown = 60.0
        self.streak = 0
        self.throttled = 0

    def wait(self) -> None:
        while True:
            with self.lock:
                now = time.time()
                start = max(self.next_at, self.pause_until, now)
                self.next_at = start + 1.0 / self.rate
            if start <= now:
                return
            time.sleep(start - now)
            if time.time() >= start:
                return

    def success(self) -> None:
        with self.lock:
            self.streak += 1
            if self.streak >= 300:
                self.rate, self.streak = min(self.high, self.rate * 1.1), 0
                self.cooldown = max(60.0, self.cooldown / 2)

    def too_many(self) -> None:
        with self.lock:
            self.throttled += 1
            self.streak = 0
            now = time.time()
            if self.pause_until <= now:   # one slowdown per throttled burst
                self.rate = max(self.low, self.rate * 0.6)
                self.pause_until = now + self.cooldown
                self.cooldown = min(900.0, self.cooldown * 2)
                log(f"429 from the server: pausing {self.pause_until - now:.0f} s, "
                    f"then {self.rate:.2f} requests/s")


LIMITER = RateLimiter()


def fetch(url: str, attempts: int = 4) -> Optional[bytes]:
    """The body of `url`, gzip-compressed, or None when the server has no such file.

    Asks for a compressed transfer: PAE files are text and shrink about
    eight-fold, which matters on the compute nodes' slow connections.
    """
    import urllib.error
    import urllib.request

    attempt = 0
    while True:
        LIMITER.wait()
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                body = response.read()
                if response.headers.get("Content-Encoding", "").lower() != "gzip":
                    body = gzip.compress(body)
                LIMITER.success()
                return body
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code == 429:
                LIMITER.too_many()   # not the file's fault: wait and ask again
                continue
            attempt += 1
            if attempt == attempts:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            attempt += 1
            if attempt == attempts:
                raise
        time.sleep(2 ** attempt)


def download_one(root: str, accession: str) -> str:
    """"ok", "cached" or "missing" for one accession."""
    targets = {
        "model": f"{AFDB_FILES}/AF-{accession}-F1-model_v{AFDB_VERSION}.pdb",
        "pae": f"{AFDB_FILES}/AF-{accession}-F1-predicted_aligned_error_v{AFDB_VERSION}.json",
    }
    paths = {kind: model_path(root, accession, kind) for kind in targets}
    if all(os.path.exists(p) for p in paths.values()):
        return "cached"
    for kind, url in targets.items():
        if os.path.exists(paths[kind]):
            continue
        body = fetch(url)
        if body is None:
            return "missing"
        os.makedirs(os.path.dirname(paths[kind]), exist_ok=True)
        partial = f"{paths[kind]}.{os.getpid()}.part"
        with open(partial, "wb") as handle:
            handle.write(body)
        os.replace(partial, paths[kind])
    return "ok"


def run_download(args) -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    LIMITER.rate = args.rate
    with open(args.accessions) as handle:
        accessions = handle.read().split()
    if args.limit:
        accessions = accessions[: args.limit]
    counts = {"ok": 0, "cached": 0, "missing": 0, "error": 0}
    missing: List[str] = []
    errors: Dict[str, str] = {}
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, args.out, a): a for a in accessions}
        for done, future in enumerate(as_completed(futures), 1):
            accession = futures[future]
            try:
                status = future.result()
            except Exception as error:  # noqa: BLE001 -- recorded, retried on the next run
                status = "error"
                errors[accession] = repr(error)
            counts[status] += 1
            if status == "missing":
                missing.append(accession)
            if done % 1000 == 0:
                log(f"{done}/{len(accessions)} {counts} ({(time.time() - started) / 60:.1f} min)")
    summary = {"version": AFDB_VERSION, "accessions": len(accessions), "counts": counts,
               "throttled": LIMITER.throttled, "final_rate": LIMITER.rate,
               "missing": sorted(missing), "errors": errors}
    with open(os.path.join(args.out, "download_summary.json"), "wt") as handle:
        json.dump(summary, handle, indent=1)
    log(f"done: {counts} in {(time.time() - started) / 60:.1f} min")
    return 0 if not errors else 1


# -- features -----------------------------------------------------------------

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def parse_model(text: str):
    """An AlphaFold PDB file's text -> (sequence, C-alpha coordinates, pLDDT).

    Split out of `read_model` so the web service can read a model it fetched
    into memory without writing it to disk first.
    """
    import numpy as np

    residues: Dict[int, Tuple[str, Tuple[float, float, float], float]] = {}
    for line in text.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            residues[int(line[22:26])] = (
                THREE_TO_ONE.get(line[17:20], "X"),
                (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                float(line[60:66]),
            )
    if not residues:
        return None
    numbers = sorted(residues)
    if numbers != list(range(1, len(numbers) + 1)):
        return None  # AlphaFold DB models are complete and numbered from 1
    return (
        "".join(residues[n][0] for n in numbers),
        np.array([residues[n][1] for n in numbers], dtype=np.float32),
        np.array([residues[n][2] for n in numbers], dtype=np.float32),
    )


def parse_pae(text: str, length: int):
    """An AlphaFold PAE document's text -> the (n, n) matrix, or None."""
    import numpy as np

    payload = json.loads(text)
    if isinstance(payload, list):
        payload = payload[0]
    values = payload.get("predicted_aligned_error")
    if values is None:
        return None
    pae = np.asarray(values, dtype=np.float32)
    return pae if pae.shape == (length, length) else None


def read_model(root: str, accession: str, require_pae: bool = True):
    """(sequence, C-alpha coordinates (n, 3), pLDDT (n,), PAE (n, n) or None).

    The bulk AlphaFold archives carry models without predicted aligned error, so
    with `require_pae` off a model counts even when its PAE file is absent and
    the PAE channels are left missing (see `domaino.model.structure`).
    """
    import numpy as np

    paths = {kind: model_path(root, accession, kind) for kind in ("model", "pae")}
    if not os.path.exists(paths["model"]):
        return None
    has_pae = os.path.exists(paths["pae"])
    if require_pae and not has_pae:
        return None
    with gzip.open(paths["model"], "rt") as handle:
        parsed = parse_model(handle.read())
    if parsed is None:
        return None
    sequence, coords, plddt = parsed
    if not has_pae:
        return sequence, coords, plddt, None
    with gzip.open(paths["pae"], "rt") as handle:
        pae = parse_pae(handle.read(), len(sequence))
    if pae is None:
        return None
    return sequence, coords, plddt, pae


def chain_features(sequence: str, segments: Sequence[Sequence], models: Dict[str, object]):
    """Per-chain arrays, or (None, reason).

    Returns ``(plddt, distance, pae)`` over the chain's residues: pLDDT
    ``(L,)`` with NaN where missing, distances and PAE ``(L, L)`` with NaN
    where either residue is missing or the two come from different entries.
    """
    import numpy as np

    length = len(sequence)
    source = np.full(length, -1, dtype=np.int64)       # which segment's model
    position = np.full(length, -1, dtype=np.int64)     # 0-based model residue
    matched = compared = 0
    accessions: List[str] = []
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
    if not compared:
        return None, "no_model"
    if matched / compared < MIN_IDENTITY:
        return None, "sequence_mismatch"
    plddt = np.full(length, np.nan, dtype=np.float32)
    distance = np.full((length, length), np.nan, dtype=np.float32)
    pae = np.full((length, length), np.nan, dtype=np.float32)
    for index, accession in enumerate(accessions):
        _, coords, model_plddt, model_pae = models[accession]
        rows = np.nonzero(source == index)[0]
        at = position[rows]
        plddt[rows] = model_plddt[at]
        xyz = coords[at]
        distance[np.ix_(rows, rows)] = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
        if model_pae is not None:
            pae[np.ix_(rows, rows)] = model_pae[np.ix_(at, at)]
    return (plddt, distance, pae), "ok"


def run_features(args) -> int:
    from ..model.structure import StructureWriter, structure_store_path

    with open(os.path.join(args.data, "mapping.json")) as handle:
        mapping = json.load(handle)
    chains = sorted(c for c, e in mapping.items() if args.split in e["splits"])
    path = structure_store_path(args.embeddings_root, args.split)
    if os.path.exists(os.path.join(path, "index.json")) and not args.overwrite:
        log(f"{path} exists; use --overwrite")
        return 1
    counts: Dict[str, int] = {}
    cache: Dict[str, object] = {}
    started = time.time()
    with StructureWriter(path, source=f"AlphaFold DB v{AFDB_VERSION}") as writer:
        for done, chain_id in enumerate(chains, 1):
            entry = mapping[chain_id]
            models = {}
            for accession in {s[0] for s in entry["segments"]}:
                if accession not in cache:
                    if len(cache) > 2000:
                        cache.clear()
                    cache[accession] = read_model(args.raw, accession,
                                                 require_pae=not args.allow_missing_pae)
                if cache[accession] is not None:
                    models[accession] = cache[accession]
            features, reason = chain_features(entry["sequence"], entry["segments"], models)
            if not entry["segments"]:
                reason = "no_sifts"
            counts[reason] = counts.get(reason, 0) + 1
            if features is not None:
                if all(model[3] is None for model in models.values()):
                    counts["ok_without_pae"] = counts.get("ok_without_pae", 0) + 1
                writer.add(chain_id, *features)
            if done % 5000 == 0:
                log(f"{done}/{len(chains)} {counts} ({(time.time() - started) / 60:.1f} min)")
    with open(os.path.join(path, "coverage.json"), "wt") as handle:
        json.dump({"split": args.split, "chains": len(chains), "counts": counts}, handle, indent=1)
    log(f"{args.split}: {counts}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("map")
    p.add_argument("--records", default="data/processed/dataset_v2/chains.cath.jsonl.gz")
    p.add_argument("--manifest", default="data/manifests/dataset_v3")
    p.add_argument("--splits", default=",".join(SPLITS))
    p.add_argument("--sifts", default="data/raw/sifts/pdb_chain_uniprot.tsv.gz")
    p.add_argument("--out", default="data/processed/afdb_v6")
    p = sub.add_parser("download")
    p.add_argument("--accessions", default="data/processed/afdb_v6/accessions.txt")
    p.add_argument("--out", default="data/raw/afdb_v6")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rate", type=float, default=2.0, help="starting requests per second")
    p.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("features")
    p.add_argument("--split", required=True)
    p.add_argument("--allow-missing-pae", action="store_true",
                   help="keep a model whose predicted aligned error was never downloaded; "
                        "the PAE channels are then missing, which only a model trained with "
                        "structure_pae_optional can read")
    p.add_argument("--data", default="data/processed/afdb_v6")
    p.add_argument("--raw", default="data/raw/afdb_v6")
    p.add_argument("--embeddings-root", default="data/processed/dataset_v2/embeddings")
    p.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    return {"map": run_map, "download": run_download, "features": run_features}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
