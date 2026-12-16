"""TED pretraining set built on UniProt sequences (task T3.3).

    PYTHONPATH=src python -m domaino.data.ted_pretrain <stage> [options]

TED v5 chops every AlphaFold DB v4 model (214 million chains) but ships no
sequences, and the dataset build kept only TED chains whose sequence matches a
PDB chain already in CATH -- which adds no new proteins. This builds a separate
pretraining set from TED chains whose sequence is a UniRef50 representative
(UniProt 2026_04), matched on the sequence MD5 TED publishes. So every protein
in the set comes from a different 50%-identity cluster, and its sequence is
exactly the one TED chopped (a sequence that changed since 2021 simply does not
match and drops out).

Stages, each reading the previous one's output in --out:

  uniref-index  MD5 of every UniRef50 representative       -> uniref50_md5.npy
  candidates    TED chains passing the quality filter whose
                MD5 is a UniRef50 representative            -> candidates.tsv
  sample        a seeded, multidomain-enriched sample       -> sample.tsv
  sequences     the sample's sequences from UniRef50        -> sample.fasta
  leakage       MMseqs2 search of the sample against every
                CATH validation, test and Chainsaw sequence -> leakage.m8, excluded.txt
  finalize      records with TED's CATH labels, the final
                selection and its train/validation splits   -> chains.ted.jsonl.gz, splits

Quality filter: 50-1,500 residues, at least one domain, and every domain TED
found is high-consensus (all three of Merizo, UniDoc and Chainsaw agree), with
no medium or low-consensus cut anywhere in the chain. On CATH chains TED also
covers, all-high chains match CATH's domain count 93% of the time.

Leakage: a sample protein with any hit of >= 30% identity over >= 50 aligned
residues to a CATH evaluation chain is dropped, so pretraining cannot see a
homologue of anything Domaino is validated, tested or benchmarked on.

The defaults build ted_pretrain_v2: 1,000,000 chains (25% continuous
multidomain, 30% with a discontinuous domain), seed 20261129. The released
model was pretrained on ted_pretrain_v3, which `domaino.data.clean_ted` derives
from it by a stricter leakage search against dataset_v3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

DEFAULT_OUT = "data/processed/ted_pretrain_v2"
DEFAULT_MANIFEST = "data/manifests/ted_pretrain_v2"
UNIREF = "data/raw/uniprot/2026_04/uniref50.fasta.gz"
TED_CHAINS = "data/raw/ted/v5/ted_214m_per_chain_segmentation.tsv.gz"
TED_DOMAINS = "data/raw/ted/v5/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz"
CATH_RECORDS = "data/processed/dataset_v2/chains.cath.jsonl.gz"
CATH_MANIFEST = "data/manifests/dataset_v2"
EVALUATION_SPLITS = ("validation", "test", "benchmark_chainsaw")


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def stream_lines(path: str) -> Iterator[str]:
    """Lines of a gzipped file, decompressed by a separate zcat process."""
    process = subprocess.Popen(["zcat", path], stdout=subprocess.PIPE, text=True,
                               bufsize=1 << 20)
    assert process.stdout is not None
    yield from process.stdout
    if process.wait() != 0:
        raise RuntimeError(f"zcat {path} failed")


def iter_fasta(path: str) -> Iterator[Tuple[str, str]]:
    """``(header, sequence)`` pairs from a gzipped or plain FASTA file."""
    lines = stream_lines(path) if path.endswith(".gz") else open(path, "rt")
    header, parts = None, []
    for line in lines:
        if line.startswith(">"):
            if header is not None:
                yield header, "".join(parts)
            header, parts = line[1:].rstrip("\n"), []
        else:
            parts.append(line.strip())
    if header is not None:
        yield header, "".join(parts)


def md5_prefix(md5_hex: str) -> int:
    """The first 64 bits of an MD5, for compact sorted-array membership tests."""
    return int(md5_hex[:16], 16)


# -- stages -------------------------------------------------------------------


def stage_uniref_index(args) -> None:
    import numpy as np

    prefixes = []
    started = time.time()
    for count, (_, sequence) in enumerate(iter_fasta(args.uniref), start=1):
        prefixes.append(md5_prefix(hashlib.md5(sequence.encode()).hexdigest()))
        if count % 5_000_000 == 0:
            log(f"  {count:,} representatives ({(time.time() - started) / 60:.1f} min)")
    array = np.unique(np.array(prefixes, dtype=np.uint64))
    np.save(os.path.join(args.out, "uniref50_md5.npy"), array)
    log(f"{len(prefixes):,} UniRef50 representatives, {len(array):,} distinct MD5 prefixes")


def chain_passes(fields: List[str], min_length: int, max_length: int) -> bool:
    """TED per-chain row: length in range, >= 1 domain, all of them high."""
    try:
        length, high, medium, low = (int(fields[i]) for i in (2, 3, 4, 5))
    except (IndexError, ValueError):
        return False
    return min_length <= length <= max_length and high >= 1 and medium == 0 and low == 0


def stage_candidates(args) -> None:
    import numpy as np

    known = np.load(os.path.join(args.out, "uniref50_md5.npy"))
    stats = {"ted_chains": 0, "pass_filter": 0, "uniref50_match": 0, "duplicate_md5": 0,
             "multidomain": 0}
    seen = set()
    path = os.path.join(args.out, "candidates.tsv")
    pending: List[List[str]] = []

    def flush(out) -> None:
        if not pending:
            return
        query = np.array([md5_prefix(f[1]) for f in pending], dtype=np.uint64)
        where = np.searchsorted(known, query).clip(max=len(known) - 1)
        for fields, hit in zip(pending, known[where] == query):
            if not hit:
                continue
            stats["uniref50_match"] += 1
            if fields[1] in seen:
                stats["duplicate_md5"] += 1
                continue
            seen.add(fields[1])
            high = int(fields[3])
            stats["multidomain"] += high >= 2
            out.write(f"{fields[0]}\t{fields[1]}\t{fields[2]}\t{high}\t{fields[6]}\n")
        pending.clear()

    started = time.time()
    with open(path, "wt") as out:
        out.write("chain_id\tmd5\tlength\tn_domains\tchopping\n")
        for line in stream_lines(args.ted_chains):
            stats["ted_chains"] += 1
            fields = line.rstrip("\n").split("\t")
            if chain_passes(fields, args.min_length, args.max_length):
                stats["pass_filter"] += 1
                pending.append(fields)
                if len(pending) >= 1_000_000:
                    flush(out)
            if stats["ted_chains"] % 20_000_000 == 0:
                log(f"  {stats['ted_chains']:,} TED chains, {stats['pass_filter']:,} pass, "
                    f"{len(seen):,} kept ({(time.time() - started) / 60:.1f} min)")
        flush(out)
    stats["candidates"] = len(seen)
    write_json(os.path.join(args.out, "candidates_stats.json"), stats)
    log(json.dumps(stats))


def stratum(n_domains: int, discontinuous: bool, args) -> str:
    """Which sampling group a chain falls in.

    With --discontinuous-fraction 0 (v1) there are two groups, multidomain and
    single; otherwise chains holding a discontinuous domain form a third group
    of their own and the multidomain group keeps only continuous chains.
    """
    if args.discontinuous_fraction > 0 and discontinuous:
        return "discontinuous"
    return "multidomain" if n_domains >= 2 else "single"


def group_targets(total: int, args) -> Dict[str, int]:
    """How many chains each group should contribute to `total`."""
    if args.discontinuous_fraction > 0:
        disc = int(round(total * args.discontinuous_fraction))
        multi = int(round(total * args.multidomain_fraction))
        return {"discontinuous": disc, "multidomain": multi, "single": total - disc - multi}
    multi = int(round(total * args.multidomain_fraction))
    return {"multidomain": multi, "single": total - multi}


def stratified_pick(groups: Dict[str, list], total: int, args, rng) -> list:
    """Draw each group's share; a group that runs short leaves its shortfall
    unfilled rather than silently changing the mix."""
    chosen = []
    for name, want in group_targets(total, args).items():
        pool = groups.get(name, [])
        chosen.extend(rng.sample(pool, min(len(pool), want)))
    rng.shuffle(chosen)
    return chosen


def stage_sample(args) -> None:
    groups: Dict[str, List[str]] = {}
    with open(os.path.join(args.out, "candidates.tsv")) as handle:
        next(handle)
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            name = stratum(int(fields[3]), "_" in fields[4], args)
            groups.setdefault(name, []).append(line)
    chosen = stratified_pick(groups, args.sample, args, random.Random(args.seed))
    with open(os.path.join(args.out, "sample.tsv"), "wt") as out:
        out.write("chain_id\tmd5\tlength\tn_domains\tchopping\n")
        out.writelines(chosen)
    sizes = {k: len(v) for k, v in groups.items()}
    log(f"sampled {len(chosen):,} of {sum(sizes.values()):,} candidates; groups {sizes}; "
        f"targets {group_targets(args.sample, args)}")


def read_sample(out_dir: str, name: str = "sample.tsv") -> List[List[str]]:
    with open(os.path.join(out_dir, name)) as handle:
        next(handle)
        return [line.rstrip("\n").split("\t") for line in handle]


def stage_sequences(args) -> None:
    wanted = {row[1] for row in read_sample(args.out)}
    found = 0
    with open(os.path.join(args.out, "sample.fasta"), "wt") as out:
        for _, sequence in iter_fasta(args.uniref):
            digest = hashlib.md5(sequence.encode()).hexdigest()
            if digest in wanted:
                out.write(f">{digest}\n{sequence}\n")
                wanted.discard(digest)
                found += 1
    log(f"wrote {found:,} sequences; {len(wanted):,} not found")


def evaluation_sequences(records_path: str, manifest_dir: str) -> Dict[str, str]:
    """Distinct sequences of every CATH evaluation partition, keyed by MD5."""
    from .schema import read_jsonl

    members = set()
    for split in EVALUATION_SPLITS:
        with open(os.path.join(manifest_dir, "splits", f"{split}.txt")) as handle:
            members.update(handle.read().split())
    sequences = {}
    for record in read_jsonl(records_path):
        if record.chain_id in members and record.sequence:
            sequences[hashlib.md5(record.sequence.encode()).hexdigest()] = record.sequence
    return sequences


def stage_leakage(args) -> None:
    evaluation = evaluation_sequences(args.cath_records, args.cath_manifest)
    target = os.path.join(args.out, "cath_evaluation.fasta")
    with open(target, "wt") as out:
        for digest, sequence in evaluation.items():
            out.write(f">{digest}\n{sequence}\n")
    log(f"{len(evaluation):,} distinct CATH evaluation sequences")
    hits = os.path.join(args.out, "leakage.m8")
    command = [
        args.mmseqs, "easy-search", os.path.join(args.out, "sample.fasta"), target, hits,
        os.path.join(args.out, "mmseqs_tmp"), "--threads", str(args.threads),
        "-s", "7.5", "-e", "1e-3", "--min-seq-id", str(args.min_identity),
        "--format-output", "query,target,fident,alnlen,evalue",
    ]
    log(" ".join(command))
    subprocess.run(command, check=True)
    excluded = set()
    with open(hits) as handle:
        for line in handle:
            query, _, identity, length, _ = line.split("\t")
            if float(identity) >= args.min_identity and int(length) >= args.min_aligned:
                excluded.add(query)
    with open(os.path.join(args.out, "excluded.txt"), "wt") as out:
        out.writelines(f"{digest}\n" for digest in sorted(excluded))
    log(f"{len(excluded):,} sample proteins excluded as homologues of CATH evaluation chains")


def stage_finalize(args) -> None:
    from .schema import write_jsonl
    from .sources import ted as ted_mod

    with open(os.path.join(args.out, "excluded.txt")) as handle:
        excluded = set(handle.read().split())
    sequences = {header: sequence for header, sequence in
                 iter_fasta(os.path.join(args.out, "sample.fasta"))}
    rows = [r for r in read_sample(args.out) if r[1] not in excluded and r[1] in sequences]
    by_chain = {r[0]: r for r in rows}
    log(f"{len(rows):,} sample proteins survive the leakage filter")

    domain_rows = ted_mod.iter_domain_rows(args.ted_domains, keep_chains=set(by_chain))
    records = ted_mod.build_records(
        domain_rows,
        chain_lengths={c: int(r[2]) for c, r in by_chain.items()},
        chain_md5={c: r[1] for c, r in by_chain.items()},
        sequences_by_md5=sequences,
    )
    kept, dropped = [], {"domain_count_mismatch": 0, "low_plddt": 0, "flagged": 0}
    for record in records:
        if record.n_domains != int(by_chain[record.chain_id][3]):
            dropped["domain_count_mismatch"] += 1
            continue
        plddts = [d.quality.get("plddt") for d in record.domains]
        if any(p is None or p < args.min_plddt for p in plddts):
            dropped["low_plddt"] += 1
            continue
        if record.flags:
            dropped["flagged"] += 1
            continue
        kept.append(record)
    log(f"{len(kept):,} records pass the label checks; dropped {dropped}")

    rng = random.Random(args.seed)
    groups: Dict[str, list] = {}
    for record in kept:
        groups.setdefault(
            stratum(record.n_domains, record.has_discontinuous_domain, args), []
        ).append(record)
    log(f"label-checked records per group: { {k: len(v) for k, v in groups.items()} }")
    final = stratified_pick(groups, args.size, args, rng)
    validation = {r.chain_id for r in final[: args.validation]}
    for record in final:
        record.split = "validation" if record.chain_id in validation else "train"

    records_path = os.path.join(args.out, "chains.ted.jsonl.gz")
    write_jsonl(records_path, final)
    splits_dir = os.path.join(args.manifest, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    for split in ("train", "validation"):
        with open(os.path.join(splits_dir, f"{split}.txt"), "wt") as out:
            out.writelines(f"{r.chain_id}\n" for r in final if r.split == split)
    labelled = sum(1 for r in final for d in r.domains if d.label_depth != "none")
    summary = {
        "source": "TED v5 chains whose sequence is a UniRef50 (UniProt 2026_04) representative",
        "filter": {"length": [args.min_length, args.max_length], "consensus": "all domains high",
                   "min_plddt": args.min_plddt},
        "leakage": {"min_identity": args.min_identity, "min_aligned": args.min_aligned,
                    "against": list(EVALUATION_SPLITS), "excluded": len(excluded)},
        "chains": len(final),
        "train": len(final) - len(validation),
        "validation": len(validation),
        "multidomain": sum(1 for r in final if r.n_domains >= 2),
        "discontinuous": sum(1 for r in final if r.has_discontinuous_domain),
        "domains": sum(r.n_domains for r in final),
        "domains_with_cath_label": labelled,
        "residues": sum(r.length for r in final),
        "dropped_before_selection": dropped,
        "seed": args.seed,
    }
    write_json(os.path.join(args.manifest, "summary.json"), summary)
    log(json.dumps(summary))


def write_json(path: str, payload) -> None:
    with open(path, "wt") as handle:
        json.dump(payload, handle, indent=1)


STAGES = {
    "uniref-index": stage_uniref_index,
    "candidates": stage_candidates,
    "sample": stage_sample,
    "sequences": stage_sequences,
    "leakage": stage_leakage,
    "finalize": stage_finalize,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=list(STAGES))
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--uniref", default=UNIREF)
    parser.add_argument("--ted-chains", default=TED_CHAINS)
    parser.add_argument("--ted-domains", default=TED_DOMAINS)
    parser.add_argument("--cath-records", default=CATH_RECORDS)
    parser.add_argument("--cath-manifest", default=CATH_MANIFEST)
    parser.add_argument("--min-length", type=int, default=50)
    parser.add_argument("--max-length", type=int, default=1500)
    parser.add_argument("--sample", type=int, default=2_400_000,
                        help="proteins carried into the leakage and label checks")
    parser.add_argument("--size", type=int, default=1_000_000, help="final set size")
    parser.add_argument("--validation", type=int, default=5_000)
    parser.add_argument("--multidomain-fraction", type=float, default=0.25,
                        help="share of (continuous, with --discontinuous-fraction) multidomain chains")
    parser.add_argument("--discontinuous-fraction", type=float, default=0.3,
                        help="share of chains holding a discontinuous domain; 0 = no separate group (v1)")
    parser.add_argument("--min-plddt", type=float, default=80.0)
    parser.add_argument("--min-identity", type=float, default=0.3)
    parser.add_argument("--min-aligned", type=int, default=50)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for name in args.stages:
        log(f"stage {name}")
        STAGES[name](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
