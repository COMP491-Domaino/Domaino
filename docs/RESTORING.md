# What Domaino needs, and how to restore it

Written because VALAR wiped `/scratch` on 2026-12-23. Everything Domaino cannot
regenerate was copied to `/home/erkmenerken22/` before that date; everything left
behind was left on purpose, because it rebuilds faster than it copies. This
document says which is which, what each rebuild costs, and in what order to do
it.

The short version: **nothing essential needs downloading again.** The slow
downloads (AlphaFold, the PDB, CATH, ECOD) are preserved. What is gone is
derived data — embeddings and structure feature stores — which regenerate from
the preserved record files at about 29,000 residues per second on one GPU.

---

## 1. What is in `/home` and what it is for

```
/home/erkmenerken22/
  Domaino/
    Domaino/                   the repository, including .git and manuscript/
      data/manifests/          which chain is in which split, every dataset version
      data/processed/          record files and checkpoints only (no embeddings)
      data/raw/                the source downloads (see below)
      reports/                 every benchmark table and run record
    release_v1.0/              the shipped T4.6 checkpoint and its pretraining
  tools/                       chainsaw, merizo, UniDoc, DCTdomain, DeepDom
  research_notes/
  .cache/torch/                ESM-2 weights (2.5 GB) - the default TORCH_HOME
```

### The parts that matter most

| what | where | why it cannot be regenerated |
|---|---|---|
| Dataset record files | `data/processed/*/chains*.jsonl.gz` | **these are the datasets.** Sequences, domain boundaries and CATH labels for every chain. Every embedding rebuilds from them |
| Split manifests | `data/manifests/` | which chain is in train, validation, test or benchmark, for every dataset version. Without these the splits are not reproducible |
| Trained checkpoints | `data/processed/*/checkpoints*/*.pt` | ~140 files. Includes the released T4.6, the TED pretraining, and the dataset_v5/v6 experiments |
| ECOD benchmark structures | `data/processed/ecod_v296/structures/` | 14,086 PDB files written with SEQRES numbering. Rebuildable from RCSB in ~4 h, but every competitor result was produced from exactly these files |
| Competitor outputs | `data/processed/ecod_v296/results/` | Chainsaw, Merizo, UniDoc, AFragmenter, DCTdomain, DeepDom answers. Regenerating all of them costs about 10 CPU-hours |
| AlphaFold downloads | `data/raw/afdb_v6/`, `afdb_v6_bulk/` | 31.6 GB. EBI throttles to roughly one request a second; re-downloading is most of a day |

---

## 2. What was deliberately left behind

**All embedding and structure stores**, 966 GB in total, under
`data/processed/*/embeddings/`. Measured rebuild costs on one A100, from the
preserved records:

| store | size | rebuild |
|---|---:|---|
| TED pre-training, 995,000 chains | 589 GB | ~2.3 GPU-hours |
| dataset_v2 train, 57,773 chains | 41 GB | **9.3 min** (measured when first built) |
| dataset_v5/v6 train, 112,659 sequences | 79 GB | ~25 min |
| benchmark_ecod, 14,549 chains | 12 GB | ~4 min |
| AlphaFold structure stores | 31 GB | minutes, from `data/raw/afdb_v6*` |

Also left behind on purpose: dataset_v2's layer-ablation stores
(L17/L25/L29/L31 and contacts, ~190 GB) because the layer choice is settled and
reported; `ted_pretrain_v1`; `data/raw/gene3d_v21` because Gene3D is out of the
project; `data/raw/pfam` and `data/raw/uniprot`, used only by dataset_v1 and by
the TED leakage check; and `data/raw/ted` (28 GB), needed only to rebuild the
TED record file, which is itself preserved.

`data/raw/benchmarks/cathe2/data.zip` (36.8 GB) was replaced by
`test_domains.txt`, the 6,712 CATHe2 test-domain identifiers extracted from it.
`configs/dataset_v1.json` and `dataset_v2.json` already point at the small file.

---

## 3. Restoring a working tree on a fresh `/scratch`

### Step 1 - put the repository back

```bash
mkdir -p /scratch/erkmenerken22
cp -a /home/erkmenerken22/Domaino /scratch/erkmenerken22/
cp -a /home/erkmenerken22/tools   /scratch/erkmenerken22/
```

Working on `/scratch` is worth it: it is the faster filesystem, and the
embeddings that land there are disposable by design.

### Step 2 - ESM-2 weights

`/home/erkmenerken22/.cache/torch` already holds `esm2_t33_650M_UR50D`, which is
the model Domaino uses, and it is the default `TORCH_HOME`, so nothing is
needed. Only set `TORCH_HOME` if you want the cache on `/scratch`. DCTdomain
additionally wants `esm2_t30_150M_UR50D`; if it is absent, fair-esm downloads it
(~600 MB) on first use.

### Step 3 - rebuild the embeddings you actually need

Nothing needs all of them. For inference with the released model, none at all.

```bash
# fine-tuning or evaluating on the time split
PYTHONPATH=src python -m domaino.model.embed \
    --config configs/finetune_timesplit_cathval.json --split train
PYTHONPATH=src python -m domaino.model.embed \
    --config configs/finetune_timesplit_cathval.json --split validation

# the benchmark
PYTHONPATH=src python -m domaino.model.embed \
    --config configs/finetune_timesplit_cathval.json --split benchmark_ecod
```

Then the AlphaFold structure stores, from the preserved raw files:

```bash
PYTHONPATH=src python -m domaino.data.afdb features \
    --config configs/finetune_timesplit_cathval.json --split train \
    --allow-missing-pae
```

Note that `dataset_v6` reaches its train and benchmark stores through symlinks
into `dataset_v5`; recreate those symlinks or build the stores under v6
directly.

---

## 4. The external tools, and the traps in each

All five are preserved under `/home/erkmenerken22/tools`, but each needed a
non-obvious fix to run on this cluster. If they are ever reinstalled from
scratch, these are the things that cost time to discover.

### Chainsaw
`git clone https://github.com/JudeWells/chainsaw`, runs in the `merizo` env.

**Its default post-processing is not what its paper reports.** The published
CATH1363 predictions were made with `--no_post_processing`; the default trims
every domain back to its outermost secondary-structure residue and deletes
domains that are short, disordered, or have fewer than two secondary-structure
components. Running it with defaults scores a different method, and on CATH1363
that difference is worth about 0.10 IoU. Always pass
`--no_post_processing --use_first_chain`.

### Merizo
`git clone https://github.com/psipred/Merizo`.

**The `merizo` conda env ships a CPU-only torch (2.14.1+cpu)**, so `-d cuda`
silently runs on the CPU. Run it under the `domaino` env's CUDA torch with its
missing dependencies on `PYTHONPATH`:

```bash
pip install --no-deps --target <dir> rotary_embedding_torch einops natsort \
    matplotlib contourpy cycler fonttools kiwisolver pyparsing pillow \
    python-dateutil packaging
MPLBACKEND=Agg PYTHONPATH=<dir> python predict.py -d cuda -i <absolute paths>
```

Two further traps: `predict.py` **silently skips any input it cannot stat**, so
paths must be absolute (its "cannot find file" branch is commented out); and its
own try/except is commented out, so one unparsable structure — a residue with no
CA atom — kills every chain after it in the same invocation. Chunk the input and
retry from past the last answer; see `scripts/benchmark/merizo_cpu2.slurm`.

### UniDoc
Download `UniDoc_20251022.tgz` from
<https://yanglab.qd.sdu.edu.cn/UniDoc/download/>.

**The shipped `bin/UniDoc_struct` needs a newer glibc than RHEL 8 provides.**
Build it from the included source instead:

```bash
g++ -std=c++0x -O3 -ffast-math -o bin/UniDoc_struct src/UniDoc_struct.cpp -lm
```

Verify by reproducing their example: `./UniDoc_struct ../example/1a4i.pdb A
pdb_ss` must print `2~240,251~296`. It shells out to `./stride` and writes
`pdb_ss` into the working directory, so each chain needs its own directory with
`stride` symlinked in — otherwise it segfaults, and parallel workers overwrite
each other. It segfaults on about 11% of structures regardless.

### DCTdomain
`git clone https://github.com/mgtools/DCTdomain`, then `g++ -O2 -o src/RecCut
src/RecCut.cpp`. Runs under the `domaino` env with `faiss-cpu` installed to a
target directory and `--noindex --nonpz`. **Raise `--maxlen` from its default of
500** (we use 4200), or long chains are cut into 200-residue windows. Verify by
reproducing its shipped `test/example.dom`.

Note it is published as a similarity-search method; the domain cutter RecCut is
an internal component, so report it as such.

### DeepDom
`git clone https://github.com/yuexujiang/DeepDom`, runs in the `deepdom` env
(Python 3.7, TensorFlow 1.15, Keras 2.3). Weights are in the repository. It
returns **one score per residue, not domains**: its training labels mark a
±20-residue window around each true boundary, so the profile is a boundary
probability. `domaino.train.run_sequence_parsers` converts it, with the
threshold and minimum domain length fitted on a validation split.

---

## 5. Reproducing the comparison

Every job script used to produce the published tables is in
`scripts/benchmark/`. The order is:

1. `cath1363_structures.sh` / `domaino.data.benchmark_structures` — write the
   per-chain PDB files, numbered by `label_seq_id` so every method reads the
   same numbering.
2. `chainsaw_nopost.slurm`, `merizo_cpu2.slurm`, `unidoc.slurm`,
   `afragmenter.slurm`, `seq_parsers.slurm` — the competitor runs.
3. `domaino.train.compare_methods` — one metric implementation for all of them.

**Numbering, which cost a day to get right:** Chainsaw's documentation says it
numbers residues consecutively from 1, but it echoes the numbering of the file
it read. Because `benchmark_structures` writes `label_seq_id`, its answers are
already sequence positions and need no conversion. Merizo and UniDoc behave the
same way. Using `+consecutive` where it is not wanted shifts every boundary by
the size of the leading gap and cost Chainsaw 0.05 IoU before it was caught.
Check a new tool the same way: if a chopping ends past the number of resolved
residues, the tool is echoing the input numbering.

---

## 6. State as of 2026-12-22

- **The shipped model is T4.6** (`release_v1.0/domaino_t46.pt`). Both time-split
  retrains, dataset_v5 and dataset_v6, failed to beat it on the ECOD benchmark:
  0.819 and 0.807 against 0.818, and both lose on multidomain and discontinuous
  chains while gaining on single-domain ones.
- **Chainsaw's numbers in `reports/benchmarks/ecod_v296/` are a lower bound**
  until the `--no_post_processing` re-run is scored.
- The manuscript draft is in `manuscript/`; pending numbers are macros in
  `placeholders.tex` that render in red.
