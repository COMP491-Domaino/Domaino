# Domaino

Protein domain boundary prediction and CATH classification from sequence.

Domaino predicts where each domain of a protein begins and ends, including
domains made of several separated sequence segments, and assigns every domain a
hierarchical CATH classification (Class, Architecture, Topology, Homologous
superfamily). It reads the amino-acid sequence through a frozen ESM-2 protein
language model and, when one exists, the protein's predicted structure from the
AlphaFold Protein Structure Database.

COMP 491 Computer Engineering Design, Koç University. Advisor: Prof. Dr. Attila
Gürsoy.

[Final model](#final-model-t46) · [Results](#results) ·
[Quick start](#quick-start) · [Repository layout](#repository-layout) ·
[Data](#reproducing-the-dataset-from-scratch) ·
[Training](#training-the-final-model) · [Evaluation](#evaluation) ·
[Web platform](#web-platform-work-package-4)

## Final model (T4.6)

T4.6 is the model this repository releases. Model versions continue the
numbering of the work-package-3 experiments (T3.3, T3.4, …), so T4.1 and T4.6
here name model versions, not the work-package-4 tasks with the same numbers.
It reads two inputs:

* the **sequence**, as last-layer residue embeddings of ESM-2 650M
  (`esm2_t33_650M_UR50D`), which stays frozen and is cached on disk;
* the chain's **AlphaFold DB model** (v6), found through its UniProt entry with
  SIFTS: per-residue confidence (pLDDT), Cα–Cα distances and the predicted
  aligned error (PAE). A chain without a usable model is read as
  structure-missing, and the model then works from the sequence alone.

```
        sequence                                 AlphaFold DB model
           │                                 (pLDDT, Cα distances, PAE)
  ESM-2 650M, frozen                                     │
  1280 values per residue                 ┌──────────────┴──────────────┐
           │                      18 residue features             12 pair maps
  dilated convolution trunk               │                             │
  6 blocks, 256 channels                  │                             │
           │ ◄───────── added ────────────┘                             │
  8 self-attention layers ◄─────────── per-head attention bias ─────────┤
           │                                                            │
     ┌─────┴────────────────┬───────────────────────┐                   │
 residue head          pair head, rank 64      CATH classifier          │
 linker / domain /     same-domain logits      C → A → T → H            │
 boundary                   ▲                  for each domain          │
     │                      └──── added ──── 2D pair branch, 32 channels┘
     └──────► decoder ◄─────┘
              domains, continuous or discontinuous, with their CATH codes
```

| Part | What it does |
|---|---|
| Trunk | six dilated residual convolution blocks (dilations 1 to 32), then eight self-attention layers with a learned relative-position bias, all 256 channels wide |
| Structure inputs | 18 residue features (pLDDT, a has-structure flag, and insulation profiles of the contact and PAE maps at windows of 8 to 64 residues) are added before attention. 12 pair maps (six Cα-distance and five PAE radial-basis channels, plus validity) bias every attention head and feed a 2D convolutional branch whose output is added to the same-domain logits. All three paths start at zero, so fine-tuning starts exactly from the sequence-only model |
| Residue head | probability of linker, domain interior or domain boundary for each residue |
| Pair head | probability that two residues belong to the same domain, from a rank-64 factorisation |
| Decoder | proposes cuts at boundary peaks and fixed windows, then merges neighbouring and distant blocks while the pair matrix's likelihood improves, which is what lets a domain be discontinuous. Its thresholds are tuned on the validation split and stored in the checkpoint |
| Classifier | hierarchical C → A → T → H on each domain's pooled features. The path is decoded jointly, and the superfamily (H) is withheld when it is not confident. It is retrained on the frozen network after fine-tuning |
| Size | 8.8 M trainable parameters; ESM-2's 650 M stay frozen |

Training runs in two stages:

1. **Pretraining** on 988,145 UniRef50 proteins whose domains TED annotates,
   sequence only (about 9 GPU hours on one A100).
2. **Fine-tuning** on CATH 4.4 (`dataset_v3`: 48,412 distinct training
   sequences) with the AlphaFold inputs, about 12 GPU hours. Each training chain
   has a 15% chance of having its structure hidden, so the sequence-only mode
   stays trained. Decoder tuning and classifier retraining follow (about 35
   minutes).

T4.1 is the same model without the AlphaFold inputs. It is kept as the
sequence-only reference (`configs/finetune_cath.json`).

## Results

Domaino numbers are the mean ± standard deviation over three training seeds.
The metrics follow the published methods' definitions (`src/domaino/paper_metrics.py`):

* **IoU**: intersection over union between each true domain and its matched
  predicted domain;
* **domains correct**: the share of a chain's true domains matched at
  IoU ≥ 0.8, averaged over chains;
* **NDO**: normalised domain overlap;
* **boundary MCC ±20**: Matthews correlation of boundary residues within 20
  residues of a true boundary, as DeepDom defines it.

### Our benchmark: held-out CATH chains

The test split of `dataset_v3`: 4,650 CATH 4.4 chains, one per distinct
sequence. None shares 30% or more identity over 50 or more residues with any
training, validation or pretraining sequence, and the split was never used to
choose anything.

| Chains | Count | IoU, T4.1 | IoU, T4.6 | Domains correct, T4.1 | Domains correct, T4.6 |
|---|---|---|---|---|---|
| all | 4,650 | 0.872 ± 0.002 | 0.879 ± 0.003 | 0.819 ± 0.003 | 0.831 ± 0.004 |
| single-domain | 3,304 | 0.922 ± 0.001 | 0.924 ± 0.004 | 0.894 ± 0.006 | 0.899 ± 0.006 |
| multidomain | 1,346 | 0.751 ± 0.005 | 0.768 ± 0.002 | 0.634 ± 0.005 | 0.664 ± 0.004 |
| with a discontinuous domain | 558 | 0.718 ± 0.007 | 0.736 ± 0.006 | 0.558 ± 0.007 | 0.600 ± 0.003 |
| deposited after AlphaFold2's training cutoff | 396 | 0.863 ± 0.005 | 0.869 ± 0.006 | 0.815 ± 0.009 | 0.819 ± 0.008 |
| no usable AlphaFold model | 579 | 0.850 ± 0.002 | 0.850 ± 0.007 | 0.784 ± 0.002 | 0.782 ± 0.010 |

IoU is averaged over true domains with equal weight. The AlphaFold inputs help
most where boundaries are hardest, on multidomain and discontinuous chains.
Without an AlphaFold model, T4.6 scores the same as the sequence-only model.

CATH classification is the same for both models. T4.6 classifies the 6,299
labelled true domains with accuracy 0.913 at C, 0.805 at A, 0.685 at T and
0.468 at H, where a withheld H counts as wrong; it gives an H label for 57% of
domains. Full tables:
[`reports/benchmarks/own_test/test.md`](reports/benchmarks/own_test/test.md).

### Chainsaw CATH1363 benchmark

These are the test chains of Chainsaw's CATH1363 benchmark that are in CATH 4.4.
Domaino's training and pretraining data hold no sequence related to any of them.

| Method | Input | IoU (length-weighted) | Domains correct | NDO | Boundary MCC ±20 |
|---|---|---|---|---|---|
| Chainsaw | experimental structure | 0.880 | 0.787 | 0.896 | 0.641 |
| Merizo¹ | experimental structure | 0.851 | 0.721 | 0.860 | 0.668 |
| **Domaino T4.6** | sequence + AlphaFold DB model | 0.827 ± 0.004 | 0.718 ± 0.012 | 0.851 ± 0.007 | 0.546 ± 0.010 |
| Domaino T4.1 | sequence | 0.819 ± 0.001 | 0.697 ± 0.003 | 0.841 ± 0.004 | 0.503 ± 0.001 |
| DeepDom | sequence | 0.683 | 0.480 | 0.748 | 0.173 |
| one domain per chain | — | 0.608 | 0.439 | 0.730 | — |

Chainsaw is scored from its released per-chain predictions; Merizo and DeepDom
were run with their released code. Every row is scored by the same code, which
reproduces Chainsaw's published per-chain scores. Domaino and DeepDom are
scored on 1,355 chains; Chainsaw and Merizo on the 1,357 in Chainsaw's file.
Chainsaw and Merizo read the solved structure of each test chain, which does not
exist for a new sequence; Domaino reads the sequence and a predicted structure.

¹ Merizo's training set includes domains from many of these superfamilies. On
the 203 chains with no superfamily in it, the length-weighted IoU is 0.908 for
Chainsaw, 0.866 for T4.1, 0.857 for T4.6 and 0.829 for Merizo.

Report with the Chainsaw and Domaino rows:
[`reports/benchmarks/chainsaw_cath1363.md`](reports/benchmarks/chainsaw_cath1363.md).
The Merizo and DeepDom runs are not part of this repository.

### Checkpoints

The `v1.0` release on the repository's [Releases page](../../releases) holds:

| File | Contents |
|---|---|
| `domaino_t46.pt` | the final T4.6 model: seed 20260405, the best of the three seeds on the validation split, with its tuned decoder and retrained classifier |
| `domaino_pretrain_ted.pt` | the TED-pretrained network that both fine-tuning configs start from |
| `SHA256SUMS` | checksums of both files |

## Quick start

```bash
git clone https://github.com/COMP491-Domaino/Domaino.git
cd Domaino
conda env create -f environment.yml      # Python 3.11, PyTorch, fair-esm, MMseqs2
conda activate domaino
```

Download `domaino_t46.pt` and `SHA256SUMS` from the release into `checkpoints/`
(git-ignored) and check them:

```bash
cd checkpoints && sha256sum -c SHA256SUMS --ignore-missing && cd ..
```

**Predict from Python.** Run from the repository root. On first use, ESM-2's
weights (2.5 GB) are downloaded to `$TORCH_HOME`, which defaults to
`~/.cache/torch`.

```python
# PYTHONPATH=src python
from domaino.model.representation import EncoderConfig
from domaino.service.predict import ModelPredictor, ResolvedOptions

model = ModelPredictor("checkpoints/domaino_t46.pt", EncoderConfig())
result = model.predict(sequence, ResolvedOptions())   # sequence: a str of amino acids
for domain in result["domains"]:
    print(domain["segments"], domain["cath"]["path"])
```

For human c-Src (UniProt P12931, the *Src kinase* example in the web tool), this
prints the SH3, SH2 and two kinase-lobe domains. The SH2 domain's superfamily
is withheld:

```
[{'start': 82, 'end': 142}] 2.30.30.40
[{'start': 143, 'end': 257}] 3.30.505
[{'start': 258, 'end': 344}] 3.30.200.20
[{'start': 345, 'end': 527}] 1.10.510.10
```

That reads the sequence alone. To let the model read an AlphaFold structure as
well, pass the model file and its predicted aligned error as text; the model's
own sequence must be identical to the submission, and both documents are
needed, because T4.6 reads distance and aligned error together:

```python
from domaino.service.structure import AlphaFoldDB, Fingerprint

found = AlphaFoldDB().lookup(Fingerprint.of(sequence))      # or your own files
result = model.predict(sequence, ResolvedOptions(), structure=(found.model, found.pae))
print(result["model"]["inputs"])                            # sequence+structure
```

With its AlphaFold model, c-Src's four domains come out the same, the SH3
domain starting one residue later (83 instead of 82) and every domain's
segmentation confidence higher.

**Run the web tool with the model**, then open <http://127.0.0.1:8080/>:

```bash
PYTHONPATH=src python -m domaino.service --static web/app \
    --checkpoint checkpoints/domaino_t46.pt \
    --encoder-config configs/finetune_cath_alphafold.json
```

The service looks each submitted sequence up in AlphaFold DB and, when it finds
the model of that exact chain, reads it: the result says so
(`model.inputs == "sequence+structure"`) and the same file is shown in the 3-D
view. A sequence with no model -- a mutant, a design, anything not in UniProt --
falls back to the sequence-only mode T4.6 was trained to handle and says so in a
warning. End to end, 536-residue c-Src answers in about 10 seconds on 8 CPU
threads, including the lookup; one prediction runs at startup so the first
visitor does not wait for ESM-2's weights to load.

The same service runs in public as a Hugging Face Space at
<https://erkmenerken-domaino.hf.space>, assembled from this repository by
`deploy/huggingface/build_space.sh`. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
for how to deploy it, what the Space needs that is not obvious, and the network
caveat on campus.

To train your own variant from the released pretraining checkpoint, see
[Training other configurations](#training-other-configurations).

## Repository layout

```
configs/            dataset, embedding and training configurations
  pretrain_ted.json               stage 1: pretraining on TED
  finetune_cath.json              stage 2, sequence only (T4.1)
  finetune_cath_alphafold.json    stage 2 with AlphaFold inputs (T4.6, released)
data/
  raw/              downloaded source releases                (git-ignored)
  processed/        records, embedding caches, checkpoints    (git-ignored)
  manifests/        split lists, audit reports, data cards    (tracked)
deploy/huggingface/ builds the public Hugging Face Space from this repository
docs/               API contract, user flow (work package 4), deployment
references/         proposal and background papers
reports/            experiment records and benchmark results  (tracked)
scripts/            download, verification and Slurm job scripts
src/domaino/
  data/             dataset build, leakage cleaning, TED pretraining set, AlphaFold DB inputs
  model/            ESM-2 embeddings, segmentation network, structure features, decoder, classifier
  train/            training, decoder tuning, classifier retraining, evaluation, benchmarks
  service/          the backend inference service
  metrics.py        Domaino's segmentation and classification measures
  paper_metrics.py  the published methods' measures, reproduced
web/app/            the web tool with the 3-D structure view
web/mock/           the mocked interface (T4.1)
tests/              unit tests
environment.yml     the conda environment
```

Everything under `data/manifests/` is deliberately tracked in git: the split id
lists, audit report, data card, checksums and lock file are what make an
experiment reconstructable later.

## Reproducing the dataset from scratch

`data/raw/` and `data/processed/` are git-ignored, so a fresh clone has no data.
Run the four steps below to rebuild `dataset_v1` exactly. Budget **~67 GB of
disk** and **a few hours**, almost all of it download time.

### Step 0 -- prerequisites

The data pipeline is pure Python standard library, so any **Python 3.9+**
runs it. The cluster's default `python3` is 3.6 and too old. Make the project
environment once (it also has what the model needs) and keep its path handy:

```bash
module load anaconda3/2025.06
conda env create -f environment.yml
```

Everything below assumes `PYTHON=~/.conda/envs/domaino/bin/python`. On this
cluster `git` also needs `module load git/2.9.5`.

### Step 1 -- download the sources (~67 GB, several hours)

```bash
cd /path/to/Domaino
mkdir -p logs
setsid bash -c './scripts/download_raw_datasets.sh > logs/download.log 2>&1' &
```

Run it on the **login node**, not through Slurm -- compute nodes here may have
no outbound internet, and the job would sit in the queue anyway. `setsid`
detaches it so it survives your SSH session closing (`nohup` is disabled on
this cluster and `tmux` is not installed).

The script is **safe to re-run and resumes** where it left off, so if it dies
just start it again. It skips files already present, retries dropped
connections, verifies upstream MD5s, and writes
`data/manifests/source-versions.tsv` plus SHA-256 sums in
`data/manifests/raw-datasets.sha256`.

Watch progress — note that `squeue` will **not** show this, since it is not a
Slurm job:

```bash
tail -f logs/download.log
du -sh data/raw                    # should keep growing
```

The last file, CATHe2's `data.zip`, is 36.8 GB on its own and dominates the
wait. It is needed only for the classification benchmark hold-out, so you can
start Step 3 before it lands and rerun `splits,report` afterwards.

### Step 2 -- verify the downloads (optional, ~20 min)

Step 1 only checksums files it just fetched. To re-hash everything and catch
corruption or an upstream file changing underneath you:

```bash
sbatch --partition=kutem --account=kutem --mem=4G --time=02:00:00 \
       --wrap "scripts/verify_raw_datasets.sh"
```

### Step 3 -- build the dataset (~35 min)

```bash
PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/build_dataset.slurm
```

This runs all five stages and writes records to `data/processed/dataset_v1/`
and manifests to `data/manifests/dataset_v1/`. Stages can also run separately,
which is worth knowing because the Pfam and TED passes read tens of gigabytes:

| Stage | Reads | Time |
|---|---|---|
| `cath` | CATH + PDB SEQRES | ~2 min |
| `pfam` | 129M region rows | ~7 min |
| `ted` | 214M chain + 365M domain rows | ~23 min |
| `splits` | the CATH records | ~5 s |
| `report` | all records | ~2 min |

```bash
# just the fast path, or just the long scans
PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/build_dataset.slurm cath,splits,report
PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/build_dataset.slurm pfam,ted
```

Results are cached, so a rerun skips completed scans unless you pass
`--overwrite`. Check the job log in `logs/build_dataset-<jobid>.out`. Peak
memory is about 10 GB, well inside the 48 GB the Slurm script requests, so
nothing needs tuning.

### Step 4 -- confirm it worked

```bash
# 1. the leakage audit must say "clean", with no INACTIVE warnings
grep -E "verdict|INACTIVE" data/manifests/dataset_v1/audit_report.md

# 2. every split list must match the digests recorded in the lock file
PYTHONPATH=src ~/.conda/envs/domaino/bin/python - <<'PY'
import hashlib, json
d = json.load(open("data/manifests/dataset_v1/dataset.lock.json"))["split_digests"]
for part, expected in sorted(d.items()):
    ids = sorted(open(f"data/manifests/dataset_v1/splits/{part}.txt").read().split())
    got = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    print(("OK  " if got == expected else "FAIL"), part, len(ids))
PY

# 3. the unit tests
~/.conda/envs/domaino/bin/python -m unittest discover -s tests
```

A correct build reproduces these numbers exactly:

| | |
|---|---|
| records | 493,969 CATH · 165,231 TED · 9,063 Pfam |
| train / validation / test | 196,203 / 24,525 / 24,526 |
| benchmark_chainsaw / benchmark_cathe2 | 2,333 / 5,984 |
| excluded (homologous / no_cluster / unusable) | 117,877 / 85,697 / 36,824 |
| leakage audit | clean |
| tests | all passing |

If the CATHe2 archive was not downloaded, `benchmark_cathe2` is 0, the audit
report says the exclusion is INACTIVE, and the training set is larger
(262,991). That is a valid partial build, not a broken one.

### Sources

| Source | Role | Provides | Note |
|---|---|---|---|
| CATH 4.4.0 | primary ground truth | 740,292 domain choppings over 493,969 chains; C/A/T/H labels and S35–S100 clusters for 601,328 | domain sequences only, no chain sequences |
| PDB SEQRES | chain sequences | the whole-chain sequences CATH's choppings index into | rebuilt weekly upstream; pinned by retrieval date and our checksum |
| Pfam 38.2 | auxiliary region evidence | ~149M family regions on UniProt sequences | no CATH labels, no sequences |
| TED v5 | lower-weight pretraining | per-chain choppings and predicted CATH labels from AlphaFold models | no sequences |
| Chainsaw CATH1363 | segmentation benchmark hold-out | exact train/validation/test chain lists | pinned to an upstream commit |
| CATHe2 | classification benchmark hold-out | test-domain identifiers | only the 36.8 GB Zenodo archive carries the identifiers |


## Datasets

### dataset_v1 and dataset_v2

`dataset_v1` reserves both benchmarks. `dataset_v2` differs in exactly one
way: it does not reserve the CATHe2 classification benchmark or its S35
homologues.

| | dataset_v1 | dataset_v2 |
|---|---|---|
| train | 196,203 | **262,991** |
| validation / test | 24,525 / 24,526 | 32,874 / 32,874 |
| `benchmark_chainsaw` | 2,333 | 2,333 |
| `benchmark_cathe2` | 5,984 | — not reserved |
| excluded as benchmark homologues | 117,877 | 40,192 |
| CHAINSAW segmentation benchmark | valid | valid |
| CATHe2 classification benchmark | valid | **not usable** |

Reserving CATHe2 costs 78,545 training chains — a quarter of the training set
— because its test domains are spread across CATH's superfamilies. `dataset_v2`
declines to pay that, which is the right trade for a segmentation-first model
and the wrong one for a classification claim. Both exist, so neither claim has
to be given up: the `dataset_v1` models remain the ones any CATHe2 number
rests on.

The Chainsaw reservation is **not** configurable. It and its 1-hop homologues
are held out of both datasets, which is what keeps `reports/benchmarks/`
comparable across them, and the holdout is asserted rather than assumed — zero
of the 1,363 CATH1363 chains appear in either dataset's train, validation or
test lists.

Two things `dataset_v2` does **not** do:

* It does not recover the 85,697 chains that have boundaries but no classified
  domain. Those have no S35 cluster, so their homology to the Chainsaw
  benchmark cannot be established; training on them would put the
  *segmentation* benchmark at risk rather than just the classification one.
  Recovering them needs an MMseqs2 clustering pass first.
* It does not make `val_mean_iou` comparable to `dataset_v1`'s. The re-split
  moved 16,379 chains out of train and brought 83,167 in, so the two
  validation sets are different sets of chains. Compare the two datasets'
  models on the benchmark, never on their validation scores.

Building it re-runs only the split stage, over the same records:

```bash
CONFIG=configs/dataset_v2.json PYTHON=~/.conda/envs/domaino/bin/python \
  sbatch scripts/build_dataset.slurm splits,report
```

### dataset_v3: homology-clean splits (used by the final model)

Keeping CATH S35 clusters apart does not make the partitions free of
relatives: 46% of the scored Chainsaw chains had a `dataset_v2` training
sequence at 30% or more identity over 50 or more residues.
`domaino.data.clean_splits` rebuilds the split lists from MMseqs2 searches run
in both directions. Two sequences are *related* when they are identical or
align at that level.

| Split | dataset_v2 | dataset_v3 | Rule |
|---|---|---|---|
| train | 262,991 chains (57,773 sequences) | 216,564 chains (48,412 sequences) | no sequence related to a benchmark sequence |
| validation | 32,874 chains | 5,438 | one chain per sequence, related to no training or benchmark sequence |
| test | 32,874 chains | 4,650 | as validation, and related to no validation sequence |
| benchmark_chainsaw | 2,333 chains | 2,333 | unchanged |

`dataset_v3` reuses `dataset_v2`'s records and embedding cache; only the split
lists in `data/manifests/dataset_v3/` differ. Its `test_post_af2.txt` lists the
396 test chains deposited after AlphaFold2's training cutoff (30 April 2018;
`domaino.data.time_split`). For these chains, an AlphaFold model cannot be a
memorised copy of the solved structure.

### TED pretraining set

TED v5 splits every AlphaFold DB model into domains by the consensus of three
structure-based methods. `domaino.data.ted_pretrain` builds the selection:

1. take TED chains whose sequence is a UniRef50 representative (UniProt
   2026_04), with every domain high-consensus and pLDDT ≥ 80;
2. sample 1,000,000 of them: 30% holding a discontinuous domain, 25% other
   multidomain and 45% single-domain;
3. drop every chain related to a CATH evaluation sequence (`ted_pretrain_v2`).

`domaino.data.clean_ted` then repeats the leakage search against `dataset_v3`'s
evaluation splits, in both directions and with a larger candidate limit. That
leaves 988,145 training and 4,969 validation chains
(`data/manifests/ted_pretrain_v3/`).

### AlphaFold inputs

`domaino.data.afdb` maps every chain to its UniProt entry and residue range with
SIFTS. It downloads the AlphaFold DB v6 model and PAE of each entry once and
cuts them down to the chain. A residue gets structure only where SIFTS maps it
and the model's residue matches the chain's. Pairs spanning two UniProt entries
(chimeric constructs) are marked missing. 74.7% of training chains and about
88% of validation and test chains have a usable model.

## Training the final model

The steps below rebuild T4.6 from the raw data. They run as Slurm jobs on the
Koç University HPC cluster (CPU partition `kutem`, A100 partition
`kutem_gpu`); on another cluster, change the `#SBATCH` lines of the scripts in
`scripts/`. Set these once per shell:

```bash
export PYTHON=~/.conda/envs/domaino/bin/python   # the environment from environment.yml
export MMSEQS=~/.conda/envs/domaino/bin/mmseqs
export TORCH_HOME=/path/to/torch_cache            # holds, or will hold, the ESM-2 weights
CPU="sbatch -p kutem -A kutem -c 32 --mem=96G -t 12:00:00 -o logs/%x-%j.out"
mkdir -p logs
```

Compute nodes here have slow or no outbound internet, so download on the login
node. That includes ESM-2's weights, which one load fills into `TORCH_HOME`:

```bash
$PYTHON -c "import esm; esm.pretrained.esm2_t33_650M_UR50D()"
```

**1. Raw data.** Run Steps 0 to 3 of
[Reproducing the dataset from scratch](#reproducing-the-dataset-from-scratch),
then build `dataset_v2`'s splits as described under [Datasets](#datasets). Three
more sources are needed:

```bash
mkdir -p data/raw/uniprot/2026_04 data/raw/sifts data/raw/pdb_index
curl -L -o data/raw/uniprot/2026_04/uniref50.fasta.gz \
    https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz
curl -L -o data/raw/sifts/pdb_chain_uniprot.tsv.gz \
    https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz
curl -L -o data/raw/pdb_index/entries.idx \
    https://files.wwpdb.org/pub/pdb/derived_data/index/entries.idx
```

The UniRef50 link serves the current release. The released model used 2026_04,
so a later release selects a slightly different TED set.

**2. Clean splits and the TED pretraining set.** This step rewrites the split
lists tracked under `data/manifests/` (`dataset_v3`, `ted_pretrain_v3`).
`git diff --stat data/manifests` then shows whether they differ from the lists
the released model was trained on.

```bash
$CPU -J clean-splits --wrap "PYTHONPATH=src $PYTHON -m domaino.data.clean_splits --mmseqs $MMSEQS --threads 32"
PYTHONPATH=src $PYTHON -m domaino.data.time_split                  # test_post_af2.txt

$CPU -J ted-index --wrap "PYTHONPATH=src $PYTHON -m domaino.data.ted_pretrain uniref-index candidates"
sbatch scripts/ted_pretrain_select.slurm                           # writes ted_pretrain_v2
$CPU -J clean-ted --wrap "PYTHONPATH=src $PYTHON -m domaino.data.clean_ted --mmseqs $MMSEQS --threads 32 \
    --ted-records data/processed/ted_pretrain_v2/chains.ted.jsonl.gz \
    --ted-manifest data/manifests/ted_pretrain_v2 --out data/manifests/ted_pretrain_v3"
```

**3. ESM-2 embeddings** (GPU). Training uses one chain per distinct sequence,
so only those are embedded.

```bash
CONFIG=configs/finetune_cath.json EXTRA=--unique-sequences sbatch scripts/embed_split.slurm train
for split in validation test benchmark_chainsaw; do
    CONFIG=configs/finetune_cath.json sbatch scripts/embed_split.slurm "$split"
done
sbatch scripts/ted_pretrain_embed.slurm
```

**4. AlphaFold inputs.** The download fetches one model and one PAE file per
UniProt entry. It slows down whenever EBI's server answers "too many requests",
skips files it already has, and so resumes if restarted. Like Step 1 of the
dataset build, it runs on the login node, detached with `setsid`.

```bash
PYTHONPATH=src $PYTHON -m domaino.data.afdb map                    # seconds
setsid bash -c "PYTHONPATH=src $PYTHON -m domaino.data.afdb download > logs/afdb-download.log 2>&1" &
for split in train validation test benchmark_chainsaw; do
    sbatch scripts/afdb.slurm features --split "$split"
done
```

**5. Pretrain, fine-tune, finish.**

```bash
# Pretrain on TED (about 9 GPU hours)
CONFIG=configs/pretrain_ted.json sbatch scripts/train.slurm

# Fine-tune on CATH with AlphaFold inputs, one job per seed (about 12 GPU hours each)
for seed in 20260404 20260405 20260406; do
    CONFIG=configs/finetune_cath_alphafold.json SEED=$seed \
    INIT=data/processed/ted_pretrain_v3/checkpoints_t41/<pretraining-run-id>-best.pt \
    sbatch scripts/train.slurm
done

# Tune the decoder and retrain the classifier (about 35 minutes per run)
CONFIG=configs/finetune_cath_alphafold.json \
CHECKPOINT=data/processed/dataset_v3/checkpoints_t46/<run-id>-best.pt \
sbatch scripts/finish_checkpoint.slurm
```

Each run writes its checkpoints to the config's `checkpoint_dir`. It also
writes a record to the config's `registry_dir` (`reports/experiments_t46/` for
T4.6), holding the run id, config, seed, git revision, per-epoch history and
final metrics. To skip pretraining, pass the released checkpoint instead:
`INIT=checkpoints/domaino_pretrain_ted.pt`.

**6. Evaluate.** Run [both benchmarks](#evaluation) on the finished
`-best-clf-tuned.pt` checkpoints:

```bash
GPU="sbatch -p kutem_gpu -A kutem --gres=gpu:1 -c 4 --mem=64G -t 02:00:00 -o logs/%x-%j.out"
$GPU -J own-test --wrap "PYTHONPATH=src $PYTHON -m domaino.train.evaluate_split \
    --config configs/finetune_cath_alphafold.json --split test --subset test_post_af2 \
    --checkpoint data/processed/dataset_v3/checkpoints_t46/<run-id>-best-clf-tuned.pt \
    --out reports/benchmarks/own_test"

CONFIG=configs/finetune_cath_alphafold.json \
CHECKPOINTS="data/processed/dataset_v3/checkpoints_t46/<run-id>-best-clf-tuned.pt" \
sbatch scripts/run_benchmark.slurm
```

Repeat `--checkpoint` to score several seeds at once; the report then gives the
mean ± standard deviation over them.

## Training other configurations

Every field of `TrainConfig` (`src/domaino/train/trainer.py`) can be set in a
config's `training` block, or for one run with `--set FIELD=VALUE`. The flag can
be repeated, and the value is read as JSON. The run record stores the resulting
config. The run id is a hash of that config, so two settings never overwrite
each other. Through `scripts/train.slurm`:

```bash
CONFIG=configs/finetune_cath_alphafold.json INIT=checkpoints/domaino_pretrain_ted.pt \
NAME=dropout30-lr1e-4 WANDB_PROJECT=domaino \
EXTRA="--set structure_dropout=0.3 --set learning_rate=0.0001" \
sbatch scripts/train.slurm
```

| Field | Released value | What it controls |
|---|---|---|
| `learning_rate`, `lr_schedule`, `epochs` | 3e-4, `cosine`, 15 | optimiser schedule; `plateau` halves the rate when validation stalls |
| `early_stopping_patience` | 8 | epochs without a validation gain before the run stops |
| `max_tokens` | 24,000 | residues per batch |
| `hidden_dim`, `attention_layers`, `attention_heads` | 256, 8, 8 | network size; must match the checkpoint given as `INIT` |
| `multidomain_weight`, `discontinuous_weight` | 2.0, 3.0 | how often multidomain and discontinuous chains are drawn |
| `pair_sampling`, `pairs_per_residue`, `hard_pair_fraction` | `structured`, 16, 0.25 | which residue pairs supervise the pair head |
| `boundary_weight`, `pairwise_weight`, `classifier_weight` | 0.5, 1.0, 1.0 | loss weights |
| `residue_class_weighting` | `sqrt_inverse` | class weights of linker, domain and boundary |
| `structure_inputs` | true | read the AlphaFold inputs; false gives the sequence-only T4.1 |
| `structure_channels`, `structure_attention_bias` | 32, true | width of the 2D pair branch (0 removes it) and the per-head attention bias |
| `structure_dropout` | 0.15 | share of training chains whose structure is hidden |
| `max_pair_pixels` | 8,000,000 | residue pairs per batch for the 2D branch; lower it if memory runs out |
| `unique_sequences` | true | train on one chain per distinct sequence |

A different network size means pretraining again, because the pretrained
weights must fit the network exactly. To train on other data, point `records`,
`manifest_dir` and `embeddings_root` at another build. `registry_dir`,
`checkpoint_dir` and `run_prefix` decide where results go. Give each new
configuration its own registry so that its records stay apart from the released
runs. `--wandb` (or `WANDB_PROJECT`) logs losses and per-group validation
metrics to Weights & Biases; only metrics and settings are sent, never
sequences.

## Evaluation

Both benchmarks are run once, on models chosen on the validation split.
Decoder thresholds, the classifier's stopping epoch and the released seed were
all chosen on validation data.

**Our benchmark** (`domaino.train.evaluate_split`) scores the `dataset_v3` test
split described above, using the same boundary metrics as the Chainsaw
benchmark. It also scores the CATH code of every labelled true domain, and
reports subsets: the chains deposited after AlphaFold2's training cutoff, and,
for a model that reads structure, the chains with and without a usable
AlphaFold model.

**Chainsaw CATH1363** (`domaino.train.run_benchmark`,
`scripts/run_benchmark.slurm`) scores Chainsaw's 1,363-chain test set: 1,355
chains are in CATH 4.4, and the other 8 PDB entries are obsolete. Chainsaw
publishes per-chain predictions and per-chain scores. `domaino.paper_metrics`
reproduces those scores, so every method is measured with the published
definitions. The report states two further points:

* Chainsaw's `true_chopping` column is wrong for 257 chains, so the truth is
  read from the file's named columns.
* The two ground truths index different coordinates: observed structure
  residues for Chainsaw, SEQRES for Domaino. Each method is therefore scored
  against its own. They agree on the domain count for 86.5% of chains.

## Sequence representation and baselines (work package 2)

### ESM-2 residue embeddings (T2.2)

A frozen ESM-2 encoder turns a sequence into one contextual vector per
residue, the model's only input until T4.6 added AlphaFold structure. Weights are read from
the `torch_home` cache named in `configs/representation_v1.json`, so compute
nodes need no internet.

```bash
PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/embed_split.slurm train
PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/embed_split.slurm validation 4000
```

Caching is optional -- a run can embed on the fly -- but the encoder is frozen,
so a chain's vectors never change and are worth storing once. Use
`--dry-run` to size a cache first; the training split at 650M is about 140 GB
in fp16. The cache is a few large memory-mapped fp16 shards plus an index,
because one file per chain would mean hundreds of thousands of tiny files,
which this filesystem handles badly.

Three details the pipeline handles, each easy to get wrong:

- fair-esm returns `(batch, 2 + max_len, dim)`; residue `i` sits at index `i`
  and the padding tail belongs to no residue. Embeddings are sliced back to
  each sequence's own length.
- ESM-2 was trained on 1022-residue crops but chains here reach 4,128, so
  longer ones are embedded in **overlapping windows** whose shared positions
  are averaged.
- Sequences are batched by a **token budget**, not a fixed count, so a batch of
  long chains cannot blow up memory and short chains are not padded out to the
  longest member.

A cache records which model and layer wrote it, and `EmbeddingStore.verify`
refuses a mismatch: silently mixing 650M and 150M vectors would train a model
on incoherent inputs.

### Minimum reference baselines (T2.1)

```bash
PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/run_baselines.slurm
```

Writes `reports/baselines_v1/baseline_results.{md,json}` (deliverable D2.1).
Three baselines, each answering a different question:

| Baseline | What it establishes |
|---|---|
| whole chain as one domain | the floor that is genuinely hard to beat, since most CATH chains are single-domain |
| residue-level boundary predictor | whether sequence context alone can locate a domain edge |
| pooled-embedding CATH classifier on **ground-truth** segments | classification performance isolated from segmentation error |

The third deliberately takes true segments: without that separation there is
no way to tell later whether an end-to-end mistake came from the parse or the
label. All three are linear models trained by plain minibatch descent, kept
simple so they stay a floor rather than a competitor.

Scores use the proposal's measures -- mean IoU, percentage correctly parsed at
IoU ≥ 0.8, boundary-position error and domain-count error for segmentation;
accuracy and macro F1 per CATH level for classification -- and are reported per
chain category (single-domain, multidomain, discontinuous, long), because a
good average hides failure on exactly the cases domain parsing is for.

### Domain-segmentation network (T2.3)

The proposal's first, lower-risk design. It reads frozen ESM-2 vectors and
emits two things:

- **residue logits** `(batch, length, 3)` — linker, inside a domain, or at a
  boundary
- **pair logits** `(batch, length, length)` — whether two residues are in the
  same domain

Both exist because boundary prediction alone cannot express a **discontinuous**
domain, and the T2.1 baseline showed the concrete failure: a residue-level
predictor over-segments (domain-count error 2.05 vs 0.30 for assuming one
domain) because nothing tells it which side of a cut belongs with which. A
same-domain relation fixes that and is invariant to how domains are numbered,
so the network never learns CATH's arbitrary ordering.

The trunk is a dilated convolutional stack: linear in length, with a receptive
field wider than a typical domain. The pair head is **low-rank** — two
`(length, rank)` projections whose product gives the matrix — because a
`(length, length, channels)` tensor at 4,128 residues is not affordable; the
proposal names a low-rank pair representation as the fallback for exactly this
risk. Training scores a bounded **sample** of pairs rather than all of them,
and `score_pairs` is tested to agree with the full matrix, since training on a
different function than inference uses would be a silent mismatch.

Pair targets are masked where either residue is linker: whether a linker
residue is "in the same domain" as anything has no answer, and supervising it
as negative would teach the model that linkers repel everything.

### Query-based segmentation, the second candidate (T2.3)

The proposal names two segmentation designs and picks between them on measured
performance in WP3. `src/domaino/model/query_segmentation.py` is the second:
a fixed set of learned **domain queries** attends to the ESM-2 residue vectors
through a small transformer decoder, and each query predicts a **residue
membership mask** plus a **domain / no-domain** score. **Bipartite (Hungarian)
matching** pairs the unordered predicted masks with the true domains during
training, so the model is never asked to reproduce CATH's arbitrary domain
numbering.

What it buys: a mask can select separated positions, so a discontinuous domain
is expressed directly — no pair matrix, and **no clustering step**; decoding is
thresholding plus the same length and gap tidying the other decoder applies.
Its output grows with queries × length rather than length².

What it costs, exactly as the proposal warns: a **fixed maximum number of
domains**. `num_queries` defaults to **20** because the most domains any chain
in dataset_v1 carries is 20 (`3vkgA`), so the limit does not bind on this data;
a chain with more domains than queries would lose some.

Both candidates read the same `trunk.ResidueTrunk`, so comparing them compares
the heads and nothing else. Run either:

```bash
ARCH=pairwise PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/smoke_segmentation.slurm 24 300
ARCH=query    PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/smoke_segmentation.slurm 24 300
```

### Domain assignment from network outputs (T2.4)

`DomainDecoder` turns those two outputs into domain intervals:

1. residues called linker are unassigned;
2. assigned stretches are cut at **boundary peaks** — essential, because
   adjacent CATH domains often touch with no linker (`1chmA01` is 2–156 and
   `1chmA02` is 157–402), so splitting only on linkers could never separate
   them;
3. the resulting blocks are grouped by average-linkage agglomerative clustering
   on the pairwise probabilities. Grouping *blocks* rather than cutting a
   sequence is what lets a domain be discontinuous — a cluster may hold blocks
   far apart. Average linkage with a similarity cut is used rather than a
   method needing the domain count up front, since the domain count is one of
   the things being predicted;
4. the proposal's four constraints are applied: **minimum domain length**
   (a fragment is absorbed into whichever domain it most resembles, not
   deleted), **acceptable linker gaps**, **residue coverage** (if too little of
   the chain is assigned, leftovers go to the nearest domain), and
   **consistency** (in range, sorted, no residue in two domains — an overlap is
   not expressible as a CATH chopping).

Every threshold is a post-processing knob the proposal tunes on validation data
in T3.5; the defaults are plain starting points, not tuned values. The decoder
always returns at least one domain, because every CATH chain has one.

Run the whole path on real chains:

```bash
PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/smoke_segmentation.slurm 24 300
```

### Hierarchical CATH classifier (T2.5)

`model/classifier.py` classifies a pooled domain embedding at all four CATH
levels at once. Two decisions matter:

* **Paths are decoded together, not per level.** The chosen Architecture must
  be a child of the chosen Class, and so on, so the answer is always a node
  CATH actually contains. Deciding each level independently produces
  combinations that do not exist.
* **H abstains.** A superfamily label is withheld unless that superfamily had
  at least `min_h_support` training domains *and* clears a confidence
  threshold. `h_coverage` is reported next to accuracy, because a model that
  answers only when sure otherwise looks better than one that always answers.

The label space is built from the **training split alone**. A classifier able
to emit a superfamily it never trained on would be scored on a label space the
validation split defined, which is a quiet form of leakage.

### Source-aware targets and losses (T2.6)

`model/losses.py` splits the training objective into the four separate losses
the proposal asks for, each masked by what the record's source is entitled to
supervise:

| Term | What it asks | CATH | Pfam | TED |
|---|---|---|---|---|
| residue assignment | is this residue inside a domain? | every residue | **annotated regions only** | every residue (high/medium consensus) |
| boundary | is this residue at a domain edge? | every residue | within annotated regions | every residue |
| pairwise grouping | do these two residues share a domain? | yes | **never** | high/medium consensus only |
| CATH classification | which superfamily? | yes | **never** | weakly, where TED resolved one |

Two consequences are worth knowing before reading a result:

* Pfam contributes **positives and no negatives** to the assignment term,
  because an unannotated residue is unknown rather than linker. That is a real
  bias, and it is why its record weight is 0.3 rather than 1.0.
* The **query architecture cannot use an incomplete source at all.** Set
  prediction supervises every unmatched query to answer "no domain", which is
  only true if the targets are every domain in the chain. So Pfam is a
  per-chain gate there, not a per-residue mask, while the pairwise design can
  still learn from it.

The assignment and boundary terms are binary cross-entropies on **marginals**
of the one 3-way residue distribution — P(in domain) = p(domain) + p(boundary),
P(boundary) = p(boundary) — so they need no extra parameters and do not change
the checkpoint format.

The switch is off by default (`"source_aware": false` in
`configs/train_v1.json`), because T3.2 trains on CATH alone, where every mask
is open, and turning it on would make the runs already in
`reports/experiments/` irreproducible from that file. T3.3's Pfam and TED arms
require it:

```bash
ARCH=pairwise EXTRA=--source-aware \
  PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/train_t32.slurm
```

## Training the complete models (work package 3)

### Experiment protocol and registry (T3.1)

`train/protocol.py` holds everything a run may not change: the seeds, the
dataset version (`dataset_v1`), the checkpoint-selection metric
(`val_mean_iou`), early-stopping patience, the per-run and total GPU-hour
budgets, and the reporting groups every result is broken down by
(`single_domain`, `multidomain`, `continuous`, `discontinuous`, `long`). It is
Python rather than a config file precisely so that a run cannot quietly
override it.

Every run writes a record to `reports/experiments/` carrying its id, config
hash, seed, git revision and dirtiness, environment, per-epoch history, the
selected checkpoint and the final metrics. The registry also tracks the
budget, and a run refuses to start once it is exhausted.

### Training a model (T3.2)

```bash
# both candidate architectures on dataset_v1, under identical conditions
ARCH=pairwise PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/train_t32.slurm
ARCH=query    PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/train_t32.slurm

# a few minutes on a small subset, to check the whole path runs
ARCH=pairwise SMOKE=1 PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/train_t32.slurm

# the winning architecture on all the data dataset_v2 makes available
ARCH=pairwise PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/train_t32_v2.slurm
```

A run records its own `dataset_version` from its config, so the registry
cannot attribute a `dataset_v2` result to `dataset_v1`, and the benchmark
runner picks its checkpoints per (architecture, dataset) for the same reason.

Both architectures train through one file (`train/trainer.py`) on purpose:
T3.2 requires them trained under the same conditions, and the surest way to
mean that is for the optimiser, batching, precision, early stopping and
selection rule to be literally the same code. They also share
`model/trunk.py`, so the comparison isolates the heads.

The classifier is trained on **ground-truth** segments: early in training the
predicted domains are noise, and classifying noise teaches nothing about CATH.
Evaluation then reports both modes, which is how a segmentation error is kept
distinguishable from a classification error.

Requires the embedding caches from T2.2 — a run refuses to start without them
rather than embedding on the fly at unpredictable speed.

### From the first model to T4.6 (T3.3 to T4.6)

Each change was compared with the model before it on the validation split, and
kept only if it helped.

| Step | Change | Why |
|---|---|---|
| T3.3 | pretraining on TED, then fine-tuning on CATH | far more labelled proteins than CATH alone |
| T3.4, T3.5 | likelihood decoder; pair sampling that seeks different-domain pairs; weighted boundary class; one chain per distinct sequence; multidomain chains drawn twice as often; decoder thresholds tuned on validation | the T3.2 model under-split multidomain chains: 1,841 predicted domains against 2,387 true ones on Chainsaw's set |
| T3.8 | four self-attention layers; pair sampling across the segments of a discontinuous domain; decoding that can join distant blocks | domains interrupted by an inserted domain |
| T4.0 | eight attention layers; TED set v2 (1,000,000 chains, 30% discontinuous) | more capacity and more discontinuous examples |
| T4.1 | `dataset_v3` and `ted_pretrain_v3`: no training or pretraining sequence related to an evaluation sequence | 46% of the Chainsaw chains had a training relative before |
| T4.6 | AlphaFold DB inputs | structure separates domains that sequence leaves ambiguous |

These were tried and dropped because they did not improve validation scores.
Their code is no longer in the repository.

* ESM-2's own contact predictions as input (T3.6);
* attention biased by the model's own same-domain guesses (T3.9);
* a domain-count head (T4.3);
* ESM-2 middle layers (T4.4);
* fine-tuning ESM-2's top layers (T4.5).

T4.2 evaluated a stricter protocol: Chainsaw's superfamily-level split rule on
top of the identity rule. The released model uses the 30% identity rule alone.

The run records of T4.1 and T4.6 are in `reports/experiments_t41/` and
`reports/experiments_t46/`. Each record holds the full config, so every run can
be repeated.

## Web platform (work package 4)

### User flow, wireframes and API contract (T4.1)

* [`docs/wp4/user_flow.md`](docs/wp4/user_flow.md) — the workflow from
  submission to interpretation, the wireframes, and the conventions
* [`docs/api/domaino-api-v1.json`](docs/api/domaino-api-v1.json) — the
  versioned API contract, also served live at `GET /api/v1/schema`
* `web/mock/index.html` — the interactive interface

The contract is not a document that describes the code; the backend **loads it
at runtime** and validates every request and every response against it, so a
drift between the two fails a test instead of reaching a browser.

### Backend inference service (T4.2)

```bash
# mocked predictions, with the interface, at http://127.0.0.1:8080/
PYTHONPATH=src ~/.conda/envs/domaino/bin/python -m domaino.service --static web/mock

# the released model (see Quick start)
PYTHONPATH=src ~/.conda/envs/domaino/bin/python -m domaino.service \
    --checkpoint checkpoints/domaino_t46.pt \
    --encoder-config configs/finetune_cath_alphafold.json \
    --static web/mock
```

`--checkpoint` is the only difference between the mocked system and the real
one. Without it the service serves clearly labelled simulated results
(`model.mode == "mock"`), which is what makes the interface demonstrable
before training finishes; if a checkpoint fails to load, the service says so
and falls back rather than refusing to start.

The service runs on the standard library plus `jsonschema`, which validates
every request and response against the contract
(`python -m pip install jsonschema` once in the environment). No web framework
is installed in this cluster's environment and the compute nodes that hold the
model and the ESM-2 weights have no outbound internet, so a framework
dependency would make the service unrunnable exactly where it has to run.

A submitted sequence lives in its job and nowhere else, is dropped the moment
the prediction finishes, and cannot be serialised by `Job.as_json` — asserted
in `tests/test_service.py`. Results expire after an hour by default, the store
is bounded, and `DELETE` forgets a job immediately.

### Web tool: demo version (T4.3, T4.5)

> **This is a demo, not the final web tool.** Without a trained checkpoint
> the domains and CATH labels are **simulated** to exercise the interface
> (the page says so in a banner), and the AlphaFold model -- which the released
> checkpoint reads as well as shows -- is only available for sequences that are
> in AlphaFold DB. Similar known domains and functional
> evidence (task T4.4), local structure prediction, exports beyond JSON/PDB and
> deployment (task T4.6) are not built yet.

**Run it.** Use the environment from Step 0, plus `jsonschema` once:

```bash
~/.conda/envs/domaino/bin/python -m pip install jsonschema    # one-time

cd /path/to/Domaino
PYTHONPATH=src ~/.conda/envs/domaino/bin/python -m domaino.service --static web/app
```

Then open <http://127.0.0.1:8080/>. On the cluster, forward the port first:
VS Code offers it automatically, or from your own machine run
`ssh -L 8080:127.0.0.1:8080 <user>@<login-node>`. Stop the service with
Ctrl+C. Useful options:

| Option | Effect |
|---|---|
| `--port 8081` | another port, if 8080 is taken |
| `--checkpoint checkpoints/domaino_t46.pt --encoder-config configs/finetune_cath_alphafold.json` | real predictions from the released model instead of simulated ones |
| `--no-structure-lookup` | never contact UniProt or AlphaFold DB, e.g. on a node without internet; predictions then read the sequence alone |
| `--no-warm-up` | skip the startup prediction; the first request then waits for ESM-2's weights to load |

**Use it.**

1. Paste one amino-acid sequence (plain or FASTA), drop a FASTA file on the
   box, or pick an example. The examples are real multidomain proteins from
   UniProt; T4 lysozyme shows what happens when no structure exists.
2. Keep *Show the 3-D structure* on and press **Predict domains**.
3. Read the result:
   * **3-D structure**: every predicted domain has its own colour, the same as
     on the domain map. Drag to rotate, scroll to zoom, right-drag to move.
     *Model confidence* recolours it by the structure model's own pLDDT, and
     *Boundaries* marks where each domain starts and ends.
   * **Click a domain**, on the structure, the map, the legend or a card: it
     lights up on the structure and the side panel shows its predicted CATH
     classification, from class down to homologous superfamily, with the
     confidence of each level and why a level was left unassigned.
   * **Domain map**: the chain from residue 1 to the end; an arc joins the
     pieces of a discontinuous domain, and grey residues belong to no domain.
     The sequence itself, coloured by domain, is underneath.
   * **Export JSON** saves the prediction; **Download structure** saves the
     PDB file that was shown.

**Where the structure comes from.** With the released checkpoint it is both
shown and **read by the model**: T4.6 takes AlphaFold input, so the service
looks the sequence up before predicting and feeds the model's C-alpha
distances, predicted aligned error and pLDDT into the network, then hands the
same file to the 3-D view -- one lookup, not two. The result says which inputs
it read (`model.inputs`), and a sequence with no model, or one whose aligned
error cannot be fetched, falls back to the sequence-only mode the network was
trained for rather than failing. A sequence-only checkpoint, or the mocked
backend, runs the lookup beside the prediction instead, so the result never
waits for it.
The sequence's CRC64 checksum is matched to UniProt entries (reviewed ones
first), and the AlphaFold DB model of a matching entry is used only if the
model's own sequence is identical to the submission, so its residue numbers
are the submission's and the domain colours line up exactly. Only the
checksum and a public accession leave the server, never the sequence, and the
job still drops its sequence when the prediction finishes. Mutants,
fragments, designed proteins and anything else not in UniProt get no
structure from this source; local structure prediction for those is the next
step of T4.5.

`web/app/` is plain HTML, CSS and JavaScript with no build step, served by the
service; the 3-D viewer is 3Dmol.js from cdnjs, so the browser needs internet
access. `web/mock/` is the earlier T4.1 interface, kept as that deliverable.


## How the data is represented

One record is **one protein chain as a single source annotates it**. Every
domain segment is a **1-based inclusive interval into that record's own
`sequence`**. All three sources already number residues this way, so the
pipeline validates coordinates rather than shifting them.

Each record carries a `supervision` block saying which training targets it may
contribute to. The decisive field is `complete_partition`: CATH chops an entire
chain, so a residue outside every domain is genuine linker, whereas Pfam
annotates only the regions it recognises, so an unannotated residue there is
*unknown* and must never be used as a negative example. This is what keeps the
three sources from contradicting each other.

| Source | residue labels | pairwise | CATH labels | complete partition |
|---|---|---|---|---|
| CATH | yes | yes | yes, where classified | yes |
| Pfam | positive regions only | no | no | no |
| TED | yes | high/medium consensus only | predicted, weak | yes |
