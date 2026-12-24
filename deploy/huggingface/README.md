---
title: Domaino
emoji: 🧬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Protein domain boundaries and CATH codes from sequence
---

# Domaino

Predicts protein **domain boundaries** and **CATH classification** from amino-acid
sequence alone. Paste a sequence or upload a FASTA file; the result is a sequence
map, the CATH code of each domain, and — when a model is available — a 3-D view.

Built on a frozen ESM-2 650M encoder with a dilated-convolution and
self-attention trunk, a low-rank pair head, a likelihood decoder, and a
hierarchical C→A→T→H classifier that abstains rather than guess a superfamily it
is not confident in.

## How a prediction is made

1. **Validate** the submitted sequence.
2. **Look up** AlphaFold DB for a model of this *exact* sequence, matched by
   CRC64 checksum and verified by MD5. Nothing is folded here: a sequence with no
   model simply runs in the sequence-only mode the network was trained to handle,
   and the result says so.
3. **Embed** with ESM-2, then **segment**, then **classify**.

Only a checksum and a public UniProt accession ever leave this server — never the
submitted sequence.

## Speed

This Space runs on free CPU hardware (2 vCPU). Measured at that thread count:
76 residues in 1.4 s, 150 in 2.1 s, 300 in 4.3 s, 500 in 8.7 s — roughly linear,
plus about a second for the AlphaFold DB lookup. The first request after a period
of inactivity also pays a cold start of about a minute while the container wakes
and ESM-2's weights load.

## Benchmark

On 14,549 ECOD-labelled chains deposited after every compared method's training
data, Domaino reaches **0.818 mean IoU**, ahead of Chainsaw (0.801), UniDoc
(0.780), DeepDom (0.754), AFragmenter (0.722), DCTdomain (0.719) and Merizo
(0.715) — and it is the only one of those reading sequence alone that leads
overall.

Source: <https://github.com/COMP491-Domaino/Domaino>
