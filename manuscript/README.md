# Manuscript

Draft of the Domaino paper, written against the structure that *Bioinformatics*
(OUP) Original Papers follow — the venue of Chainsaw, UniDoc and FUpred — so the
sectioning matches what reviewers in this area expect: a labelled abstract
(Motivation / Results / Availability), then Introduction, Materials and methods,
Results, Discussion, Conclusion.

```
main.tex          the manuscript
placeholders.tex  every number that is not final yet, as a macro
references.bib    bibliography
```

## Building it

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Overleaf

There is no API access from this machine, so the project cannot be pushed to
Overleaf directly. Two routes work:

1. **Upload a zip.** `zip -r domaino-manuscript.zip manuscript` and use
   *New Project → Upload Project* in Overleaf.
2. **Import from GitHub.** Once `manuscript/` is pushed, use *New Project →
   Import from GitHub*. This keeps Overleaf and the repository in step, which is
   the better option if several people will edit.

To switch to the publisher's template, replace the preamble of `main.tex` down
to `\begin{document}` with their class file and author block. The body needs no
other change.

## Unfinished numbers

`placeholders.tex` defines one macro per pending measurement; each renders in
red in the draft, so nothing can be mistaken for a result. Replace the macro's
value, not the text that uses it.

| macro | waiting on |
|---|---|
| `\vsixEcod`, `\vsixEcodMulti`, `\vsixEcodDisc`, `\vsixEcodLow` | the dataset_v6 model scored on the ECOD benchmark (`v6-finish`) |
| `\vsixOwnTest`, `\vsixChainsawSet` | the same model on the CATH 4.3 test split and on CATH1363 |
| `\ensembleEcod`, `\ensembleGain` | the two-seed probability-averaged ensemble, not yet run |
| `\unidocCathThirteen`, `\chainsawCathThirteenOurs` | scoring of the CATH1363 competitor runs, which have finished |
| `\retrievalH`, `\retrievalHybrid`, `\retrievalLowIdentity` | the retrieval-versus-classifier comparison |

## Before submission

- **Every reference needs checking.** `references.bib` marks entries `[VERIFIED]`
  or `[CHECK]`; only Chainsaw, UniDoc and the CATH 4.4 DOI were confirmed
  against a publisher page while drafting. Volume, page and article numbers on
  the rest were written from memory and must be confirmed.
- Figures are not yet drawn. The architecture figure exists as a design canvas
  and should be exported as vector art; the comparison figures should be
  generated from `reports/benchmarks/ecod_v296/comparison.json` so that they
  cannot drift from the tables.
- The funding statement is a placeholder.
- Author order and the corresponding author are a guess from the project
  roster and need confirming.
