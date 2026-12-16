# CHAINSAW CATH1363 benchmark (task T3.7)

Generated 2026-12-06T11:17:23Z

Chains: 1355 of Chainsaw's 1363 test chains scored. 8 are absent from `dataset_v1` (their PDB entries were obsoleted after CATH 4.4.0 was built) and 0 had no cached embedding.

## Headline, all scored chains

| Method | Input | mean IoU | correct@0.8 (per chain) | count MAE |
|---|---|---|---|---|
| Chainsaw v3, re-scored | structure | 0.8705 | 0.7881 | 0.2528 |
| Domaino pairwise / t46ft-pairwise-5ba5bcf9f235 | sequence + AlphaFold | 0.8161 | 0.7296 | 0.2812 |
| Domaino pairwise / t46ft-pairwise-9c8d508754b2 | sequence + AlphaFold | 0.8074 | 0.7064 | 0.3063 |
| Domaino pairwise / t46ft-pairwise-df5fb149c80f | sequence + AlphaFold | 0.8097 | 0.7177 | 0.2797 |
| Domaino pairwise / t41ft-pairwise-7e16709cc039 | sequence | 0.8032 | 0.7001 | 0.3137 |
| Domaino pairwise / t41ft-pairwise-c9c59fb8e291 | sequence | 0.8041 | 0.6934 | 0.3033 |
| Domaino pairwise / t41ft-pairwise-fe3ed9d50304 | sequence | 0.8025 | 0.6965 | 0.2937 |
| Chainsaw v3, as published | structure | 0.8812 | 0.7877 | — |

The last row is Chainsaw's own published column. The first row is Chainsaw's **same predictions** re-scored with our metric code, against the truth in the named columns of their file. Compare Domaino with that row; the published column weights domains by length.

## With the published methods' metrics

Definitions reproduced from CHAINSAW's released per-chain scores (see `domaino.paper_metrics`). Boundary precision, recall and MCC follow DeepDom, pooled over residues within +-20 of an inter-domain boundary.

| Method | IoU (length-weighted) | correct domains | NDO | boundary distance | precision +-20 | recall +-20 | MCC +-20 | count MAE |
|---|---|---|---|---|---|---|---|---|
| Chainsaw v3, re-scored (all, n=1349) | 0.8812 | 0.7881 | 0.897 | 0.7736 | 0.7298 | 0.6695 | 0.6415 | 0.2528 |
| Domaino pairwise / t46ft-pairwise-5ba5bcf9f235 (all, n=1355) | 0.8315 | 0.7296 | 0.8579 | 0.7104 | 0.6914 | 0.5532 | 0.5576 | 0.2812 |
| Domaino pairwise / t46ft-pairwise-9c8d508754b2 (all, n=1355) | 0.8233 | 0.7064 | 0.8433 | 0.6608 | 0.6706 | 0.5447 | 0.5407 | 0.3063 |
| Domaino pairwise / t46ft-pairwise-df5fb149c80f (all, n=1355) | 0.8272 | 0.7177 | 0.8528 | 0.6821 | 0.6752 | 0.5367 | 0.5388 | 0.2797 |
| Domaino pairwise / t41ft-pairwise-7e16709cc039 (all, n=1355) | 0.8197 | 0.7001 | 0.8455 | 0.6821 | 0.679 | 0.4699 | 0.5018 | 0.3137 |
| Domaino pairwise / t41ft-pairwise-c9c59fb8e291 (all, n=1355) | 0.8187 | 0.6934 | 0.8394 | 0.6478 | 0.6568 | 0.4954 | 0.5045 | 0.3033 |
| Domaino pairwise / t41ft-pairwise-fe3ed9d50304 (all, n=1355) | 0.8183 | 0.6965 | 0.8394 | 0.6506 | 0.6605 | 0.4899 | 0.5033 | 0.2937 |
| Chainsaw v3, re-scored (single domain, n=651) | 0.9333 | 0.8479 | 0.936 | 0.8893 | 0.0 | None | None | 0.1536 |
| Domaino pairwise / t46ft-pairwise-5ba5bcf9f235 (single domain, n=653) | 0.9269 | 0.8974 | 0.9336 | 0.8552 | 0.0 | None | None | 0.0735 |
| Domaino pairwise / t46ft-pairwise-9c8d508754b2 (single domain, n=653) | 0.917 | 0.879 | 0.9215 | 0.7933 | 0.0 | None | None | 0.1011 |
| Domaino pairwise / t46ft-pairwise-df5fb149c80f (single domain, n=653) | 0.9221 | 0.8882 | 0.9286 | 0.8274 | 0.0 | None | None | 0.0904 |
| Domaino pairwise / t41ft-pairwise-7e16709cc039 (single domain, n=653) | 0.925 | 0.8928 | 0.9328 | 0.8378 | 0.0 | None | None | 0.0766 |
| Domaino pairwise / t41ft-pairwise-c9c59fb8e291 (single domain, n=653) | 0.9197 | 0.879 | 0.9249 | 0.7915 | 0.0 | None | None | 0.0919 |
| Domaino pairwise / t41ft-pairwise-fe3ed9d50304 (single domain, n=653) | 0.9241 | 0.8959 | 0.9307 | 0.8102 | 0.0 | None | None | 0.075 |
| Chainsaw v3, re-scored (multidomain, n=698) | 0.8327 | 0.7324 | 0.8606 | 0.6657 | 0.8178 | 0.6695 | 0.6709 | 0.3453 |
| Domaino pairwise / t46ft-pairwise-5ba5bcf9f235 (multidomain, n=702) | 0.7428 | 0.5736 | 0.7875 | 0.5758 | 0.7298 | 0.5532 | 0.5514 | 0.4744 |
| Domaino pairwise / t46ft-pairwise-9c8d508754b2 (multidomain, n=702) | 0.7362 | 0.5459 | 0.7705 | 0.5375 | 0.7224 | 0.5447 | 0.5417 | 0.4972 |
| Domaino pairwise / t46ft-pairwise-df5fb149c80f (multidomain, n=702) | 0.739 | 0.5591 | 0.7823 | 0.547 | 0.7201 | 0.5367 | 0.5355 | 0.4558 |
| Domaino pairwise / t41ft-pairwise-7e16709cc039 (multidomain, n=702) | 0.7217 | 0.5208 | 0.7643 | 0.5372 | 0.7231 | 0.4699 | 0.4969 | 0.5342 |
| Domaino pairwise / t41ft-pairwise-c9c59fb8e291 (multidomain, n=702) | 0.7248 | 0.5207 | 0.7598 | 0.5142 | 0.702 | 0.4954 | 0.4998 | 0.5 |
| Domaino pairwise / t41ft-pairwise-fe3ed9d50304 (multidomain, n=702) | 0.7198 | 0.5111 | 0.7545 | 0.5022 | 0.7002 | 0.4899 | 0.4954 | 0.4972 |
| Chainsaw v3, re-scored (discontinuous, n=304) | 0.7625 | 0.6036 | 0.7996 | 0.5838 | 0.8348 | 0.6169 | 0.616 | 0.477 |
| Domaino pairwise / t46ft-pairwise-5ba5bcf9f235 (discontinuous, n=318) | 0.6555 | 0.3896 | 0.7094 | 0.465 | 0.7186 | 0.4751 | 0.4619 | 0.6509 |
| Domaino pairwise / t46ft-pairwise-9c8d508754b2 (discontinuous, n=318) | 0.6332 | 0.3311 | 0.6731 | 0.4345 | 0.7025 | 0.4643 | 0.4446 | 0.717 |
| Domaino pairwise / t46ft-pairwise-df5fb149c80f (discontinuous, n=318) | 0.6397 | 0.3631 | 0.6993 | 0.4405 | 0.7026 | 0.4476 | 0.4348 | 0.6761 |
| Domaino pairwise / t41ft-pairwise-7e16709cc039 (discontinuous, n=318) | 0.6007 | 0.278 | 0.6573 | 0.4216 | 0.6857 | 0.3539 | 0.3678 | 0.8145 |
| Domaino pairwise / t41ft-pairwise-c9c59fb8e291 (discontinuous, n=318) | 0.614 | 0.288 | 0.6554 | 0.4153 | 0.6651 | 0.3917 | 0.3772 | 0.7421 |
| Domaino pairwise / t41ft-pairwise-fe3ed9d50304 (discontinuous, n=318) | 0.6166 | 0.2839 | 0.6586 | 0.4134 | 0.6841 | 0.3947 | 0.3913 | 0.7264 |

## By chain category, mean IoU

| Method | all | single domain | multidomain | continuous | discontinuous |
|---|---|---|---|---|---|
| Chainsaw v3, re-scored | 0.8705 (n=1349) | 0.9333 (n=651) | 0.812 (n=698) | 0.9087 (n=1045) | 0.7394 (n=304) |
| Domaino pairwise / t46ft-pairwise-5ba5bcf9f235 | 0.8161 (n=1355) | 0.9269 (n=653) | 0.713 (n=702) | 0.8766 (n=1037) | 0.6188 (n=318) |
| Domaino pairwise / t46ft-pairwise-9c8d508754b2 | 0.8074 (n=1355) | 0.917 (n=653) | 0.7055 (n=702) | 0.8719 (n=1037) | 0.5971 (n=318) |
| Domaino pairwise / t46ft-pairwise-df5fb149c80f | 0.8097 (n=1355) | 0.9221 (n=653) | 0.7051 (n=702) | 0.8748 (n=1037) | 0.5971 (n=318) |
| Domaino pairwise / t41ft-pairwise-7e16709cc039 | 0.8032 (n=1355) | 0.925 (n=653) | 0.69 (n=702) | 0.8769 (n=1037) | 0.5631 (n=318) |
| Domaino pairwise / t41ft-pairwise-c9c59fb8e291 | 0.8041 (n=1355) | 0.9197 (n=653) | 0.6966 (n=702) | 0.8729 (n=1037) | 0.5796 (n=318) |
| Domaino pairwise / t41ft-pairwise-fe3ed9d50304 | 0.8025 (n=1355) | 0.9241 (n=653) | 0.6893 (n=702) | 0.8701 (n=1037) | 0.5821 (n=318) |

## How comparable are the two ground truths

On the 1349 chains both cover, the two ground truths agree on the domain count for 1349 (100.0%). Mean signed difference in domain count, ours minus theirs: 0. Mean shape distance 0.0045.

Their choppings index observed structure residues and ours index SEQRES, so each method is scored against the ground truth in its own coordinate space. These figures are what makes that defensible or not.

## Caveats

- Chainsaw reads the experimental 3D structure (pairwise Ca distances and secondary structure). Domaino reads the sequence; rows marked 'sequence + AlphaFold' also read the AlphaFold DB model of the chain (pLDDT, Ca distances, PAE), never the experimental structure.
- Chainsaw's published IoU weights each domain by its length and reproduces exactly from its released file (see paper_metrics); the mean IoU column here weights domains equally. Its true_chopping column is wrong for 257 chains, so the truth is read from the named columns instead. Reports generated before 2026-11-30 read true_chopping and understate Chainsaw.
- The two ground truths index different coordinate spaces (observed structure residues versus SEQRES), so each method is scored against its own; see ground_truth_agreement.
- Every Domaino row decodes with the settings T3.5 tuned on validation data and stored in its checkpoint; the benchmark chose nothing.
