# Own benchmark: dataset_v3 benchmark_chainsaw (2333 chains)

| Model | Runs | Subset | Group | Chains | IoU | IoU (length-weighted) | Domains correct | NDO | Boundary MCC ±20 |
|---|---|---|---|---|---|---|---|---|---|
| t46ft | 1 | all | all | 2333 | 0.808 | 0.823 | 0.719 | 0.853 | 0.530 |
| t46ft | 1 | all | single_domain | 1113 | 0.933 | 0.933 | 0.911 | 0.940 | n/a |
| t46ft | 1 | all | multidomain | 1220 | 0.695 | 0.723 | 0.543 | 0.773 | 0.516 |
| t46ft | 1 | all | discontinuous | 611 | 0.603 | 0.639 | 0.374 | 0.701 | 0.441 |
| t46ft | 1 | with_alphafold | all | 2060 | 0.811 | 0.826 | 0.725 | 0.856 | 0.534 |
| t46ft | 1 | with_alphafold | single_domain | 984 | 0.934 | 0.934 | 0.914 | 0.941 | n/a |
| t46ft | 1 | with_alphafold | multidomain | 1076 | 0.699 | 0.727 | 0.552 | 0.778 | 0.521 |
| t46ft | 1 | with_alphafold | discontinuous | 535 | 0.603 | 0.639 | 0.382 | 0.706 | 0.448 |
| t46ft | 1 | without_alphafold | all | 273 | 0.786 | 0.802 | 0.671 | 0.830 | 0.497 |
| t46ft | 1 | without_alphafold | single_domain | 129 | 0.924 | 0.924 | 0.891 | 0.935 | n/a |
| t46ft | 1 | without_alphafold | multidomain | 144 | 0.661 | 0.693 | 0.474 | 0.736 | 0.482 |
| t46ft | 1 | without_alphafold | discontinuous | 76 | 0.603 | 0.644 | 0.320 | 0.671 | 0.388 |

End to end: a labelled true domain is right at a level when a predicted domain matches it at IoU >= 0.8 and carries the right code (missed, abstained or wrong = wrong):

| Model | Runs | Subset | Level | Domains | Accuracy |
|---|---|---|---|---|---|
| t46ft | 1 | all | C | 3877 | 0.618 |
| t46ft | 1 | all | A | 3877 | 0.531 |
| t46ft | 1 | all | T | 3877 | 0.425 |
| t46ft | 1 | all | H | 3877 | 0.240 |
| t46ft | 1 | with_alphafold | C | 3428 | 0.626 |
| t46ft | 1 | with_alphafold | A | 3428 | 0.539 |
| t46ft | 1 | with_alphafold | T | 3428 | 0.431 |
| t46ft | 1 | with_alphafold | H | 3428 | 0.245 |
| t46ft | 1 | without_alphafold | C | 449 | 0.561 |
| t46ft | 1 | without_alphafold | A | 449 | 0.470 |
| t46ft | 1 | without_alphafold | T | 449 | 0.379 |
| t46ft | 1 | without_alphafold | H | 449 | 0.205 |

CATH code of each labelled true domain (true boundaries; H abstention counted wrong):

| Model | Runs | Level | Domains | Accuracy |
|---|---|---|---|---|
| t46ft | 1 | C | 3877 | 0.951 |
| t46ft | 1 | A | 3877 | 0.790 |
| t46ft | 1 | T | 3877 | 0.599 |
| t46ft | 1 | H | 3877 | 0.336 |
