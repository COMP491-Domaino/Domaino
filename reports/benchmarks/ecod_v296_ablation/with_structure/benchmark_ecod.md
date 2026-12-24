# Own benchmark: dataset_v3 benchmark_ecod (14549 chains)

| Model | Runs | Subset | Group | Chains | IoU | IoU (length-weighted) | Domains correct | NDO | Boundary MCC ±20 |
|---|---|---|---|---|---|---|---|---|---|
| t46ft | 1 | all | all | 14549 | 0.818 | 0.822 | 0.668 | 0.807 | 0.335 |
| t46ft | 1 | all | single_domain | 10873 | 0.859 | 0.859 | 0.726 | 0.842 | n/a |
| t46ft | 1 | all | multidomain | 3676 | 0.694 | 0.713 | 0.497 | 0.705 | 0.398 |
| t46ft | 1 | all | discontinuous | 861 | 0.607 | 0.641 | 0.353 | 0.618 | 0.343 |
| t46ft | 1 | with_alphafold | all | 10634 | 0.810 | 0.815 | 0.652 | 0.808 | 0.350 |
| t46ft | 1 | with_alphafold | single_domain | 7927 | 0.851 | 0.851 | 0.708 | 0.845 | n/a |
| t46ft | 1 | with_alphafold | multidomain | 2707 | 0.691 | 0.711 | 0.488 | 0.703 | 0.416 |
| t46ft | 1 | with_alphafold | discontinuous | 674 | 0.625 | 0.659 | 0.385 | 0.638 | 0.380 |
| t46ft | 1 | without_alphafold | all | 3915 | 0.838 | 0.842 | 0.713 | 0.803 | 0.292 |
| t46ft | 1 | without_alphafold | single_domain | 2946 | 0.883 | 0.883 | 0.776 | 0.834 | n/a |
| t46ft | 1 | without_alphafold | multidomain | 969 | 0.703 | 0.719 | 0.523 | 0.710 | 0.345 |
| t46ft | 1 | without_alphafold | discontinuous | 187 | 0.539 | 0.573 | 0.238 | 0.549 | 0.224 |
