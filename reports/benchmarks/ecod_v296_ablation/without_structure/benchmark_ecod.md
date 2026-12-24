# Own benchmark: dataset_v3 benchmark_ecod (14549 chains)

| Model | Runs | Subset | Group | Chains | IoU | IoU (length-weighted) | Domains correct | NDO | Boundary MCC ±20 |
|---|---|---|---|---|---|---|---|---|---|
| t46ft | 1 | all | all | 14549 | 0.814 | 0.820 | 0.666 | 0.806 | 0.322 |
| t46ft | 1 | all | single_domain | 10873 | 0.861 | 0.861 | 0.732 | 0.845 | n/a |
| t46ft | 1 | all | multidomain | 3676 | 0.675 | 0.697 | 0.469 | 0.693 | 0.380 |
| t46ft | 1 | all | discontinuous | 861 | 0.575 | 0.611 | 0.306 | 0.599 | 0.317 |
| t46ft | 1 | with_alphafold | all | 10634 | 0.805 | 0.811 | 0.648 | 0.807 | 0.333 |
| t46ft | 1 | with_alphafold | single_domain | 7927 | 0.853 | 0.853 | 0.716 | 0.849 | n/a |
| t46ft | 1 | with_alphafold | multidomain | 2707 | 0.664 | 0.689 | 0.450 | 0.687 | 0.392 |
| t46ft | 1 | with_alphafold | discontinuous | 674 | 0.585 | 0.622 | 0.325 | 0.612 | 0.347 |
| t46ft | 1 | without_alphafold | all | 3915 | 0.838 | 0.842 | 0.713 | 0.803 | 0.292 |
| t46ft | 1 | without_alphafold | single_domain | 2946 | 0.883 | 0.883 | 0.776 | 0.834 | n/a |
| t46ft | 1 | without_alphafold | multidomain | 969 | 0.703 | 0.719 | 0.523 | 0.710 | 0.345 |
| t46ft | 1 | without_alphafold | discontinuous | 187 | 0.539 | 0.573 | 0.238 | 0.549 | 0.224 |
