# Own benchmark: dataset_v3 benchmark_ecod (14549 chains)

| Model | Runs | Subset | Group | Chains | IoU | IoU (length-weighted) | Domains correct | NDO | Boundary MCC ±20 |
|---|---|---|---|---|---|---|---|---|---|
| v6ft | 2 | all | all | 14549 | 0.807 ± 0.004 | 0.814 ± 0.003 | 0.659 ± 0.004 | 0.804 ± 0.002 | 0.308 ± 0.003 |
| v6ft | 2 | all | single_domain | 10873 | 0.862 ± 0.004 | 0.862 ± 0.004 | 0.728 ± 0.012 | 0.848 ± 0.006 | n/a |
| v6ft | 2 | all | multidomain | 3676 | 0.644 ± 0.026 | 0.671 ± 0.022 | 0.453 ± 0.018 | 0.675 ± 0.011 | 0.370 ± 0.002 |
| v6ft | 2 | all | discontinuous | 861 | 0.553 ± 0.030 | 0.591 ± 0.028 | 0.324 ± 0.022 | 0.587 ± 0.015 | 0.308 ± 0.008 |
| v6ft | 2 | with_alphafold | all | 10634 | 0.798 ± 0.004 | 0.805 ± 0.003 | 0.642 ± 0.005 | 0.805 ± 0.002 | 0.320 ± 0.003 |
| v6ft | 2 | with_alphafold | single_domain | 7927 | 0.854 ± 0.004 | 0.854 ± 0.004 | 0.714 ± 0.014 | 0.852 ± 0.006 | n/a |
| v6ft | 2 | with_alphafold | multidomain | 2707 | 0.634 ± 0.029 | 0.663 ± 0.024 | 0.431 ± 0.020 | 0.669 ± 0.013 | 0.379 ± 0.004 |
| v6ft | 2 | with_alphafold | discontinuous | 674 | 0.566 ± 0.029 | 0.605 ± 0.028 | 0.346 ± 0.021 | 0.605 ± 0.020 | 0.339 ± 0.011 |
| v6ft | 2 | without_alphafold | all | 3915 | 0.831 ± 0.003 | 0.836 ± 0.002 | 0.704 ± 0.001 | 0.800 ± 0.003 | 0.276 ± 0.003 |
| v6ft | 2 | without_alphafold | single_domain | 2946 | 0.883 ± 0.002 | 0.883 ± 0.002 | 0.767 ± 0.006 | 0.836 ± 0.006 | n/a |
| v6ft | 2 | without_alphafold | multidomain | 969 | 0.674 ± 0.019 | 0.692 ± 0.016 | 0.512 ± 0.013 | 0.692 ± 0.008 | 0.344 ± 0.004 |
| v6ft | 2 | without_alphafold | discontinuous | 187 | 0.507 ± 0.033 | 0.539 ± 0.027 | 0.243 ± 0.025 | 0.525 ± 0.003 | 0.212 ± 0.003 |
