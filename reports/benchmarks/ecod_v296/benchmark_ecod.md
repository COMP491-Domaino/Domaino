# Own benchmark: dataset_v3 benchmark_ecod (14549 chains)

| Model | Runs | Subset | Group | Chains | IoU | IoU (length-weighted) | Domains correct | NDO | Boundary MCC ±20 |
|---|---|---|---|---|---|---|---|---|---|
| v6ft | 2 | all | all | 14549 | 0.807 ± 0.005 | 0.814 ± 0.004 | 0.660 ± 0.001 | 0.804 ± 0.000 | 0.311 ± 0.006 |
| v6ft | 2 | all | single_domain | 10873 | 0.862 ± 0.002 | 0.862 ± 0.002 | 0.731 ± 0.007 | 0.848 ± 0.004 | n/a |
| v6ft | 2 | all | multidomain | 3676 | 0.645 ± 0.025 | 0.671 ± 0.021 | 0.453 ± 0.018 | 0.676 ± 0.012 | 0.373 ± 0.006 |
| v6ft | 2 | all | discontinuous | 861 | 0.554 ± 0.027 | 0.592 ± 0.026 | 0.326 ± 0.022 | 0.589 ± 0.016 | 0.313 ± 0.011 |
| v6ft | 2 | with_alphafold | all | 10634 | 0.799 ± 0.005 | 0.806 ± 0.004 | 0.644 ± 0.002 | 0.806 ± 0.000 | 0.323 ± 0.006 |
| v6ft | 2 | with_alphafold | single_domain | 7927 | 0.855 ± 0.002 | 0.855 ± 0.002 | 0.716 ± 0.009 | 0.852 ± 0.004 | n/a |
| v6ft | 2 | with_alphafold | multidomain | 2707 | 0.634 ± 0.027 | 0.664 ± 0.023 | 0.432 ± 0.019 | 0.670 ± 0.013 | 0.380 ± 0.007 |
| v6ft | 2 | with_alphafold | discontinuous | 674 | 0.566 ± 0.027 | 0.606 ± 0.027 | 0.350 ± 0.022 | 0.605 ± 0.021 | 0.341 ± 0.012 |
| v6ft | 2 | without_alphafold | all | 3915 | 0.832 ± 0.004 | 0.836 ± 0.004 | 0.705 ± 0.002 | 0.801 ± 0.001 | 0.280 ± 0.007 |
| v6ft | 2 | without_alphafold | single_domain | 2946 | 0.883 ± 0.001 | 0.883 ± 0.001 | 0.769 ± 0.002 | 0.837 ± 0.004 | n/a |
| v6ft | 2 | without_alphafold | multidomain | 969 | 0.675 ± 0.019 | 0.693 ± 0.016 | 0.510 ± 0.014 | 0.694 ± 0.011 | 0.353 ± 0.004 |
| v6ft | 2 | without_alphafold | discontinuous | 187 | 0.509 ± 0.028 | 0.540 ± 0.022 | 0.241 ± 0.025 | 0.531 ± 0.001 | 0.223 ± 0.011 |
