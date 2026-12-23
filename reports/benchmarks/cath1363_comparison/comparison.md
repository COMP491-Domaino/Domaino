# Domain parsers on benchmark_chainsaw_test1363.txt (1355 chains)

Ground truth: ECOD, PDB entries deposited after every method's training data. A method is scored on the chains it answered; `Chains` says how many those were.

## all
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw (re-run here) | structure | 1 | 1351 | 0.767 | 0.780 | 0.789 | 0.591 | 0.747 | 2286 | 2383 |
| UniDoc | structure | 1 | 1334 | 0.815 | 0.826 | 0.846 | 0.625 | 0.699 | 2467 | 2359 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 1355 | 0.816 | 0.832 | 0.858 | 0.643 | 0.757 | 2260 | 2387 |
| One domain per chain | none | 1 | 1355 | 0.570 | 0.608 | 0.730 | 0.250 | 0.482 | 1355 | 2387 |

## single_domain
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw (re-run here) | structure | 1 | 649 | 0.812 | 0.812 | 0.805 | 0.703 | 0.837 | 719 | 649 |
| UniDoc | structure | 1 | 637 | 0.920 | 0.920 | 0.914 | 0.834 | 0.851 | 755 | 637 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 653 | 0.927 | 0.927 | 0.934 | 0.897 | 0.930 | 701 | 653 |
| One domain per chain | none | 1 | 653 | 0.923 | 0.923 | 0.947 | 0.908 | 1.000 | 653 | 653 |

## multidomain
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw (re-run here) | structure | 1 | 702 | 0.725 | 0.750 | 0.774 | 0.550 | 0.664 | 1567 | 1734 |
| UniDoc | structure | 1 | 697 | 0.720 | 0.740 | 0.784 | 0.548 | 0.559 | 1712 | 1722 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 702 | 0.713 | 0.743 | 0.787 | 0.547 | 0.597 | 1559 | 1734 |
| One domain per chain | none | 1 | 702 | 0.241 | 0.314 | 0.528 | 0.002 | 0.000 | 702 | 1734 |

## discontinuous
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw (re-run here) | structure | 1 | 318 | 0.673 | 0.697 | 0.731 | 0.456 | 0.572 | 755 | 847 |
| UniDoc | structure | 1 | 316 | 0.591 | 0.624 | 0.700 | 0.375 | 0.411 | 760 | 842 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 318 | 0.619 | 0.655 | 0.709 | 0.372 | 0.475 | 728 | 847 |
| One domain per chain | none | 1 | 318 | 0.238 | 0.316 | 0.525 | 0.006 | 0.009 | 318 | 847 |

## continuous
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw (re-run here) | structure | 1 | 1033 | 0.796 | 0.805 | 0.807 | 0.666 | 0.801 | 1531 | 1536 |
| UniDoc | structure | 1 | 1018 | 0.885 | 0.888 | 0.892 | 0.764 | 0.788 | 1707 | 1517 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 1037 | 0.877 | 0.885 | 0.903 | 0.792 | 0.844 | 1532 | 1540 |
| One domain per chain | none | 1 | 1037 | 0.672 | 0.697 | 0.793 | 0.384 | 0.627 | 1037 | 1540 |
