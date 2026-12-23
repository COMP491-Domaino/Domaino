# Domain parsers on benchmark_ecod_common.txt (9150 chains)

Ground truth: ECOD, PDB entries deposited after every method's training data. A method is scored on the chains it answered; `Chains` says how many those were.

## all
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 9150 | 0.717 | 0.722 | 0.693 | 0.475 | 0.628 | 15765 | 12902 |
| Chainsaw (no post-processing) | structure | 1 | 9150 | 0.807 | 0.811 | 0.779 | 0.580 | 0.594 | 17221 | 12902 |
| Merizo | structure | 1 | 9150 | 0.715 | 0.717 | 0.682 | 0.411 | 0.451 | 19232 | 12902 |
| UniDoc | structure | 1 | 9150 | 0.769 | 0.771 | 0.748 | 0.507 | 0.528 | 19747 | 12902 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 9150 | 0.747 | 0.749 | 0.727 | 0.481 | 0.558 | 19094 | 12902 |
| AFragmenter | structure | 1 | 9150 | 0.726 | 0.735 | 0.697 | 0.427 | 0.315 | 24107 | 12902 |
| DeepDom | sequence | 1 | 9150 | 0.738 | 0.752 | 0.767 | 0.430 | 0.630 | 14108 | 12902 |
| DCTdomain | sequence | 1 | 9150 | 0.706 | 0.703 | 0.653 | 0.419 | 0.348 | 27783 | 12902 |
| Domaino T4.6 | sequence | 1 | 9150 | 0.811 | 0.817 | 0.815 | 0.593 | 0.692 | 15334 | 12902 |
| Domaino time-split | sequence | 2 | 9150 | 0.812 ± 0.005 | 0.820 ± 0.003 | 0.824 ± 0.001 | 0.593 ± 0.010 | 0.725 ± 0.004 | 14233 ± 636 | 12902 |
| One domain per chain | none | 1 | 9150 | 0.720 | 0.741 | 0.809 | 0.429 | 0.739 | 9150 | 12902 |

## single_domain
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 6758 | 0.732 | 0.732 | 0.700 | 0.494 | 0.654 | 9379 | 6758 |
| Chainsaw (no post-processing) | structure | 1 | 6758 | 0.832 | 0.832 | 0.796 | 0.631 | 0.608 | 10277 | 6758 |
| Merizo | structure | 1 | 6758 | 0.718 | 0.718 | 0.681 | 0.393 | 0.416 | 12128 | 6758 |
| UniDoc | structure | 1 | 6758 | 0.810 | 0.810 | 0.784 | 0.613 | 0.568 | 11599 | 6758 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 6758 | 0.781 | 0.781 | 0.756 | 0.566 | 0.602 | 11150 | 6758 |
| AFragmenter | structure | 1 | 6758 | 0.776 | 0.776 | 0.731 | 0.542 | 0.324 | 15729 | 6758 |
| DeepDom | sequence | 1 | 6758 | 0.842 | 0.842 | 0.844 | 0.679 | 0.739 | 9010 | 6758 |
| DCTdomain | sequence | 1 | 6758 | 0.722 | 0.722 | 0.681 | 0.477 | 0.391 | 15722 | 6758 |
| Domaino T4.6 | sequence | 1 | 6758 | 0.854 | 0.854 | 0.853 | 0.715 | 0.739 | 8837 | 6758 |
| Domaino time-split | sequence | 2 | 6758 | 0.867 ± 0.004 | 0.867 ± 0.004 | 0.870 ± 0.006 | 0.748 ± 0.007 | 0.789 ± 0.006 | 8400 ± 127 | 6758 |
| One domain per chain | none | 1 | 6758 | 0.895 | 0.895 | 0.924 | 0.811 | 1.000 | 6758 | 6758 |

## multidomain
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 2392 | 0.675 | 0.692 | 0.673 | 0.455 | 0.555 | 6386 | 6144 |
| Chainsaw (no post-processing) | structure | 1 | 2392 | 0.739 | 0.755 | 0.731 | 0.524 | 0.555 | 6944 | 6144 |
| Merizo | structure | 1 | 2392 | 0.705 | 0.713 | 0.685 | 0.430 | 0.551 | 7104 | 6144 |
| UniDoc | structure | 1 | 2392 | 0.654 | 0.661 | 0.645 | 0.390 | 0.418 | 8148 | 6144 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 2392 | 0.651 | 0.658 | 0.644 | 0.387 | 0.435 | 7944 | 6144 |
| AFragmenter | structure | 1 | 2392 | 0.584 | 0.618 | 0.600 | 0.301 | 0.288 | 8378 | 6144 |
| DeepDom | sequence | 1 | 2392 | 0.446 | 0.499 | 0.551 | 0.156 | 0.322 | 5098 | 6144 |
| DCTdomain | sequence | 1 | 2392 | 0.663 | 0.649 | 0.574 | 0.356 | 0.226 | 12061 | 6144 |
| Domaino T4.6 | sequence | 1 | 2392 | 0.690 | 0.711 | 0.707 | 0.459 | 0.559 | 6497 | 6144 |
| Domaino time-split | sequence | 2 | 2392 | 0.655 ± 0.028 | 0.686 ± 0.021 | 0.696 ± 0.011 | 0.422 ± 0.028 | 0.546 ± 0.001 | 5834 ± 510 | 6144 |
| One domain per chain | none | 1 | 2392 | 0.227 | 0.309 | 0.483 | 0.010 | 0.000 | 2392 | 6144 |

## discontinuous
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 603 | 0.669 | 0.696 | 0.663 | 0.424 | 0.481 | 1766 | 1770 |
| Chainsaw (no post-processing) | structure | 1 | 603 | 0.702 | 0.731 | 0.692 | 0.449 | 0.474 | 1890 | 1770 |
| Merizo | structure | 1 | 603 | 0.635 | 0.659 | 0.615 | 0.313 | 0.463 | 1938 | 1770 |
| UniDoc | structure | 1 | 603 | 0.607 | 0.627 | 0.601 | 0.308 | 0.333 | 2282 | 1770 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 603 | 0.608 | 0.628 | 0.605 | 0.312 | 0.352 | 2241 | 1770 |
| AFragmenter | structure | 1 | 603 | 0.533 | 0.578 | 0.537 | 0.230 | 0.214 | 2353 | 1770 |
| DeepDom | sequence | 1 | 603 | 0.387 | 0.436 | 0.466 | 0.071 | 0.255 | 1362 | 1770 |
| DCTdomain | sequence | 1 | 603 | 0.560 | 0.557 | 0.439 | 0.202 | 0.118 | 3707 | 1770 |
| Domaino T4.6 | sequence | 1 | 603 | 0.628 | 0.662 | 0.647 | 0.354 | 0.502 | 1731 | 1770 |
| Domaino time-split | sequence | 2 | 603 | 0.588 ± 0.030 | 0.629 ± 0.026 | 0.635 ± 0.008 | 0.308 ± 0.026 | 0.466 ± 0.014 | 1484 ± 199 | 1770 |
| One domain per chain | none | 1 | 603 | 0.255 | 0.314 | 0.450 | 0.016 | 0.168 | 603 | 1770 |

## continuous
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 8547 | 0.720 | 0.723 | 0.695 | 0.483 | 0.638 | 13999 | 11132 |
| Chainsaw (no post-processing) | structure | 1 | 8547 | 0.815 | 0.817 | 0.785 | 0.601 | 0.603 | 15331 | 11132 |
| Merizo | structure | 1 | 8547 | 0.720 | 0.721 | 0.687 | 0.426 | 0.450 | 17294 | 11132 |
| UniDoc | structure | 1 | 8547 | 0.780 | 0.781 | 0.758 | 0.538 | 0.542 | 17465 | 11132 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 8547 | 0.757 | 0.758 | 0.736 | 0.507 | 0.573 | 16853 | 11132 |
| AFragmenter | structure | 1 | 8547 | 0.740 | 0.746 | 0.708 | 0.459 | 0.322 | 21754 | 11132 |
| DeepDom | sequence | 1 | 8547 | 0.763 | 0.774 | 0.788 | 0.487 | 0.656 | 12746 | 11132 |
| DCTdomain | sequence | 1 | 8547 | 0.717 | 0.713 | 0.668 | 0.454 | 0.364 | 24076 | 11132 |
| Domaino T4.6 | sequence | 1 | 8547 | 0.824 | 0.827 | 0.827 | 0.631 | 0.705 | 13603 | 11132 |
| Domaino time-split | sequence | 2 | 8547 | 0.828 ± 0.003 | 0.833 ± 0.001 | 0.837 ± 0.002 | 0.638 ± 0.007 | 0.743 ± 0.006 | 12748 ± 438 | 11132 |
| One domain per chain | none | 1 | 8547 | 0.753 | 0.771 | 0.835 | 0.495 | 0.779 | 8547 | 11132 |
