# Domain parsers on benchmark_ecod_common.txt (8932 chains)

Ground truth: ECOD, PDB entries deposited after every method's training data. A method is scored on the chains it answered; `Chains` says how many those were.

## all
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 8932 | 0.735 | 0.739 | 0.710 | 0.485 | 0.643 | 15765 | 12631 |
| Merizo | structure | 1 | 8932 | 0.714 | 0.716 | 0.681 | 0.409 | 0.444 | 18905 | 12631 |
| UniDoc | structure | 1 | 8932 | 0.768 | 0.770 | 0.747 | 0.505 | 0.523 | 19410 | 12631 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 8932 | 0.747 | 0.749 | 0.726 | 0.480 | 0.553 | 18771 | 12631 |
| AFragmenter | AlphaFold PAE | 1 | 8932 | 0.727 | 0.736 | 0.700 | 0.428 | 0.319 | 23447 | 12631 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 8932 | 0.811 | 0.817 | 0.815 | 0.593 | 0.690 | 15039 | 12631 |
| Domaino time-split | sequence + AlphaFold | 2 | 8932 | 0.812 ± 0.005 | 0.821 ± 0.003 | 0.825 ± 0.001 | 0.593 ± 0.009 | 0.724 ± 0.004 | 13948 ± 627 | 12631 |
| One domain per chain | none | 1 | 8932 | 0.722 | 0.743 | 0.811 | 0.432 | 0.737 | 8932 | 12631 |

## single_domain
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 6584 | 0.751 | 0.751 | 0.719 | 0.507 | 0.671 | 9379 | 6584 |
| Merizo | structure | 1 | 6584 | 0.716 | 0.716 | 0.679 | 0.389 | 0.406 | 11898 | 6584 |
| UniDoc | structure | 1 | 6584 | 0.809 | 0.809 | 0.783 | 0.611 | 0.562 | 11373 | 6584 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 6584 | 0.781 | 0.781 | 0.755 | 0.566 | 0.596 | 10935 | 6584 |
| AFragmenter | AlphaFold PAE | 1 | 6584 | 0.779 | 0.779 | 0.737 | 0.548 | 0.330 | 15216 | 6584 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 6584 | 0.854 | 0.854 | 0.853 | 0.715 | 0.736 | 8630 | 6584 |
| Domaino time-split | sequence + AlphaFold | 2 | 6584 | 0.868 ± 0.004 | 0.868 ± 0.004 | 0.870 ± 0.005 | 0.750 ± 0.007 | 0.787 ± 0.006 | 8195 ± 123 | 6584 |
| One domain per chain | none | 1 | 6584 | 0.898 | 0.898 | 0.928 | 0.821 | 1.000 | 6584 | 6584 |

## multidomain
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 2348 | 0.688 | 0.705 | 0.686 | 0.462 | 0.565 | 6386 | 6047 |
| Merizo | structure | 1 | 2348 | 0.707 | 0.715 | 0.686 | 0.430 | 0.549 | 7007 | 6047 |
| UniDoc | structure | 1 | 2348 | 0.655 | 0.661 | 0.645 | 0.389 | 0.416 | 8037 | 6047 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 2348 | 0.651 | 0.658 | 0.644 | 0.386 | 0.434 | 7836 | 6047 |
| AFragmenter | AlphaFold PAE | 1 | 2348 | 0.582 | 0.616 | 0.598 | 0.297 | 0.288 | 8231 | 6047 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 2348 | 0.692 | 0.713 | 0.708 | 0.460 | 0.560 | 6409 | 6047 |
| Domaino time-split | sequence + AlphaFold | 2 | 2348 | 0.656 ± 0.028 | 0.687 ± 0.021 | 0.697 ± 0.011 | 0.423 ± 0.027 | 0.546 ± 0.001 | 5754 ± 504 | 6047 |
| One domain per chain | none | 1 | 2348 | 0.227 | 0.309 | 0.484 | 0.010 | 0.000 | 2348 | 6047 |

## discontinuous
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 594 | 0.679 | 0.706 | 0.673 | 0.428 | 0.488 | 1766 | 1755 |
| Merizo | structure | 1 | 594 | 0.635 | 0.659 | 0.615 | 0.313 | 0.460 | 1918 | 1755 |
| UniDoc | structure | 1 | 594 | 0.607 | 0.627 | 0.600 | 0.308 | 0.330 | 2265 | 1755 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 594 | 0.608 | 0.628 | 0.604 | 0.312 | 0.348 | 2224 | 1755 |
| AFragmenter | AlphaFold PAE | 1 | 594 | 0.529 | 0.575 | 0.536 | 0.226 | 0.217 | 2323 | 1755 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 594 | 0.629 | 0.663 | 0.648 | 0.354 | 0.505 | 1715 | 1755 |
| Domaino time-split | sequence + AlphaFold | 2 | 594 | 0.586 ± 0.030 | 0.627 ± 0.026 | 0.635 ± 0.008 | 0.305 ± 0.026 | 0.466 ± 0.015 | 1466 ± 197 | 1755 |
| One domain per chain | none | 1 | 594 | 0.253 | 0.312 | 0.449 | 0.017 | 0.163 | 594 | 1755 |

## continuous
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 8338 | 0.739 | 0.742 | 0.713 | 0.495 | 0.654 | 13999 | 10876 |
| Merizo | structure | 1 | 8338 | 0.719 | 0.720 | 0.685 | 0.424 | 0.443 | 16987 | 10876 |
| UniDoc | structure | 1 | 8338 | 0.780 | 0.780 | 0.757 | 0.537 | 0.537 | 17145 | 10876 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 8338 | 0.757 | 0.757 | 0.735 | 0.507 | 0.568 | 16547 | 10876 |
| AFragmenter | AlphaFold PAE | 1 | 8338 | 0.741 | 0.747 | 0.712 | 0.460 | 0.326 | 21124 | 10876 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 8338 | 0.824 | 0.828 | 0.827 | 0.632 | 0.703 | 13324 | 10876 |
| Domaino time-split | sequence + AlphaFold | 2 | 8338 | 0.829 ± 0.003 | 0.834 ± 0.001 | 0.838 ± 0.002 | 0.640 ± 0.007 | 0.742 ± 0.006 | 12482 ± 430 | 10876 |
| One domain per chain | none | 1 | 8338 | 0.755 | 0.774 | 0.837 | 0.499 | 0.778 | 8338 | 10876 |

## identity <30%
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 957 | 0.763 | 0.766 | 0.720 | 0.566 | 0.620 | 1786 | 1353 |
| Merizo | structure | 1 | 957 | 0.680 | 0.679 | 0.626 | 0.367 | 0.391 | 2235 | 1353 |
| UniDoc | structure | 1 | 957 | 0.720 | 0.718 | 0.671 | 0.440 | 0.417 | 2509 | 1353 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 957 | 0.695 | 0.694 | 0.652 | 0.409 | 0.462 | 2370 | 1353 |
| AFragmenter | AlphaFold PAE | 1 | 957 | 0.673 | 0.679 | 0.601 | 0.350 | 0.189 | 3396 | 1353 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 957 | 0.777 | 0.784 | 0.777 | 0.552 | 0.648 | 1620 | 1353 |
| Domaino time-split | sequence + AlphaFold | 2 | 957 | 0.789 ± 0.006 | 0.800 ± 0.004 | 0.806 ± 0.004 | 0.567 ± 0.002 | 0.719 ± 0.004 | 1426 ± 83 | 1353 |
| One domain per chain | none | 1 | 957 | 0.670 | 0.691 | 0.759 | 0.369 | 0.714 | 957 | 1353 |

## identity 30-50%
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 1215 | 0.742 | 0.747 | 0.726 | 0.509 | 0.612 | 2198 | 1722 |
| Merizo | structure | 1 | 1215 | 0.700 | 0.700 | 0.675 | 0.401 | 0.400 | 2669 | 1722 |
| UniDoc | structure | 1 | 1215 | 0.748 | 0.749 | 0.733 | 0.474 | 0.481 | 2722 | 1722 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 1215 | 0.734 | 0.735 | 0.722 | 0.459 | 0.504 | 2625 | 1722 |
| AFragmenter | AlphaFold PAE | 1 | 1215 | 0.705 | 0.712 | 0.664 | 0.391 | 0.272 | 3529 | 1722 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 1215 | 0.800 | 0.805 | 0.801 | 0.584 | 0.679 | 2082 | 1722 |
| Domaino time-split | sequence + AlphaFold | 2 | 1215 | 0.808 ± 0.003 | 0.817 ± 0.001 | 0.818 ± 0.001 | 0.602 ± 0.014 | 0.739 ± 0.004 | 1933 ± 49 | 1722 |
| One domain per chain | none | 1 | 1215 | 0.694 | 0.718 | 0.788 | 0.399 | 0.713 | 1215 | 1722 |

## identity 50-90%
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 1852 | 0.727 | 0.732 | 0.717 | 0.488 | 0.672 | 3092 | 2465 |
| Merizo | structure | 1 | 1852 | 0.736 | 0.738 | 0.717 | 0.444 | 0.510 | 3619 | 2465 |
| UniDoc | structure | 1 | 1852 | 0.772 | 0.774 | 0.766 | 0.500 | 0.516 | 3837 | 2465 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 1852 | 0.747 | 0.749 | 0.742 | 0.471 | 0.566 | 3629 | 2465 |
| AFragmenter | AlphaFold PAE | 1 | 1852 | 0.721 | 0.729 | 0.695 | 0.413 | 0.285 | 4683 | 2465 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 1852 | 0.814 | 0.818 | 0.820 | 0.609 | 0.707 | 2968 | 2465 |
| Domaino time-split | sequence + AlphaFold | 2 | 1852 | 0.819 ± 0.000 | 0.825 ± 0.001 | 0.833 ± 0.004 | 0.611 ± 0.006 | 0.748 ± 0.014 | 2736 ± 105 | 2465 |
| One domain per chain | none | 1 | 1852 | 0.750 | 0.769 | 0.834 | 0.480 | 0.779 | 1852 | 2465 |

## identity >=90%
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 4908 | 0.730 | 0.735 | 0.702 | 0.463 | 0.645 | 8689 | 7091 |
| Merizo | structure | 1 | 4908 | 0.716 | 0.719 | 0.679 | 0.406 | 0.440 | 10382 | 7091 |
| UniDoc | structure | 1 | 4908 | 0.782 | 0.784 | 0.757 | 0.527 | 0.557 | 10342 | 7091 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 4908 | 0.761 | 0.763 | 0.735 | 0.501 | 0.578 | 10147 | 7091 |
| AFragmenter | AlphaFold PAE | 1 | 4908 | 0.745 | 0.755 | 0.731 | 0.457 | 0.369 | 11839 | 7091 |
| Domaino T4.6 | sequence + AlphaFold | 1 | 4908 | 0.820 | 0.826 | 0.824 | 0.598 | 0.694 | 8369 | 7091 |
| Domaino time-split | sequence + AlphaFold | 2 | 4908 | 0.816 ± 0.007 | 0.824 ± 0.004 | 0.827 ± 0.000 | 0.590 ± 0.011 | 0.712 ± 0.003 | 7854 ± 390 | 7091 |
| One domain per chain | none | 1 | 4908 | 0.727 | 0.749 | 0.818 | 0.436 | 0.732 | 4908 | 7091 |
