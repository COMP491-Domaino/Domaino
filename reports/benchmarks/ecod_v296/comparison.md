# Domain parsers on benchmark_ecod.txt (14549 chains)

Ground truth: ECOD, PDB entries deposited after every method's training data. A method is scored on the chains it answered; `Chains` says how many those were.

## all
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 14086 | 0.719 | 0.723 | 0.679 | 0.482 | 0.624 | 24269 | 19525 |
| Chainsaw (no post-processing) | structure | 1 | 14086 | 0.801 | 0.805 | 0.753 | 0.582 | 0.595 | 26441 | 19525 |
| Merizo | structure | 1 | 13963 | 0.715 | 0.717 | 0.665 | 0.425 | 0.459 | 28578 | 19345 |
| UniDoc | structure | 1 | 12526 | 0.780 | 0.782 | 0.757 | 0.531 | 0.546 | 26564 | 17512 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 12147 | 0.758 | 0.760 | 0.735 | 0.504 | 0.581 | 24904 | 17047 |
| AFragmenter | structure | 1 | 10940 | 0.722 | 0.731 | 0.682 | 0.422 | 0.300 | 29685 | 15307 |
| DeepDom | sequence | 1 | 14549 | 0.754 | 0.767 | 0.766 | 0.463 | 0.639 | 22392 | 20180 |
| DCTdomain | sequence | 1 | 14549 | 0.719 | 0.715 | 0.651 | 0.442 | 0.363 | 43946 | 20180 |
| Domaino T4.6 | sequence | 1 | 14549 | 0.818 | 0.822 | 0.807 | 0.603 | 0.688 | 24153 | 20180 |
| Domaino time-split | sequence | 2 | 14549 | 0.819 ± 0.005 | 0.827 ± 0.003 | 0.819 ± 0.002 | 0.607 ± 0.011 | 0.724 ± 0.009 | 22215 ± 1031 | 20180 |
| One domain per chain | none | 1 | 14549 | 0.715 | 0.735 | 0.800 | 0.424 | 0.747 | 14549 | 20180 |

## single_domain
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 10525 | 0.732 | 0.732 | 0.682 | 0.506 | 0.642 | 14735 | 10525 |
| Chainsaw (no post-processing) | structure | 1 | 10525 | 0.823 | 0.823 | 0.765 | 0.629 | 0.606 | 16153 | 10525 |
| Merizo | structure | 1 | 10434 | 0.719 | 0.719 | 0.661 | 0.420 | 0.430 | 18231 | 10434 |
| UniDoc | structure | 1 | 9295 | 0.818 | 0.818 | 0.789 | 0.632 | 0.575 | 15749 | 9295 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 8964 | 0.789 | 0.789 | 0.760 | 0.584 | 0.616 | 14537 | 8964 |
| AFragmenter | structure | 1 | 8146 | 0.769 | 0.769 | 0.713 | 0.527 | 0.306 | 19658 | 8146 |
| DeepDom | sequence | 1 | 10873 | 0.848 | 0.848 | 0.832 | 0.693 | 0.728 | 14551 | 10873 |
| DCTdomain | sequence | 1 | 10873 | 0.733 | 0.733 | 0.673 | 0.498 | 0.394 | 25267 | 10873 |
| Domaino T4.6 | sequence | 1 | 10873 | 0.859 | 0.859 | 0.842 | 0.726 | 0.728 | 14357 | 10873 |
| Domaino time-split | sequence | 2 | 10873 | 0.874 ± 0.003 | 0.874 ± 0.003 | 0.860 ± 0.006 | 0.762 ± 0.004 | 0.781 ± 0.009 | 13548 ± 227 | 10873 |
| One domain per chain | none | 1 | 10873 | 0.879 | 0.879 | 0.907 | 0.779 | 1.000 | 10873 | 10873 |

## multidomain
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 3561 | 0.681 | 0.697 | 0.668 | 0.454 | 0.570 | 9534 | 9000 |
| Chainsaw (no post-processing) | structure | 1 | 3561 | 0.737 | 0.752 | 0.718 | 0.525 | 0.562 | 10288 | 9000 |
| Merizo | structure | 1 | 3529 | 0.702 | 0.710 | 0.675 | 0.431 | 0.546 | 10347 | 8911 |
| UniDoc | structure | 1 | 3231 | 0.673 | 0.681 | 0.665 | 0.418 | 0.464 | 10815 | 8217 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 3183 | 0.670 | 0.678 | 0.664 | 0.416 | 0.481 | 10367 | 8083 |
| AFragmenter | structure | 1 | 2794 | 0.588 | 0.620 | 0.593 | 0.302 | 0.284 | 10027 | 7161 |
| DeepDom | sequence | 1 | 3676 | 0.478 | 0.527 | 0.570 | 0.193 | 0.376 | 7841 | 9307 |
| DCTdomain | sequence | 1 | 3676 | 0.677 | 0.664 | 0.586 | 0.377 | 0.271 | 18679 | 9307 |
| Domaino T4.6 | sequence | 1 | 3676 | 0.694 | 0.713 | 0.705 | 0.460 | 0.571 | 9796 | 9307 |
| Domaino time-split | sequence | 2 | 3676 | 0.657 ± 0.028 | 0.687 ± 0.021 | 0.696 ± 0.011 | 0.426 ± 0.028 | 0.555 ± 0.007 | 8668 ± 804 | 9307 |
| One domain per chain | none | 1 | 3676 | 0.230 | 0.309 | 0.484 | 0.010 | 0.000 | 3676 | 9307 |

## discontinuous
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 822 | 0.665 | 0.688 | 0.638 | 0.407 | 0.466 | 2497 | 2420 |
| Chainsaw (no post-processing) | structure | 1 | 822 | 0.695 | 0.721 | 0.663 | 0.430 | 0.451 | 2677 | 2420 |
| Merizo | structure | 1 | 814 | 0.622 | 0.646 | 0.586 | 0.292 | 0.451 | 2694 | 2392 |
| UniDoc | structure | 1 | 755 | 0.605 | 0.625 | 0.595 | 0.296 | 0.338 | 2928 | 2234 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 753 | 0.606 | 0.626 | 0.595 | 0.301 | 0.352 | 2881 | 2214 |
| AFragmenter | structure | 1 | 700 | 0.534 | 0.579 | 0.525 | 0.228 | 0.201 | 2873 | 2064 |
| DeepDom | sequence | 1 | 861 | 0.378 | 0.426 | 0.445 | 0.064 | 0.270 | 1993 | 2545 |
| DCTdomain | sequence | 1 | 861 | 0.553 | 0.547 | 0.410 | 0.183 | 0.107 | 5704 | 2545 |
| Domaino T4.6 | sequence | 1 | 861 | 0.607 | 0.641 | 0.618 | 0.313 | 0.466 | 2458 | 2545 |
| Domaino time-split | sequence | 2 | 861 | 0.562 ± 0.035 | 0.602 ± 0.031 | 0.607 ± 0.011 | 0.273 ± 0.027 | 0.441 ± 0.014 | 2070 ± 308 | 2545 |
| One domain per chain | none | 1 | 861 | 0.248 | 0.306 | 0.436 | 0.014 | 0.163 | 861 | 2545 |

## continuous
| Method | Input | Runs | Chains | IoU | IoU (length-weighted) | NDO | Domains correct | Domain count exact | Domains predicted | Domains true |
|---|---|---|---|---|---|---|---|---|---|---|
| Chainsaw | structure | 1 | 13264 | 0.722 | 0.725 | 0.681 | 0.493 | 0.634 | 21772 | 17105 |
| Chainsaw (no post-processing) | structure | 1 | 13264 | 0.808 | 0.810 | 0.759 | 0.603 | 0.603 | 23764 | 17105 |
| Merizo | structure | 1 | 13149 | 0.720 | 0.721 | 0.670 | 0.444 | 0.460 | 25884 | 16953 |
| UniDoc | structure | 1 | 11771 | 0.792 | 0.793 | 0.768 | 0.566 | 0.560 | 23636 | 15278 |
| UniDoc (Merizo-trimmed, as TED) | structure | 1 | 11394 | 0.768 | 0.769 | 0.744 | 0.534 | 0.596 | 22023 | 14833 |
| AFragmenter | structure | 1 | 10240 | 0.735 | 0.741 | 0.693 | 0.452 | 0.307 | 26812 | 13243 |
| DeepDom | sequence | 1 | 13688 | 0.778 | 0.788 | 0.786 | 0.520 | 0.662 | 20399 | 17635 |
| DCTdomain | sequence | 1 | 13688 | 0.729 | 0.726 | 0.666 | 0.480 | 0.379 | 38242 | 17635 |
| Domaino T4.6 | sequence | 1 | 13688 | 0.831 | 0.834 | 0.819 | 0.645 | 0.702 | 21695 | 17635 |
| Domaino time-split | sequence | 2 | 13688 | 0.835 ± 0.003 | 0.841 ± 0.001 | 0.832 ± 0.003 | 0.655 ± 0.008 | 0.742 ± 0.010 | 20145 ± 723 | 17635 |
| One domain per chain | none | 1 | 13688 | 0.745 | 0.762 | 0.823 | 0.483 | 0.784 | 13688 | 17635 |
