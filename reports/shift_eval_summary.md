# Domain-shift evaluation

Protocol: clean MVTec test vs L1 (lighting/contrast) vs L2 (blur+rotation+stronger photometric).

| Product | Split | Accuracy | F1 | Review rate | N |
|---|---|---:|---:|---:|---:|
| bottle | clean | 0.967 | 0.983 | 0.167 | 30 |
| bottle | L1 | 0.933 | 0.966 | 0.200 | 30 |
| bottle | L2 | 0.933 | 0.966 | 0.100 | 30 |
| cable | clean | 0.600 | 0.750 | 0.367 | 30 |
| cable | L1 | 0.633 | 0.776 | 0.300 | 30 |
| cable | L2 | 0.700 | 0.824 | 0.433 | 30 |
| metal_nut | clean | 0.900 | 0.947 | 0.167 | 30 |
| metal_nut | L1 | 0.967 | 0.983 | 0.133 | 30 |
| metal_nut | L2 | 1.000 | 1.000 | 0.133 | 30 |
| pill | clean | 0.933 | 0.966 | 0.133 | 30 |
| pill | L1 | 0.900 | 0.947 | 0.067 | 30 |
| pill | L2 | 1.000 | 1.000 | 0.100 | 30 |
| capsule | clean | 0.767 | 0.868 | 0.533 | 30 |
| capsule | L1 | 0.933 | 0.966 | 0.300 | 30 |
| capsule | L2 | 0.967 | 0.983 | 0.100 | 30 |
| carpet | clean | 0.967 | 0.983 | 0.167 | 30 |
| carpet | L1 | 1.000 | 1.000 | 0.133 | 30 |
| carpet | L2 | 1.000 | 1.000 | 0.067 | 30 |
| grid | clean | 0.933 | 0.966 | 0.333 | 30 |
| grid | L1 | 0.967 | 0.983 | 0.167 | 30 |
| grid | L2 | 0.967 | 0.983 | 0.133 | 30 |
| hazelnut | clean | 1.000 | 1.000 | 0.133 | 30 |
| hazelnut | L1 | 0.967 | 0.983 | 0.133 | 30 |
| hazelnut | L2 | 0.967 | 0.983 | 0.200 | 30 |
| leather | clean | 0.933 | 0.966 | 0.233 | 30 |
| leather | L1 | 0.900 | 0.947 | 0.367 | 30 |
| leather | L2 | 0.900 | 0.947 | 0.333 | 30 |
| screw | clean | 0.967 | 0.000 | 0.133 | 30 |
| screw | L1 | 0.833 | 0.000 | 0.267 | 30 |
| screw | L2 | 0.267 | 0.000 | 0.467 | 30 |
| tile | clean | 0.900 | 0.947 | 0.167 | 30 |
| tile | L1 | 0.967 | 0.983 | 0.133 | 30 |
| tile | L2 | 0.867 | 0.929 | 0.133 | 30 |
| toothbrush | clean | 0.700 | 0.824 | 0.367 | 30 |
| toothbrush | L1 | 0.867 | 0.929 | 0.333 | 30 |
| toothbrush | L2 | 0.933 | 0.966 | 0.367 | 30 |
| transistor | clean | 0.967 | 0.983 | 0.200 | 30 |
| transistor | L1 | 1.000 | 1.000 | 0.133 | 30 |
| transistor | L2 | 1.000 | 1.000 | 0.000 | 30 |
| wood | clean | 0.900 | 0.919 | 0.267 | 30 |
| wood | L1 | 0.900 | 0.919 | 0.200 | 30 |
| wood | L2 | 0.900 | 0.914 | 0.067 | 30 |
| zipper | clean | 0.933 | 0.966 | 0.300 | 30 |
| zipper | L1 | 0.933 | 0.966 | 0.200 | 30 |
| zipper | L2 | 1.000 | 1.000 | 0.300 | 30 |

## Macro average accuracy

| Split | Mean accuracy |
|---|---:|
| clean | 0.891 |
| L1 | 0.913 |
| L2 | 0.893 |

## How to read this

- **Accuracy drop** from clean → L1 → L2 is the generalization gap.
- **Review rate** rising under shift means the confidence layer is catching uncertain cases.
