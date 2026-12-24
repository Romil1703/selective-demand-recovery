# Results (5 samples, 4,992 store-product pairs in total)

Averages over samples. One-day shelf life unless stated.

## lightgbm

Thresholds chosen on validation: 15%, 15%, 15%, 10%, 20%

| Measure | Uncorrected | Full recovery | Selective |
|---|---|---|---|
| Pairs corrected | 0.0% | 100.0% | 73.4% |
| WAPE | 34.9% | 33.8% | 34.0% |
| Bias | -3.7% | 4.5% | 3.1% |
| Test fill rate | 93.6% | 93.8% | 93.4% |
| Waste rate | 33.0% | 31.0% | 30.5% |
| Waste rate, 3-day life | 1.8% | 1.7% | 1.7% |
| Waste rate, 7-day life | 0.1% | 0.1% | 0.1% |

Leftover stock (negative = less waste), with the range over samples:

| Comparison | Full vs uncorrected | Selective vs uncorrected | Selective vs full |
|---|---|---|---|
| Buffers tuned on validation | -8.3% (-10.5 to -2.6) | -10.7% (-12.8 to -7.8) | -2.6% (-5.4 to -0.7) |
| Test fill rate fixed at 93.0% | -11.2% (-12.5 to -9.3) | -9.5% (-11.4 to -7.9) | +1.9% (+0.2 to +4.3) |
| Test fill rate fixed at 93.5% | -11.1% (-12.4 to -9.2) | -9.4% (-11.3 to -7.7) | +1.9% (+0.1 to +4.2) |
| Test fill rate fixed at 95.0% | -10.4% (-12.1 to -8.5) | -9.0% (-10.4 to -7.5) | +1.6% (-0.1 to +4.0) |

## seasonal_naive

Thresholds chosen on validation: 10%, 10%, 10%, 15%, 15%

| Measure | Uncorrected | Full recovery | Selective |
|---|---|---|---|
| Pairs corrected | 0.0% | 100.0% | 87.3% |
| WAPE | 44.4% | 42.8% | 43.0% |
| Bias | -3.2% | 3.9% | 3.1% |
| Test fill rate | 94.0% | 93.9% | 93.6% |
| Waste rate | 42.3% | 39.0% | 38.9% |
| Waste rate, 3-day life | 3.4% | 3.0% | 3.1% |
| Waste rate, 7-day life | 0.2% | 0.2% | 0.2% |

Leftover stock (negative = less waste), with the range over samples:

| Comparison | Full vs uncorrected | Selective vs uncorrected | Selective vs full |
|---|---|---|---|
| Buffers tuned on validation | -12.9% (-15.0 to -9.0) | -13.7% (-15.3 to -10.6) | -0.9% (-1.8 to -0.3) |
| Test fill rate fixed at 93.0% | -11.6% (-13.5 to -10.0) | -10.0% (-11.8 to -8.5) | +1.8% (+0.5 to +3.3) |
| Test fill rate fixed at 93.5% | -11.5% (-13.6 to -9.9) | -9.9% (-11.7 to -8.3) | +1.8% (+0.4 to +3.3) |
| Test fill rate fixed at 95.0% | -11.4% (-13.7 to -9.9) | -9.9% (-11.6 to -8.0) | +1.6% (+0.4 to +3.2) |

## Masking test

Block-level WAPE 54.3%, bias -38.8%.
