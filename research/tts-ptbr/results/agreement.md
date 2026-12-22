## Agreement between metrics (Spearman ρ, synthetic clips, n = 270)

| | UTMOS22 | UTMOSv2 | DNSMOS OVRL | DNSMOS SIG | WER NVIDIA | WER Parakeet-pt |
|---|---|---|---|---|---|---|
| UTMOS22 | +1.00 | +0.66 | +0.29 | +0.24 | -0.17 | -0.19 |
| UTMOSv2 | +0.66 | +1.00 | +0.23 | +0.18 | -0.10 | -0.17 |
| DNSMOS OVRL | +0.29 | +0.23 | +1.00 | +0.95 | -0.26 | -0.17 |
| DNSMOS SIG | +0.24 | +0.18 | +0.95 | +1.00 | -0.30 | -0.19 |
| WER NVIDIA | -0.17 | -0.10 | -0.26 | -0.30 | +1.00 | +0.50 |
| WER Parakeet-pt | -0.19 | -0.17 | -0.17 | -0.19 | +0.50 | +1.00 |

## Engine ranking by each estimator (1 = best; mean over sentences)

| Estimator | natural | maria | pocket | pocket_web | pocket24 | moss |
|---|---|---|---|---|---|---|
| UTMOS22 | 6 (2.29) | 5 (2.63) | 1 (3.66) | 2 (3.65) | 3 (3.51) | 4 (3.10) |
| UTMOSv2 | 5 (2.48) | 6 (1.98) | 1 (3.27) | 2 (3.26) | 3 (3.18) | 4 (2.66) |
| DNSMOS OVRL | 6 (3.02) | 4 (3.13) | 1 (3.22) | 2 (3.21) | 3 (3.21) | 5 (3.12) |
| DNSMOS SIG | 6 (3.27) | 3 (3.46) | 2 (3.47) | 1 (3.48) | 4 (3.46) | 5 (3.39) |

## Recognizer agreement per engine (WER %, NVIDIA vs Parakeet-pt)

| Engine | NVIDIA | Parakeet-pt | Spearman ρ (utterance) |
|---|---|---|---|
| maria | 0.9 | 2.2 | +0.18 |
| pocket | 4.4 | 2.9 | +0.41 |
| pocket_web | 5.4 | 2.2 | +0.13 |
| pocket24 | 22.8 | 4.2 | +0.03 |
| moss | 33.8 | 23.7 | +0.83 |
