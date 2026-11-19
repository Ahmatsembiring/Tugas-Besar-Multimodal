# Ablation (A = prompt ensemble, B = terjemahan) pada ID->G R@1

| Konfigurasi | R@1 (ID->G) | Selisih vs baseline |
|---|---|---|
| baseline (A off, B off) | 0.1964 | 0.0 |
| A on (ensemble templat-1), B off | 0.1964 | 0.0 |
| A off, B on (terjemahan saja) | 0.2364 | 0.04 |
| A on + B on (fusi) | 0.2509 | 0.0545 |
