# M2 (b) prompt ensemble - perbandingan VAL (seed 0, N=275)

Baris pertama = baseline M1. Arah EN tidak diubah (langit-langit). gap kecil = language gap menyempit.

| Konfigurasi | G->ID R@1 | G->ID R@5 | G->ID R@10 | G->ID mAP@10 | G->EN R@1 | G->EN R@5 | G->EN R@10 | G->EN mAP@10 | ID->G R@1 | ID->G R@5 | ID->G R@10 | ID->G mAP@10 | EN->G R@1 | EN->G R@5 | EN->G R@10 | EN->G mAP@10 | gap R@1 (EN-ID, teks->G) | gap R@1 (EN-ID, G->teks) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline M1 (caption apa adanya) | 0.2145 | 0.3782 | 0.5055 | 0.2932 | 0.3018 | 0.5455 | 0.6982 | 0.4121 | 0.1964 | 0.4145 | 0.5055 | 0.2834 | 0.2836 | 0.5382 | 0.6364 | 0.3866 | 0.0873 | 0.0873 |
| Varian A: ensemble templat-1 | 0.2145 | 0.4036 | 0.5164 | 0.3021 | 0.3018 | 0.5455 | 0.6982 | 0.4121 | 0.1964 | 0.4 | 0.52 | 0.2866 | 0.2836 | 0.5382 | 0.6364 | 0.3866 | 0.0873 | 0.0873 |
| Varian B: ensemble templat-2 | 0.2291 | 0.4473 | 0.5636 | 0.3241 | 0.3018 | 0.5455 | 0.6982 | 0.4121 | 0.1964 | 0.3964 | 0.4982 | 0.2807 | 0.2836 | 0.5382 | 0.6364 | 0.3866 | 0.0873 | 0.0727 |
| Varian B + terjemahan (fusi) | 0.2764 | 0.4982 | 0.6364 | 0.3776 | 0.3018 | 0.5455 | 0.6982 | 0.4121 | 0.2545 | 0.4436 | 0.5818 | 0.3432 | 0.2836 | 0.5382 | 0.6364 | 0.3866 | 0.0291 | 0.0255 |

Gap baseline (teks->G) = 0.0873. Bandingkan kolom gap tiap varian terhadap ini.
