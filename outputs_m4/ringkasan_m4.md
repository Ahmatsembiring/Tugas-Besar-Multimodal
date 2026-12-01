# Ringkasan Hasil Eksperimen & Audit M4 (Kelompok 04 - Pasti Lulus)

## 1. Perbandingan Random Split vs Grouped Split (by `category`, N=273)

| Model & Arah | Skema split | R@1 | R@5 | R@10 | mAP@10 |
|---|---|---|---|---|---|
| Frozen M2 Terbaik (ID->G, N=273) | Random split (5 seed) | 0.2234 ± 0.0406 | 0.4571 ± 0.0302 | 0.5766 ± 0.0448 | 0.3240 ± 0.0371 |
| Frozen M2 Terbaik (ID->G, N=273) | Grouped split (category, 5 fold) | 0.1858 ± 0.0807 | 0.3678 ± 0.1393 | 0.4781 ± 0.1663 | 0.2652 ± 0.1067 |
| Frozen M2 Terbaik (ID->G, N=273) | Selisih (Grouped - Random) | -0.0377 | -0.0894 | -0.0985 | -0.0588 |
| Frozen M2 Terbaik (G->ID, N=273) | Random split (5 seed) | 0.2696 ± 0.0288 | 0.4894 ± 0.0441 | 0.5978 ± 0.0463 | 0.3631 ± 0.0332 |
| Frozen M2 Terbaik (G->ID, N=273) | Grouped split (category, 5 fold) | 0.2167 ± 0.0957 | 0.4086 ± 0.1523 | 0.5064 ± 0.1740 | 0.2990 ± 0.1195 |
| Frozen M2 Terbaik (G->ID, N=273) | Selisih (Grouped - Random) | -0.0529 | -0.0807 | -0.0914 | -0.0641 |
| Probe Ridge terlatih (ID->G, N=273) | Random split (5 seed) | 0.0381 ± 0.0085 | 0.1495 ± 0.0130 | 0.2535 ± 0.0226 | 0.0878 ± 0.0077 |
| Probe Ridge terlatih (ID->G, N=273) | Grouped split (category, 5 fold) | 0.0186 ± 0.0072 | 0.0790 ± 0.0213 | 0.1292 ± 0.0377 | 0.0454 ± 0.0138 |
| Probe Ridge terlatih (ID->G, N=273) | Selisih (Grouped - Random) | -0.0195 | -0.0705 | -0.1242 | -0.0424 |

### Rincian 5 Fold Grouped Split

| fold | categories | n_fold | ID->G R@1 (N=273) | ID->G R@5 (N=273) | ID->G R@10 (N=273) | ID->G mAP@10 (N=273) | ID->G R@1 (full) | ID->G mAP@10 (full) |
|---|---|---|---|---|---|---|---|---|
| 1 | kuliner | 898 | 0.1033 | 0.2491 | 0.3253 | 0.1624 | 0.0423 | 0.0823 |
| 2 | lain-lain | 446 | 0.244 | 0.4344 | 0.5729 | 0.3311 | 0.2063 | 0.2824 |
| 3 | tarian | 275 | 0.0923 | 0.1832 | 0.2549 | 0.1337 | 0.0909 | 0.1322 |
| 4 | arsitektur/bangunan, flora/fauna, alat musik | 273 | 0.1868 | 0.3956 | 0.5275 | 0.2771 | 0.1868 | 0.2771 |
| 5 | wayang/seni, tempat/alam, pakaian/tekstil, transportasi, upacara/ritual | 455 | 0.3026 | 0.5766 | 0.7099 | 0.4219 | 0.233 | 0.3463 |

## 2. Evaluasi Val Resmi (N=275) & Per-Kategori (Kelas Jarang)

- **Micro ID->G**: R@1=0.2545, R@5=0.4436, R@10=0.5818, mAP@10=0.3432
- **Macro ID->G (10 kategori di val)**: R@1=0.4019, R@5=0.5872, R@10=0.7456, mAP@10=0.4926
- **Micro G->ID**: R@1=0.2764, R@5=0.4982, R@10=0.6364, mAP@10=0.3776

| category | n_val | status_kelas | ID->G R@1 | ID->G R@5 | ID->G R@10 | ID->G mAP@10 | G->ID R@1 | G->ID mAP@10 |
|---|---|---|---|---|---|---|---|---|
| kuliner | 106 | Cukup | 0.1415 | 0.283 | 0.4434 | 0.2087 | 0.2075 | 0.2966 |
| lain-lain | 52 | Cukup | 0.25 | 0.4808 | 0.5577 | 0.3573 | 0.25 | 0.307 |
| tarian | 32 | Cukup | 0.1875 | 0.4688 | 0.6562 | 0.3148 | 0.1875 | 0.2984 |
| arsitektur/bangunan | 24 | Cukup | 0.2917 | 0.4167 | 0.5833 | 0.3705 | 0.2083 | 0.3897 |
| wayang/seni | 18 | Cukup | 0.6111 | 0.6667 | 0.6667 | 0.6389 | 0.6111 | 0.6747 |
| tempat/alam | 17 | Cukup | 0.4118 | 0.7647 | 0.8824 | 0.5511 | 0.3529 | 0.5294 |
| pakaian/tekstil | 12 | Jarang (n<15) | 0.25 | 0.4167 | 0.6667 | 0.3281 | 0.4167 | 0.625 |
| flora/fauna | 8 | Jarang (n<15) | 0.375 | 0.875 | 1.0 | 0.6012 | 0.5 | 0.5868 |
| transportasi | 4 | Jarang (n<15) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| upacara/ritual | 2 | Jarang (n<15) | 0.5 | 0.5 | 1.0 | 0.5556 | 0.0 | 0.1 |
| alat musik | 0 | Absen di val (n_train=4) | nan | nan | nan | nan | nan | nan |

## 3. Audit Leakage Akhir (Train vs Val)

- `train_rows`: **2072**
- `val_rows`: **275**
- `image_id_overlap`: **0**
- `exact_md5_overlap_train_val`: **0**
- `exact_md5_dup_within_train`: **0**
- `exact_md5_dup_within_val`: **0**
- `dhash_hamming_le_6_train_val`: **1**
- `img_cos_ge_098`: **0**
- `img_cos_ge_095`: **6**
- `img_cos_ge_092`: **13**
- `img_cos_ge_090`: **23**
- `exact_caption_id_unique`: **10**
- `exact_caption_id_val_rows`: **11**
- `exact_caption_en_unique`: **10**
- `exact_caption_en_val_rows`: **11**
- `txt_cos_ge_099`: **16**
- `txt_cos_ge_098`: **26**
- `txt_cos_ge_095`: **114**
