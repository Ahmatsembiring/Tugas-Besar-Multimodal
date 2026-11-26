# M3 - Uji kasus sulit (Kelompok T04)

Softmax atas cosine similarity, suhu tau=0.05. Argmax (kolom **lolos**) tidak bergantung pada tau; skor mentah (sim) dilaporkan agar transparan.

## Tabel 1. Hasil utama - sistem TERBAIK M2 (Varian B + terjemahan)

| image_id | case_type | query_benar | query_pengecoh | sim_benar | sim_pengecoh | margin | P_benar | P_pengecoh | lolos |
|---|---|---|---|---|---|---|---|---|---|
| svl_140083990 | negasi | nasi padang dengan perkedel kentang | nasi padang tanpa perkedel kentang | 0.27 | 0.2719 | -0.0019 | 0.4905 | 0.5095 | False |
| svl_144424965 | atribut | tari topeng betawi dengan topeng berwarna merah | tari topeng betawi dengan topeng berwarna biru | 0.258 | 0.2213 | 0.0366 | 0.6754 | 0.3246 | True |
| svl_140084397 | relasi | penari gambyong berfoto di depan candi borobudur | penari gambyong berfoto di belakang candi borobudur | 0.3201 | 0.3264 | -0.0063 | 0.4686 | 0.5314 | False |
| svl_140084452 | penanda budaya | sate ayam khas madura dengan lontong dan bumbu kacang | sate ayam khas ponorogo dengan lontong dan bumbu kacang | 0.2685 | 0.277 | -0.0085 | 0.4575 | 0.5425 | False |
| svl_140084508 | relasi | dua orang berfoto di depan kawah putih | dua orang berfoto di belakang kawah putih | 0.2932 | 0.2808 | 0.0124 | 0.5615 | 0.4385 | True |

## Tabel 2. Ablation - Varian B tanpa terjemahan

| image_id | case_type | query_benar | query_pengecoh | sim_benar | sim_pengecoh | margin | P_benar | P_pengecoh | lolos |
|---|---|---|---|---|---|---|---|---|---|
| svl_140083990 | negasi | nasi padang dengan perkedel kentang | nasi padang tanpa perkedel kentang | 0.2655 | 0.2733 | -0.0078 | 0.4609 | 0.5391 | False |
| svl_144424965 | atribut | tari topeng betawi dengan topeng berwarna merah | tari topeng betawi dengan topeng berwarna biru | 0.2468 | 0.2103 | 0.0365 | 0.6748 | 0.3252 | True |
| svl_140084397 | relasi | penari gambyong berfoto di depan candi borobudur | penari gambyong berfoto di belakang candi borobudur | 0.3137 | 0.3183 | -0.0046 | 0.4773 | 0.5227 | False |
| svl_140084452 | penanda budaya | sate ayam khas madura dengan lontong dan bumbu kacang | sate ayam khas ponorogo dengan lontong dan bumbu kacang | 0.2842 | 0.2882 | -0.0039 | 0.4803 | 0.5197 | False |
| svl_140084508 | relasi | dua orang berfoto di depan kawah putih | dua orang berfoto di belakang kawah putih | 0.2699 | 0.2743 | -0.0044 | 0.4779 | 0.5221 | False |

## Tabel 3. Perbandingan & keterpisahan embedding kandidat

`qcos_benar_pengecoh` = cosine antara embedding query benar dan pengecoh. Mendekati 1.0 berarti encoder nyaris tidak membedakan kedua makna (kegagalan representasi).

| image_id | case_type | margin_best | lolos_best | qcos_best | margin_ens | lolos_ens | qcos_ens |
|---|---|---|---|---|---|---|---|
| svl_140083990 | negasi | -0.0019 | False | 0.9763 | -0.0078 | False | 0.9841 |
| svl_144424965 | atribut | 0.0366 | True | 0.865 | 0.0365 | True | 0.8729 |
| svl_140084397 | relasi | -0.0063 | False | 0.9869 | -0.0046 | False | 0.9829 |
| svl_140084452 | penanda budaya | -0.0085 | False | 0.9723 | -0.0039 | False | 0.979 |
| svl_140084508 | relasi | 0.0124 | True | 0.9873 | -0.0044 | False | 0.9917 |

## Tabel 4. Ringkasan per jenis kasus

| konfigurasi | case_type | n | lolos | margin_mean | qcos_mean | akurasi |
|---|---|---|---|---|---|---|
| best | atribut | 1 | 1 | 0.0366 | 0.865 | 1.0 |
| best | negasi | 1 | 0 | -0.0019 | 0.9763 | 0.0 |
| best | penanda budaya | 1 | 0 | -0.0085 | 0.9723 | 0.0 |
| best | relasi | 2 | 1 | 0.0030499999999999998 | 0.9871 | 0.5 |
| ensemble | atribut | 1 | 1 | 0.0365 | 0.8729 | 1.0 |
| ensemble | negasi | 1 | 0 | -0.0078 | 0.9841 | 0.0 |
| ensemble | penanda budaya | 1 | 0 | -0.0039 | 0.979 | 0.0 |
| ensemble | relasi | 2 | 0 | -0.0045000000000000005 | 0.9873000000000001 | 0.0 |

## Tabel 5. Total

| konfigurasi | n | lolos | margin_mean | akurasi |
|---|---|---|---|---|
| best | 5 | 2 | 0.0064600000000000005 | 0.4 |
| ensemble | 5 | 1 | 0.0031599999999999987 | 0.2 |

## Tabel 6. Analisis objek-tunggal vs relasi (gist)

`gist_menang=True`: sistem lebih memilih deskripsi objek-tunggal generik daripada deskripsi benar yang memuat relasi/atribut.

| konfigurasi | image_id | case_type | query_objek_tunggal | sim_benar | sim_objek | P3_benar | P3_objek | gist_menang |
|---|---|---|---|---|---|---|---|---|
| best | svl_140083990 | negasi | nasi padang | 0.27 | 0.2663 | 0.3371 | 0.3127 | False |
| ensemble | svl_140083990 | negasi | nasi padang | 0.2655 | 0.2647 | 0.3171 | 0.3121 | False |
| best | svl_144424965 | atribut | tari topeng | 0.258 | 0.2441 | 0.4466 | 0.3388 | False |
| ensemble | svl_144424965 | atribut | tari topeng | 0.2468 | 0.2499 | 0.3926 | 0.4181 | True |
| best | svl_140084397 | relasi | penari gambyong | 0.3201 | 0.2738 | 0.3952 | 0.1567 | False |
| ensemble | svl_140084397 | relasi | penari gambyong | 0.3137 | 0.3114 | 0.3278 | 0.3131 | False |
| best | svl_140084452 | penanda budaya | sate ayam | 0.2685 | 0.255 | 0.3392 | 0.2587 | False |
| ensemble | svl_140084452 | penanda budaya | sate ayam | 0.2842 | 0.2575 | 0.3749 | 0.2196 | False |
| best | svl_140084508 | relasi | kawah putih | 0.2932 | 0.2551 | 0.4449 | 0.2076 | False |
| ensemble | svl_140084508 | relasi | kawah putih | 0.2699 | 0.2499 | 0.362 | 0.2424 | False |
