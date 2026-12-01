# Hasil Uji Kasus Sulit M3 (Model Terbaik M2: Varian B + Terjemahan, logit_scale=100.0, seed=0)

## Rancangan 5 Gambar Uji

| # | Gambar (image_id) | Jenis kasus | Query A | Query B |
|---|---|---|---|---|
| 1 | svl_140083990 | Negasi | nasi padang dengan perkedel kentang | nasi padang tanpa perkedel kentang |
| 2 | svl_140084661 | Atribut | tiga penari gambyong berkostum kuning sedang duduk | tiga penari gambyong berkostum biru sedang duduk |
| 3 | svl_141004074 | Relasi (spasial) | dua penari membawa pedang di tangan kanan dan tameng di tangan kiri | dua penari membawa tameng di tangan kanan dan pedang di tangan kiri |
| 4 | svl_140084416 | Relasi (pengikatan atribut-aksi) | penari berbaju merah berdiri di belakang stupa dan penari berbaju biru duduk di rumput | penari berbaju biru berdiri di belakang stupa dan penari berbaju merah duduk di rumput |
| 5 | svl_140084373 | Penanda budaya | kemeja batik khas Jawa dengan motif parang | kemeja batik khas Cirebon dengan motif mega mendung |

## Hasil Probabilitas Softmax (10 Baris)

| # | Query | P(kandidat benar) | P(pengecoh) | Lolos? |
|---|---|---|---|---|
| 1 | [Negasi] nasi padang dengan perkedel kentang (vs: nasi padang tanpa perkedel kentang) | 0.4534 | 0.5466 | Tidak |
| 2 | [Atribut] tiga penari gambyong berkostum kuning sedang duduk (vs: tiga penari gambyong berkostum biru sedang duduk) | 0.9927 | 0.0073 | Ya |
| 3 | [Relasi (spasial)] dua penari membawa pedang di tangan kanan dan tameng di tangan kiri (vs: dua penari membawa tameng di tangan kanan dan pedang di tangan kiri) | 0.5678 | 0.4322 | Ya |
| 4 | [Relasi (pengikatan atribut-aksi)] penari berbaju merah berdiri di belakang stupa dan penari berbaju biru duduk di rumput (vs: penari berbaju biru berdiri di belakang stupa dan penari berbaju merah duduk di rumput) | 0.6431 | 0.3569 | Ya |
| 5 | [Penanda budaya] kemeja batik khas Jawa dengan motif parang (vs: kemeja batik khas Cirebon dengan motif mega mendung) | 0.6829 | 0.3171 | Ya |
| 6 | [Objek tunggal #1] nasi padang (vs: soto ayam) | 0.7269 | 0.2731 | Ya |
| 7 | [Objek tunggal #2] penari tradisional Indonesia (vs: candi batu kuno) | 0.9991 | 0.0009 | Ya |
| 8 | [Objek tunggal #3] penari tradisional membawa pedang dan tameng (vs: hidangan kue tradisional) | 0.9991 | 0.0009 | Ya |
| 9 | [Objek tunggal #4] penari di sekitar miniatur stupa candi (vs: perahu kayu di tepi pantai) | 1.0 | 0.0 | Ya |
| 10 | [Objek tunggal #5] kemeja batik (vs: nasi tumpeng) | 0.9899 | 0.0101 | Ya |

## Ringkasan Agregat: Kasus Sulit vs Objek Tunggal

- **Kasus sulit (baris 1-5)**: Lolos **4/5**, rata-rata P(benar) = **0.6680**, rata-rata delta cosine = **+0.0127** (Baseline M1 lolos 3/5).
- **Objek tunggal (baris 6-10)**: Lolos **5/5**, rata-rata P(benar) = **0.9430**, rata-rata delta cosine = **+0.0741** (Baseline M1 lolos 5/5).

## Rincian Audit (Cosine & Terjemahan EN)

| # | Grup | Gambar | Jenis | Kandidat benar | Pengecoh | Terjemahan benar (EN) | Terjemahan pengecoh (EN) | M2 cos_benar | M2 cos_pengecoh | M2 delta_cos | M2 P(benar) | M2 P(pengecoh) | M2 Lolos | M1 P(benar) | M1 Lolos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Kasus sulit | svl_140083990 | Negasi | nasi padang dengan perkedel kentang | nasi padang tanpa perkedel kentang | Field rice with potato perkedel. | Field rice without potato perkedels | 0.2701 | 0.2719 | -0.0019 | 0.4534 | 0.5466 | Tidak | 0.3118 | Tidak |
| 2 | Kasus sulit | svl_140084661 | Atribut | tiga penari gambyong berkostum kuning sedang duduk | tiga penari gambyong berkostum biru sedang duduk | three yellow-suited strippers sitting | three blue-suited strippers sitting | 0.3503 | 0.3012 | 0.0491 | 0.9927 | 0.0073 | Ya | 0.9868 | Ya |
| 3 | Kasus sulit | svl_141004074 | Relasi (spasial) | dua penari membawa pedang di tangan kanan dan tameng di tangan kiri | dua penari membawa tameng di tangan kanan dan pedang di tangan kiri | Two dancers with a sword in their right hand and a shield in their left hand. | Two dancers carrying a shield in their right hand and a sword in their left hand. | 0.309 | 0.3063 | 0.0027 | 0.5678 | 0.4322 | Ya | 0.6171 | Ya |
| 4 | Kasus sulit | svl_140084416 | Relasi (pengikatan atribut-aksi) | penari berbaju merah berdiri di belakang stupa dan penari berbaju biru duduk di rumput | penari berbaju biru berdiri di belakang stupa dan penari berbaju merah duduk di rumput | Red-coated dancer standing behind a stupid and blue-suited dancer sitting on the grass | A blue-dressed dancer standing behind a dumb-ass and a red-dressed dancer sitting on the grass | 0.3301 | 0.3242 | 0.0059 | 0.6431 | 0.3569 | Ya | 0.6563 | Ya |
| 5 | Kasus sulit | svl_140084373 | Penanda budaya | kemeja batik khas Jawa dengan motif parang | kemeja batik khas Cirebon dengan motif mega mendung | Javanese batik shirt with machete motives | Cirebon batik shirt with mega cloudy motives | 0.3291 | 0.3214 | 0.0077 | 0.6829 | 0.3171 | Ya | 0.3165 | Tidak |
| 6 | Objek tunggal | svl_140083990 | Kontrol objek (#1) | nasi padang | soto ayam | Field rice | Soto chicken | 0.2663 | 0.2565 | 0.0098 | 0.7269 | 0.2731 | Ya | 0.7468 | Ya |
| 7 | Objek tunggal | svl_140084661 | Kontrol objek (#2) | penari tradisional Indonesia | candi batu kuno | Indonesian traditional dancers | ancient stone temple | 0.3268 | 0.2567 | 0.0701 | 0.9991 | 0.0009 | Ya | 1.0 | Ya |
| 8 | Objek tunggal | svl_141004074 | Kontrol objek (#3) | penari tradisional membawa pedang dan tameng | hidangan kue tradisional | Traditional dancers carry swords and shields. | Traditional cake dish | 0.3158 | 0.2461 | 0.0697 | 0.9991 | 0.0009 | Ya | 0.9979 | Ya |
| 9 | Objek tunggal | svl_140084416 | Kontrol objek (#4) | penari di sekitar miniatur stupa candi | perahu kayu di tepi pantai | Dancers around miniature stupida temples | Woodboat on the beach. | 0.3275 | 0.1525 | 0.175 | 1.0 | 0.0 | Ya | 1.0 | Ya |
| 10 | Objek tunggal | svl_140084373 | Kontrol objek (#5) | kemeja batik | nasi tumpeng | batik shirt | Tumpan rice | 0.3109 | 0.2651 | 0.0459 | 0.9899 | 0.0101 | Ya | 0.9649 | Ya |
