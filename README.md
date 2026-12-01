# M1 - Baseline cross-modal retrieval (Kelompok T04 "Pasti Lulus")

Mata kuliah IF25-40304 Pembelajaran Mesin Multimodal. Baseline pencarian
gambar-teks pada SEA-VL Indonesian subset, encoder **beku**, berjalan di **CPU**.

## Isi
- `m1_baseline.py` - pipeline end-to-end M1 (baca CSV -> embed -> cosine -> peringkat -> metrik)
- `m2_prompt_ensemble.py` - eksperimen M2 prompt ensemble + terjemahan ID->EN (fusi)
- `m3_hard_cases.py` - uji kasus sulit M3 (negasi, atribut, relasi, penanda budaya) & perbandingan objek tunggal
- `requirements.txt` & `requirements_m2.txt` - paket Python
- `outputs/`, `outputs_m2/`, `outputs_m3/` - hasil eksperimen M1, M2, dan M3
- `cache/`   - embedding .npy (dipakai ulang di M2 & M3)

## Model (frozen, multilingual)
- Gambar: `clip-ViT-B-32`
- Teks ID & EN: `clip-ViT-B-32-multilingual-v1` (satu ruang embedding dengan gambar)

## Cara menjalankan
```bash
pip install -r requirements.txt

# 1) cek dulu kolom & path gambar terdeteksi benar:
python m1_baseline.py --data_dir "PATH/ke/bundle-mahasiswa" --inspect

# 2) jalankan M1 penuh (encoding di-cache; run kedua jauh lebih cepat):
python m1_baseline.py --data_dir "bundle-mahasiswa" --seed 0

# 3) jalankan M2 (prompt ensemble + terjemahan ID->EN):
pip install -r requirements_m2.txt
python m2_prompt_ensemble.py --data_dir "bundle-mahasiswa" --cache_dir cache --seed 0

# 4) jalankan M3 (uji kasus sulit dengan sistem terbaik M2):
python m3_hard_cases.py --data_dir "bundle-mahasiswa" --cache_dir cache --out_dir outputs_m3 --seed 0
```
`--data_dir` menunjuk folder berisi `train.csv`, `val.csv`, dan `images/`.

Jika deteksi kolom salah, buka `m1_baseline.py`, isi dict `COL` di bagian atas
sesuai nama kolom yang benar (lihat keluaran `--inspect`), lalu jalankan lagi.

## Keluaran
- `outputs/metrics_val.csv` & `metrics_val.md` - Recall@1/5/10 + mAP@10, 4 arah, + language gap
- `outputs/contoh_query_id.md` + `outputs/figures/contoh_*.png` - 10 contoh query ID (dari TRAIN, >=2 gagal)
- `outputs/audit_ringkas.md` - sebaran kategori/lokasi, caption identik train-val
- `outputs/run_meta.json` - seed, model, perangkat, waktu jalan, versi

## Catatan metodologi
- Angka metrik **hanya** dari `val.csv`. Contoh ditampilkan dari `train.csv`
  untuk menghindari leakage ke val (sesuai instruksi).
- Satu pasangan benar per query: `AP@K = 1/peringkat` bila peringkat <= K, selain itu 0.
- Language gap = R@1(EN) - R@1(ID) pada arah yang sama.

## Atribusi data & lisensi
Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan
dari SEACrowd/sea-vl_crowdsourcing, lisensi **CC BY-SA 4.0**
(https://creativecommons.org/licenses/by-sa/4.0/). Sitasi: Cahyawijaya et al. (2025),
"Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural
Vision-Language Dataset for Southeast Asia", ACL.
Setiap artefak turunan dari dataset yang dibagikan memakai lisensi yang sama (**CC BY-SA 4.0**).

---

## M3 - Uji kasus sulit, etika, dan atribusi

Kode: `m3_hard_cases.py` (dan versi alternatif `m3_hard_cases_ahmat.py`). Menguji sistem terbaik M2 (Varian B: prompt ensemble
templat-2 + terjemahan ID→EN, fusi) pada lima kasus sulit (negasi, atribut,
relasi, penanda budaya). Untuk tiap gambar dibandingkan query BENAR vs PENGECOH
yang kata-katanya hampir sama; dilaporkan softmax tiap kandidat, ablation tanpa
terjemahan, dan cosine(query benar, pengecoh). Hasil di `outputs_m3/`.

```bash
pip install -r requirements.txt -r requirements_m2.txt   # butuh sentencepiece, sacremoses
python m3_hard_cases.py --data_dir bundle-mahasiswa --out_dir outputs_m3
```

Laporan: `Tugas_minggu_3/m3_laporan_kelompok_04.pdf` (memuat pernyataan etika).

### Atribusi
Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan
dari SEACrowd/sea-vlcrowdsourcing, lisensi **CC BY-SA 4.0**
(creativecommons.org/licenses/by-sa/4.0). Sitasi: Cahyawijaya et al. (2025),
"Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural
Vision-Language Dataset for Southeast Asia", ACL. Kode dan hasil turunan M3
memakai lisensi yang sama (CC BY-SA 4.0).


---

## M4 - Protokol evaluasi, random vs grouped split, audit leakage, dan prediksi test privat

Kode reproduksi final: `m4_protocol_eval.py`. Memakai model terbaik M2 yang dibekukan
(`clip-ViT-B-32` + `clip-ViT-B-32-multilingual-v1` + prompt ensemble Varian B + terjemahan
ID→EN `Helsinki-NLP/opus-mt-id-en`, fusi L2-sum, 0 parameter dilatih, CPU, deterministik).

```bash
# 1) Jalankan evaluasi protokol M4, random vs grouped split, audit leakage, dan dry-run format LMS:
python m4_protocol_eval.py --data_dir bundle-mahasiswa --cache_dir cache --out_dir outputs_m4 --seed 0 --offline

# 2) Jalankan prediksi test set privat (saat berkas query & galeri test dirilis Dosen di LMS):
python m4_protocol_eval.py --predict_test \
  --test_queries path/ke/test_queries.csv \
  --test_gallery path/ke/test_gallery.csv \
  --test_img_dir path/ke/test_images \
  --out_csv Tugas-M4/hasil_test_kelompok_04.csv \
  --top_k 10 --seed 0 --offline
```

### Keluaran M4
- `outputs_m4/ringkasan_m4.md` & `run_meta_m4.json` - ringkasan lengkap hasil M4 & metadata eksekusi
- `outputs_m4/random_vs_grouped.csv` & `grouped_fold_details.csv` - perbandingan random split (5 seed) vs grouped split by `category` (5 fold, N=273)
- `outputs_m4/val_per_category.csv` - evaluasi per-kategori & penanganan kelas jarang (micro vs macro, flag `n < 15`)
- `outputs_m4/leakage_audit.json`, `leakage_near_dup_images.csv`, `leakage_exact_captions.csv`, `leakage_near_dup_captions.csv` - bukti audit leakage akhir
- `outputs_m4/dryrun_prediksi_val_format_lms.csv` - verifikasi format pengajuan LMS (`arah,query_id,rank,hasil_id`)
- `Tugas-M4/m4_protokol_kelompok_04.docx` & `Tugas-M4/m4_protokol_kelompok_04.pdf` - dokumen protokol M4 siap kumpul (tinggal melengkapi nama & NIM anggota di Tabel 3)
