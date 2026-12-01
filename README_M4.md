# M4 - Protokol evaluasi (Kelompok T04 "Pasti Lulus")

Isi folder ini adalah DRAF. Angka laporan baru ada setelah skrip dijalankan pada data asli.

## Urutan kerja
1. Letakkan `m4_split_eval.py` di folder yang sama dengan `m3_hard_cases.py`, `bundle-mahasiswa/`, dan `cache/` (M1).
2. Cek kolom dan kategori dulu (tanpa model, beberapa detik):
   `python m4_split_eval.py --inspect --data_dir "bundle-mahasiswa"`
   - Pastikan kolom caption terdeteksi benar (jika tidak: `--caption_col NAMA`).
   - Bandingkan sebaran kategori dengan audit M1 (kuliner 38,3%, upacara 0,9%, alat musik 0,2%).
     Jika berbeda, pakai kolom kategori hasil audit: `--group_col NAMA_KOLOM`.
3. Jalankan penuh (CPU, beberapa menit; terjemahan caption paling lama):
   `python m4_split_eval.py --data_dir "bundle-mahasiswa" --cache_dir cache --out_dir outputs_m4`
4. Salin angka dari `outputs_m4/` ke tabel di protokol (cari sorotan kuning di DOCX).
5. Jalankan `--selftest` hanya untuk menguji logika. Angkanya SINTETIS dan tidak boleh masuk laporan.

## Keluaran
- `ringkasan_split.csv`: random vs grouped (micro, macro) dan selisihnya -> tabel Bagian 3
- `per_kategori_grouped.csv`: R@1 dan n per kategori
- `hasil_per_lipatan.csv`: semua lipatan (sistem terpilih, optimisme, regret, near-duplicate)
- `leakage_train_val.csv`: caption identik/mirip, gambar mirip, md5 -> Bagian 4
- `run_meta_m4.json`: konfigurasi untuk reproduksi

## Hal yang harus diputuskan kelompok
- K untuk mAP@K (default 10): samakan dengan M1.
- Ambang leakage (caption 0,95; gambar 0,98) adalah pilihan kami; laporkan ambangnya.
- Skrip ini TIDAK membuat berkas pengajuan test. Format kolom dan query uji berasal dari Dosen Pengampu.
  Satu kali pengajuan: jangan mengirim sebelum format LMS dicocokkan.

## Atribusi dan lisensi
Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan dari
SEACrowd/sea-vl_crowdsourcing, lisensi CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
Sitasi: Cahyawijaya et al. (2025), "Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural
Vision-Language Dataset for Southeast Asia", ACL.
Perubahan oleh kami: subset Indonesia dibagi train/val; pool dibagi ulang (random dan grouped); embedding dan
skor dihitung ulang. Artefak turunan dibagikan dengan CC BY-SA 4.0.
