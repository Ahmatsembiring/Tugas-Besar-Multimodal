# -*- coding: utf-8 -*-
"""Mengisi template Tugas-M4/protokol-m4.docx dengan hasil nyata dari outputs_m4/
dan mengonversinya menjadi Tugas-M4/m4_protokol_kelompok_04.pdf via LibreOffice.

Atribusi data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id),
CC BY-SA 4.0, Cahyawijaya et al. (2025), ACL.
"""
import json
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")

import docx
import pandas as pd
from docx.shared import Pt
from pypdf import PdfReader

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
OUT_M4 = os.path.join(ROOT, "outputs_m4")
SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"

with open(os.path.join(OUT_M4, "run_meta_m4.json"), "r", encoding="utf-8") as f:
    meta = json.load(f)
leak = meta["leakage_summary"]
df_comp = pd.read_csv(os.path.join(OUT_M4, "random_vs_grouped.csv"))
df_cat = pd.read_csv(os.path.join(OUT_M4, "val_per_category.csv"))


def set_text(p, text):
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r.text = ""
    else:
        p.add_run(text)


def set_cell_text(cell, text, size_pt=9.0, bold=False):
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.font.size = Pt(size_pt)
    run.bold = bold


def fmt_comma(val_str):
    return str(val_str).replace(".", ",")


doc = docx.Document(os.path.join(BASE, "protokol-m4.docx"))
P = doc.paragraphs

# Header & Identitas Kelompok
set_text(P[1], "KELOMPOK 04 · PROTOKOL M4")
doc.tables[1].cell(0, 1).text = "04 · Pasti Lulus"

# 1. Ringkasan (3-5 kalimat)
set_text(
    P[8],
    "Dokumen ini menetapkan protokol evaluasi bebas leakage untuk sistem terbaik M2 yang dibekukan "
    "(CLIP ViT-B/32 + clip-ViT-B-32-multilingual-v1, prompt ensemble Varian B kontekstual Indonesia, "
    "dan fusi terjemahan ID→EN via Helsinki-NLP/opus-mt-id-en; 0 parameter dilatih, berjalan di CPU). "
    "Pada perbandingan terkontrol berukuran galeri N=273 (5 seed/fold) untuk arah utama ID→Gambar, "
    "grouped split menurut kategori menurunkan seluruh metrik dibanding random split: R@1 turun dari "
    "0,2234 ± 0,0406 menjadi 0,1858 ± 0,0807 (selisih −0,0377) dan mAP@10 turun dari 0,3240 menjadi "
    "0,2652 (selisih −0,0588); pada probe Ridge terlatih, penurunan R@1 bahkan lebih dari separuh "
    "(0,0381 ke 0,0186). Audit leakage akhir antara train (2.072) dan val (275) memastikan 0 overlap "
    "image_id dan 0 duplikat MD5 eksak, tetapi menemukan 1 pasangan gambar identik secara perseptual "
    "(dHash=0), 6 pasangan gambar sangat mirip (CLIP cos ≥ 0,95), serta 10 caption ID unik identik "
    "(11 baris val) yang berasal dari seri foto yang sama. Karena model bersifat frozen sejak M2 dan "
    "test set privat tidak pernah disentuh, kebocoran bobot terhindari, namun pemilihan Varian B "
    "sebagai model terbaik M2 sebelumnya melihat metrik val dan kami laporkan secara jujur sebagai "
    "keterbatasan seleksi model.",
)

# 2.1 Pembagian data (Table 4)
set_text(
    P[11],
    "Pembagian data resmi mengikuti paket bundle-mahasiswa (SEA-VL subset Indonesia, total 2.347 "
    "pasangan gambar-teks lokal) ditambah test set privat yang ditahan Dosen Pengampu:",
)
t4 = doc.tables[4]
split_rows = [
    (
        "train",
        "2.072",
        "Split resmi bundle-mahasiswa (train.csv); 11 kategori budaya.",
        "Contoh kualitatif (M1), audit leakage, dan pool perbandingan random vs grouped split (M4); tidak dipakai melatih bobot (model frozen).",
    ),
    (
        "val",
        "275",
        "Split resmi bundle-mahasiswa (val.csv); 10 kategori (alat musik absen).",
        "Evaluasi metrik M1–M2, pemilihan varian terbaik M2, uji kasus sulit M3 (n=5), serta evaluasi per-kategori M4.",
    ),
    (
        "test (privat)",
        "Dipegang Dosen",
        "Dirilis Dosen Pengampu saat pekan evaluasi (tidak pernah dilihat tim).",
        "Satu kali pengajuan prediksi final (hasil_test_kelompok_04.csv) untuk menguji generalisasi dan kejujuran protokol.",
    ),
]
for idx, row_vals in enumerate(split_rows, start=1):
    for c_idx, val in enumerate(row_vals):
        set_cell_text(t4.rows[idx].cells[c_idx], val, size_pt=8.5)

# 2.2 Metrik, jumlah run, dan seed
set_text(
    P[13],
    "Metrik utama yang dipakai pada keempat arah pencarian (ID→Gambar, EN→Gambar, Gambar→ID, Gambar→EN) "
    "adalah Recall@1, Recall@5, Recall@10, dan mAP@10, ditambah language gap = R@1(EN) − R@1(ID) pada "
    "arah yang sama. Untuk setiap query i dengan tepat satu pasangan benar (ground truth), peringkat r_i "
    "dihitung dari urutan menurun kemiripan kosinus embedding ternormalisasi L2; Recall@K adalah proporsi "
    "query dengan r_i ≤ K, sedangkan AP@10 = 1/r_i bila r_i ≤ 10 dan 0 selainnya (mAP@10 = rata-rata AP@10). "
    "Karena seluruh encoder dan terjemahan (num_beams=2) berjalan deterministik di CPU dengan seed=0, "
    "eksekusi pada val resmi (N=275) membutuhkan 1 run deterministik (variansi antar-run = 0,0000). "
    "Untuk mengukur variansi sampling pada perbandingan split M4 (N=273), dijalankan 5 run dengan "
    "seed = {0, 1, 2, 3, 4} (random split) dan 5 fold disjoin berbasis kategori (grouped split), lalu "
    "dilaporkan dalam format rata-rata ± simpangan baku (mean ± std).",
)

# 2.3 Penanganan kelas yang jarang
set_text(
    P[15],
    "Distribusi kategori pada SEA-VL Indonesia sangat timpang: kuliner mendominasi 38,5% val (106/275), "
    "sedangkan empat kategori tergolong jarang (n < 15 di val): pakaian/tekstil (n=12), flora/fauna (n=8), "
    "transportasi (n=4), dan upacara/ritual (n=2), bahkan alat musik (n_train=4) absen sepenuhnya di val "
    "(n_val=0). Agar performa kelas jarang tidak tersamar oleh rata-rata keseluruhan, protokol mewajibkan "
    "tiga hal: (1) melaporkan rata-rata mikro (seluruh 275 query) berdampingan dengan rata-rata makro "
    "(rata-rata tak berbobot atas 10 kategori di val)—pada val resmi ID→Gambar, mikro R@1 = 0,2545 "
    "berbanding makro R@1 = 0,4019 karena kuliner yang padat pengecoh (R@1 = 0,1415) menarik turun mikro; "
    "(2) menyertakan jumlah sampel n dan tanda peringatan 'Jarang (n<15)' pada tabel per-kategori agar "
    "skor ekstrem seperti transportasi (R@1 = 1,0000; n=4) atau upacara/ritual (ID→G R@1 = 0,5000 vs "
    "G→ID R@1 = 0,0000; n=2) tidak ditafsirkan berlebihan; serta (3) mencatat kelas absen (alat musik, "
    "n_val=0) secara eksplisit dan tidak melakukan oversampling pada val/test.",
)

# 2.4 Bentuk tabel hasil akhir
set_text(
    P[17],
    "Kerangka tabel hasil akhir yang akan dipakai di laporan akhir (satuan skor 0–1, empat desimal; "
    "dilengkapi jumlah sampel N, arah pencarian, dan rata-rata ± std bila multi-seed/fold):\n"
    "Kolom: [Konfigurasi Model | Split & Skema (N) | Arah | R@1 | R@5 | R@10 | mAP@10 | Gap EN−ID | Macro R@1]\n"
    "Baris wajib: (1) Baseline M1 (caption ID asli, val N=275); (2) Varian A ensemble templat-1 (val N=275); "
    "(3) Varian B ensemble templat-2 (val N=275); (4) Sistem Final M2: Varian B + Terjemahan ID→EN fusi "
    "(val N=275, micro & macro); (5) Sistem Final pada Random Split (N=273, 5 seed, mean ± std); "
    "(6) Sistem Final pada Grouped Split by category (N=273, 5 fold, mean ± std); (7) Ringkasan Uji Kasus "
    "Sulit M3 (4/5 kasus sulit vs 5/5 kontrol objek tunggal); (8) Skor Test Privat (diisi setelah evaluasi Dosen).",
)

# 3. Random split versus grouped split
set_text(
    P[19],
    "Kelompokkan menurut category (11 kategori budaya dipartisi menjadi 5 fold disjoin tanpa irisan kategori "
    "antar-fold: [kuliner], [lain-lain], [tarian], [arsitektur/bangunan + flora/fauna + alat musik], dan "
    "[wayang/seni + tempat/alam + pakaian/tekstil + transportasi + upacara/ritual]). Ukuran galeri disamakan "
    "pada N=273 agar perbandingan adil (arah utama ID→Gambar, sistem final M2 frozen; semua angka dari "
    "eksekusi sendiri via m4_protocol_eval.py).",
)
set_text(
    P[20],
    "Tabel perbandingan Random Split (5 seed) vs Grouped Split (5 fold kategori) pada arah ID→Gambar (N=273):",
)

t5 = doc.tables[5]
# Update header mAP@K -> mAP@10
set_cell_text(t5.rows[0].cells[4], "mAP@10", size_pt=9.0, bold=True)

# Ambil 3 baris pertama dari random_vs_grouped.csv (Frozen M2 Terbaik ID->G)
f_rand = df_comp.iloc[0]
f_grp = df_comp.iloc[1]
f_diff = df_comp.iloc[2]

rows_t5 = [
    ("Random split (5 seed, N=273)", fmt_comma(f_rand["R@1"]), fmt_comma(f_rand["R@5"]), fmt_comma(f_rand["R@10"]), fmt_comma(f_rand["mAP@10"])),
    ("Grouped split (category, 5 fold, N=273)", fmt_comma(f_grp["R@1"]), fmt_comma(f_grp["R@5"]), fmt_comma(f_grp["R@10"]), fmt_comma(f_grp["mAP@10"])),
]
for idx, rvals in enumerate(rows_t5, start=1):
    for c_idx, v in enumerate(rvals):
        set_cell_text(t5.rows[idx].cells[c_idx], v, size_pt=8.5)

# Tambah baris ke-3 untuk Selisih (Grouped - Random)
diff_row = t5.add_row()
diff_vals = (
    "Selisih (Grouped − Random)",
    fmt_comma(f_diff["R@1"]),
    fmt_comma(f_diff["R@5"]),
    fmt_comma(f_diff["R@10"]),
    fmt_comma(f_diff["mAP@10"]),
)
for c_idx, v in enumerate(diff_vals):
    set_cell_text(diff_row.cells[c_idx], v, size_pt=8.5, bold=True)

set_text(
    P[21],
    "Grouped split menghasilkan angka yang secara konsisten lebih rendah di seluruh metrik (ID→Gambar: "
    "R@1 turun −0,0377, R@5 turun −0,0894, R@10 turun −0,0985, mAP@10 turun −0,0588; pola identik juga "
    "terjadi pada arah Gambar→ID dengan selisih R@1 = −0,0530 dan mAP@10 = −0,0642). Ada dua penyebab "
    "utama: (1) pada random split, gambar dan caption yang berasal dari kategori maupun seri foto yang "
    "sama (misalnya seri batik, relief Prambanan, atau pementasan tari yang sama) terpecah ke sisi train "
    "dan val sekaligus, sedangkan galeri evaluasinya heterogen sehingga pengecoh lintas-kategori mudah "
    "disingkirkan; (2) pada grouped split, seluruh kategori diisolasi sehingga galeri berisi pengecoh "
    "intra-kategori yang jauh lebih mirip (contoh: fold kuliner N=273 hanya meraih R@1 = 0,1033 dan fold "
    "tarian R@1 = 0,0923, berbanding fold campuran 5 kategori R@1 = 0,3026). Amplifikasi leakage semakin "
    "nyata saat bobot dilatih: pada eksperimen pembanding dengan probe linear Ridge yang dilatih di train, "
    "R@1 pada random split (0,0381) jatuh lebih dari separuh pada grouped split (0,0186; selisih −0,0195). "
    "Oleh karena itu, angka grouped split lebih jujur sebagai batas bawah generalisasi untuk gambar/domain "
    "budaya baru yang belum pernah terlihat, sedangkan random split cenderung optimistis.",
)

# 4. Pemeriksaan leakage akhir
for pi in (23, 24, 25):
    for r in P[pi].runs:
        if "☐" in r.text:
            r.text = r.text.replace("☐", "☑")

set_text(
    P[26],
    f"Audit otomatis dijalankan lewat m4_protocol_eval.py pada train ({leak['train_rows']} baris) vs val "
    f"({leak['val_rows']} baris):\n"
    f"1) Duplikat gambar: ditemukan {leak['image_id_overlap']} overlap image_id dan "
    f"{leak['exact_md5_overlap_train_val']} duplikat MD5 eksak antar-split maupun di dalam masing-masing split. "
    f"Namun, pemeriksaan perseptual menemukan {leak['dhash_hamming_le_6_train_val']} pasangan identik secara "
    f"visual (dHash Hamming = 0: svl_143496781 di val vs svl_141004060 di train, keduanya foto tari Barong, "
    f"CLIP cos = 0,9543) yang berbeda MD5 akibat kompresi ulang, serta {leak['img_cos_ge_095']} pasangan gambar "
    f"sangat mirip (CLIP cos ≥ 0,95; {leak['img_cos_ge_092']} pasangan pada cos ≥ 0,92), umumnya dari seri "
    f"pemotretan/ID Wikipedia berurutan (mis. svl_143496874–875 batik cos = 0,9667; svl_147563235–138 relief "
    f"Prambanan cos = 0,9631; svl_140084571–573 tari gedruk buto cos = 0,9546).\n"
    f"2) Duplikat & kemiripan caption: ditemukan {leak['exact_caption_id_unique']} caption ID unik yang "
    f"persis sama (case-insensitive) antara train dan val yang mengenai {leak['exact_caption_id_val_rows']} "
    f"baris val (4,0%), contohnya 'Relief candi prambanan, candi umat hindu' (svl_147563235 vs svl_147563138, "
    f"sekaligus img_cos = 0,9631), 'Kompleks Candi Prambanan, candi umat hindu di Yogyakarta', dan 'Pantai Wohkudu'. "
    f"Pada tingkat kemiripan semantik teks, {leak['txt_cos_ge_098']} baris val memiliki caption train dengan "
    f"cos ≥ 0,98 ({leak['txt_cos_ge_095']} baris pada cos ≥ 0,95). Pasangan-pasangan ini tidak kami hapus dari "
    f"val resmi agar perbandingan antar-milestone tetap konsisten, tetapi dicatat lengkap di outputs_m4/leakage_*.csv.\n"
    f"3) Kebocoran penyetelan (tuning): tidak ada pelatihan bobot maupun pencarian hiperparameter pada val "
    f"atau test (encoder frozen, 0 parameter dilatih, templat A & B ditetapkan di muka, test privat tidak "
    f"pernah disentuh). Secara jujur kami catat satu potensi bias ringan: pemilihan Varian B + Terjemahan "
    f"sebagai model terbaik di antara 4 varian M2 menggunakan metrik val. Risiko ini dimitigasi dengan "
    f"membekukan pipeline sejak akhir M2 dan mengevaluasinya pada grouped split serta test privat.",
)

# 5. Pengajuan prediksi test
for pi in (29, 30, 31):
    for r in P[pi].runs:
        if "☐" in r.text:
            r.text = r.text.replace("☐", "☑")
        if "hasil_test_kelompok_NN.csv" in r.text:
            r.text = r.text.replace("hasil_test_kelompok_NN.csv", "hasil_test_kelompok_04.csv")

# Tambahkan catatan operasional singkat pada item P31 mengenai status test privat & dry-run
P[31].add_run(
    " (Skrip reproduksi final: m4_protocol_eval.py dengan mode --predict_test. Dry-run pada val.csv "
    "terverifikasi menghasilkan 2.750 baris tanpa NaN dengan header persis arah,query_id,rank,hasil_id; "
    "eksekusi akhir pada query test privat dijalankan satu kali segera setelah berkas test dirilis di LMS.)"
)

out_docx = os.path.join(BASE, "m4_protokol_kelompok_04.docx")
doc.save(out_docx)
print("Saved DOCX:", out_docx)

# Konversi ke PDF via LibreOffice
tmp_dir = os.path.join(BASE, "_pdf_tmp")
os.makedirs(tmp_dir, exist_ok=True)
subprocess.run(
    [SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", tmp_dir, out_docx],
    check=True,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
tmp_pdf = os.path.join(tmp_dir, "m4_protokol_kelompok_04.pdf")
out_pdf = os.path.join(BASE, "m4_protokol_kelompok_04.pdf")
shutil.move(tmp_pdf, out_pdf)
shutil.rmtree(tmp_dir, ignore_errors=True)
n_pages = len(PdfReader(out_pdf).pages)
print(f"Saved PDF: {out_pdf} ({n_pages} halaman)")
