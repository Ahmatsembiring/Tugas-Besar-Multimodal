# -*- coding: utf-8 -*-
"""Mengisi template laporan-m3.docx dan pernyataan-etika.docx dengan hasil nyata.
Atribusi data: SEA-VL Indonesian subset, CC BY-SA 4.0, Cahyawijaya et al. (2025), ACL.
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8')
import docx
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(BASE), 'outputs_m3', 'uji_kasus_sulit.csv')
df = pd.read_csv(RES)
best = df[df.konfigurasi == 'best'].reset_index(drop=True)
ens = df[df.konfigurasi == 'ensemble'].reset_index(drop=True)


def set_text(p, text):
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r.text = ''
    else:
        p.add_run(text)


def del_row(table, idx):
    tr = table.rows[idx]._tr
    tr.getparent().remove(tr)


# ============================================================
# 1. LAPORAN
# ============================================================
lap = docx.Document(os.path.join(BASE, 'laporan-m3.docx'))
P = lap.paragraphs

set_text(P[1], 'KELOMPOK 04 · LAPORAN M3')

set_text(P[8],
    'Laporan ini menguji sistem terbaik M2 (Varian B: prompt ensemble templat-2 '
    'ditambah terjemahan ID→EN yang difusi) pada lima kasus sulit, yaitu pasangan '
    'query yang kata-katanya hampir sama tetapi berbeda negasi, atribut, relasi, '
    'atau penanda budaya. Sistem memilih kandidat benar pada 2 dari 5 kasus (akurasi '
    '40%); ablation tanpa terjemahan 1 dari 5. Kegagalan terbesar bersifat '
    'representasional: cosine antara embedding query benar dan pengecoh mencapai '
    '0,97–0,99 untuk negasi, relasi, dan penanda budaya, sehingga encoder teks nyaris '
    'memetakan dua makna berlawanan ke titik yang sama. Pelajarannya, dual-encoder '
    'yang menyematkan gambar dan teks secara terpisah lemah pada komposisi (negasi, '
    'relasi) dan istilah budaya; hanya atribut warna (topeng merah vs biru) yang lolos '
    'konsisten karena perbedaannya leksikal dan sinyal visualnya kuat.')

# tambahkan catatan metode ke paragraf instruksi hasil (P13)
P[13].add_run(' (Probabilitas dihitung sebagai softmax atas cosine similarity dengan '
              'suhu τ = 0,05; keputusan "lolos" memakai argmax sehingga tidak '
              'bergantung pada τ.)')

set_text(P[15],
    'Model terbaik M2 (Varian B + terjemahan) memenangkan kandidat benar pada 2/5 '
    'kasus: atribut topeng merah vs biru (margin +0,0366) dan kawah putih depan vs '
    'belakang (margin +0,0124). Negasi (margin -0,0019), penanda budaya (margin '
    '-0,0085), dan satu relasi candi (margin -0,0063) gagal; relasi berhasil 1 dari 2. '
    'Pada ablation tanpa terjemahan, hanya atribut yang lolos (margin +0,0365), '
    'sedangkan negasi, relasi, dan budaya tetap gagal. Pola paling mencolok adalah '
    'cosine(query benar, pengecoh) yang sangat tinggi: 0,865 untuk atribut (paling '
    'terpisah), tetapi 0,972–0,987 untuk negasi, relasi, dan budaya. Artinya sistem '
    'bukan sekadar salah peringkat, melainkan nyaris tidak merepresentasikan perbedaan '
    'makna; ketika salah pun keyakinannya hampir seri (P benar ≈ 0,46–0,49), bukan '
    'salah dengan percaya diri. Komponen terjemahan tetap rapuh pada istilah budaya: '
    'pada kasus relasi "penari gambyong" menjadi "golfer"/"smidget dancer" dan "madura" '
    'menjadi "honeyra"; namun untuk atribut topeng terjemahannya akurat ("red mask" vs '
    '"blue mask"), sehingga atribut tetap lolos.')

set_text(P[17],
    'Ya, sistem lebih mudah menangani objek/atribut tunggal daripada relasi. Bukti '
    'kuantitatif: pasangan atribut (topeng merah vs biru) adalah satu-satunya yang '
    'embedding query-nya cukup terpisah (cosine 0,865–0,873) dan satu-satunya yang '
    'lolos di kedua konfigurasi (margin +0,0366 pada sistem terbaik; +0,0365 tanpa '
    'terjemahan). Sebaliknya, pasangan relasi spasial (di depan vs di belakang '
    'candi/Kawah Putih) dan negasi memiliki cosine 0,97–0,99: kedua query nyaris '
    'identik di ruang embedding, sehingga gambar tidak punya sinyal untuk memilih. Ini '
    'konsisten dengan cara kerja dual-encoder: gambar dan teks disematkan terpisah '
    'menjadi satu vektor global, tanpa mekanisme yang menautkan objek ke relasinya. '
    'Akibatnya "penari di depan candi" dan "penari di belakang candi" menjadi dua titik '
    'yang hampir sama, dan negasi "tanpa perkedel" tidak dikodekan sebagai ketiadaan. '
    'Sebaliknya, atribut warna seperti "merah" vs "biru" adalah perbedaan leksikal '
    'tunggal yang masih tertangkap encoder dan punya padanan visual kuat. Analisis gist '
    'mendukung: pada konfigurasi tanpa terjemahan, deskripsi objek-tunggal "tari topeng" '
    'nyaris menyamai deskripsi benar yang memuat atribut (sim 0,2499 vs 0,2468), tanda '
    'sistem menempel pada objek generik; pada konfigurasi terbaik deskripsi benar tetap '
    'menang (0,258 vs 0,244), sehingga atribut lolos.')

# centang kotak atribusi
for pi in (20, 21, 22):
    for r in P[pi].runs:
        if '☐' in r.text:
            r.text = r.text.replace('☐', '☑')

# tabel identitas
lap.tables[1].cell(0, 1).text = '04 · Pasti Lulus'

# tabel rancangan (Table 4): 5 kasus
t4 = lap.tables[4]
for i in range(5):
    r = best.iloc[i]
    row = t4.rows[i + 1]
    row.cells[0].text = str(i + 1)
    row.cells[1].text = r['image_id']
    row.cells[2].text = r['case_type']
    row.cells[3].text = r['query_benar']
    row.cells[4].text = r['query_pengecoh']

# tabel hasil (Table 5): isi 5 baris, hapus sisa
t5 = lap.tables[5]
for i in range(5):
    r = best.iloc[i]
    row = t5.rows[i + 1]
    row.cells[0].text = str(i + 1)
    row.cells[1].text = r['query_benar']
    row.cells[2].text = f"{r['P_benar']:.4f}".replace('.', ',')
    row.cells[3].text = f"{r['P_pengecoh']:.4f}".replace('.', ',')
    row.cells[4].text = 'Ya' if bool(r['lolos']) else 'Tidak'
for _ in range(5):
    del_row(t5, len(t5.rows) - 1)  # hapus baris kosong dari belakang

out_lap = os.path.join(BASE, 'm3_laporan_kelompok_04.docx')
lap.save(out_lap)
print('Laporan ->', out_lap)


# ============================================================
# 2. PERNYATAAN ETIKA
# ============================================================
et = docx.Document(os.path.join(BASE, 'pernyataan-etika.docx'))
E = et.paragraphs

set_text(E[1], 'KELOMPOK 04 · PERNYATAAN ETIKA M3')

set_text(E[7],
    'Pada baseline M1, R@1 Inggris 8,7 poin lebih tinggi daripada Indonesia '
    '(teks→gambar 28,4% vs 19,6%). M2 mempersempitnya menjadi ~2,9 poin, tetapi belum '
    'nol. Pengguna Indonesia — terutama pencari istilah budaya lokal — dirugikan karena '
    'hasilnya lebih buruk daripada pengguna Inggris untuk gambar yang sama, dan istilah '
    'daerah tanpa padanan Inggris tetap sulit ditemukan.')

set_text(E[9],
    'Data: 2.072 latih / 275 validasi, sangat miring — kuliner 38,2%, lain-lain 19,0%, '
    'tarian 11,7%, arsitektur 8,6%, wayang 6,4%, tempat 6,2%, pakaian 4,5%, flora/fauna '
    '2,8%, transportasi 1,4%, upacara 0,9%, alat musik 0,2%. Lokasi 97% hanya "Indonesia" '
    'tanpa rincian daerah. Sistem andal pada makanan/tarian populer, tetapi tidak '
    'terwakili untuk upacara, alat musik, bahasa daerah, dan kekhasan lokal jarang.')

set_text(E[11],
    'Laporan tanpa split jelas sulit dipercaya karena metrik bisa bocor atau contoh '
    'dipilih setelah melihat hasil. Kami memakai val.csv (275 baris) untuk semua angka '
    'dan train.csv untuk contoh; test set ditahan dan tidak dipakai menyetel apa pun. '
    'Namun audit menemukan 10 caption identik train–val — potensi kebocoran yang membuat '
    'angka val sedikit optimistis.')

set_text(E[13],
    'Sistem belum menangani negasi ("dengan" vs "tanpa"), relasi spasial ("di depan" vs '
    '"di belakang"), atribut halus, dan istilah budaya/bahasa daerah. Cosine query benar '
    'vs pengecoh 0,97–0,99 untuk negasi/relasi/budaya (atribut warna 0,87). Terjemahan '
    'rapuh ("gambyong"→"golfer"). Jangan percaya sistem saat query memuat negasi, posisi '
    'relatif, atau nama budaya jarang; verifikasi manusia diperlukan.')

# hapus baris instruksi "Maksimal satu halaman." agar pas satu halaman
E[5]._element.getparent().remove(E[5]._element)

et.tables[1].cell(0, 1).text = '04 · Pasti Lulus'

out_et = os.path.join(BASE, 'm3_pernyataan_etika_kelompok_04.docx')
et.save(out_et)
print('Pernyataan etika ->', out_et)
