# -*- coding: utf-8 -*-
"""Konversi docx -> pdf (LibreOffice) lalu gabungkan laporan + pernyataan etika."""
import subprocess, os, sys, shutil
sys.stdout.reconfigure(encoding='utf-8')
from pypdf import PdfReader, PdfWriter

BASE = os.path.dirname(os.path.abspath(__file__))
SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
TMP = os.path.join(BASE, "_pdf_tmp")
os.makedirs(TMP, exist_ok=True)

files = ["m3_laporan_kelompok_04.docx", "m3_pernyataan_etika_kelompok_04.docx"]
pdfs = []
for f in files:
    subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf",
                    "--outdir", TMP, os.path.join(BASE, f)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = os.path.join(TMP, f.replace(".docx", ".pdf"))
    if not os.path.isfile(p):
        print("GAGAL konversi:", f); sys.exit(1)
    pdfs.append(p)

for p in pdfs:
    print(os.path.basename(p), "->", len(PdfReader(p).pages), "halaman")

writer = PdfWriter()
for p in pdfs:
    for page in PdfReader(p).pages:
        writer.add_page(page)
out = os.path.join(BASE, "m3_laporan_kelompok_04.pdf")
with open(out, "wb") as fh:
    writer.write(fh)
print("PDF gabungan ->", out, "|", len(PdfReader(out).pages), "halaman total")

shutil.rmtree(TMP, ignore_errors=True)
