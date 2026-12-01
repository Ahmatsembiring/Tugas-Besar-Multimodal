#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3 - Uji kasus sulit (negasi, atribut, relasi, penanda budaya) & perbandingan objek tunggal.
Kelompok T04 "Pasti Lulus" - IF25-40304 Pembelajaran Mesin Multimodal.

Menggunakan sistem terbaik dari M2 (Varian B: prompt ensemble kontekstual Indonesia
+ terjemahan ID->EN via Helsinki-NLP/opus-mt-id-en, difusi dengan L2-sum).
Encoder BEKU (0 parameter dilatih), berjalan di CPU, deterministik (seed 0).
Test set TIDAK disentuh; seluruh 5 gambar uji berasal dari split val (model M2
sudah dibekukan dan tidak dilakukan penyetelan ulang apa pun di M3).
Catatan kejujuran: templat dan fusi M2 ditetapkan di muka, tetapi Varian B dipilih
sebagai varian terbaik dengan melihat metrik val di M2, jadi val bukan data yang
sepenuhnya "belum pernah dilihat" oleh pemilihan sistem. Lima kasus M3 ditetapkan
sebelum skor dihitung. Jumlah kasus kecil (n = 5), maka hasil bersifat indikatif.

Setiap gambar diuji pada dua protokol (5 gambar x 2 = 10 baris evaluasi):
  1. Kasus sulit (baris 1-5): membedakan Query A (benar) vs Query B (pengecoh)
     yang kata-katanya hampir sama tetapi berbeda negasi, atribut, relasi, atau
     penanda budaya.
  2. Kontrol objek tunggal (baris 6-10): membedakan deskripsi objek utama gambar
     yang sama vs objek lain berbeda kategori, sebagai pembanding langsung untuk
     analisis objek tunggal vs relasi pada arsitektur dual-encoder.

Probabilitas kandidat dihitung dengan softmax atas skor cosine yang diskalakan
dengan logit_scale bawaan CLIP (100.0, setara temperatur tau = 0.01):
  P(c_i | I) = exp(s * cos(I, c_i)) / sum_j exp(s * cos(I, c_j))

Atribusi & Lisensi Data:
  Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan
  dari SEACrowd/sea-vl_crowdsourcing, lisensi CC BY-SA 4.0
  (https://creativecommons.org/licenses/by-sa/4.0/).
  Sitasi: Cahyawijaya et al. (2025), "Crowdsource, Crawl, or Generate? Creating
  SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia", ACL.
  Perubahan oleh kami: memakai subset Indonesia dengan pembagian train/val;
  gambar pada montase hanya diperkecil ukurannya; embedding dan skor dihitung ulang.
  Artefak turunan yang dibagikan memakai lisensi yang sama (CC BY-SA 4.0).

Jalankan:
  python m3_hard_cases_ahmat.py --data_dir "bundle-mahasiswa" --cache_dir cache --out_dir outputs_m3 --seed 0
"""
import argparse
import json
import os
import platform
import sys
import time
import numpy as np
import pandas as pd

IMG_MODEL = "clip-ViT-B-32"
TXT_MODEL = "clip-ViT-B-32-multilingual-v1"
MT_MODEL = "Helsinki-NLP/opus-mt-id-en"

# Templat terbaik dari M2 (Varian B: kontekstual Indonesia) - dibekukan dari M2.
TEMPLATES_B = [
    "{c}",
    "foto {c} di Indonesia",
    "gambar {c}",
    "{c}, budaya Indonesia",
]

# Rancangan 5 gambar uji kasus sulit ditetapkan DI MUKA (a priori),
# sebelum melihat skor model, mencakup keempat jenis kasus:
# negasi, atribut, relasi (spasial & pengikatan atribut-aksi), dan penanda budaya.
HARD_CASES = [
    {
        "no": 1,
        "image_id": "svl_140083990",
        "jenis": "Negasi",
        "query_a": "nasi padang dengan perkedel kentang",
        "query_b": "nasi padang tanpa perkedel kentang",
        "obj_benar": "nasi padang",
        "obj_pengecoh": "soto ayam",
    },
    {
        "no": 2,
        "image_id": "svl_140084661",
        "jenis": "Atribut",
        "query_a": "tiga penari gambyong berkostum kuning sedang duduk",
        "query_b": "tiga penari gambyong berkostum biru sedang duduk",
        "obj_benar": "penari tradisional Indonesia",
        "obj_pengecoh": "candi batu kuno",
    },
    {
        "no": 3,
        "image_id": "svl_141004074",
        "jenis": "Relasi (spasial)",
        "query_a": "dua penari membawa pedang di tangan kanan dan tameng di tangan kiri",
        "query_b": "dua penari membawa tameng di tangan kanan dan pedang di tangan kiri",
        "obj_benar": "penari tradisional membawa pedang dan tameng",
        "obj_pengecoh": "hidangan kue tradisional",
    },
    {
        "no": 4,
        "image_id": "svl_140084416",
        "jenis": "Relasi (pengikatan atribut-aksi)",
        "query_a": "penari berbaju merah berdiri di belakang stupa dan penari berbaju biru duduk di rumput",
        "query_b": "penari berbaju biru berdiri di belakang stupa dan penari berbaju merah duduk di rumput",
        "obj_benar": "penari di sekitar miniatur stupa candi",
        "obj_pengecoh": "perahu kayu di tepi pantai",
    },
    {
        "no": 5,
        "image_id": "svl_140084373",
        "jenis": "Penanda budaya",
        "query_a": "kemeja batik khas Jawa dengan motif parang",
        "query_b": "kemeja batik khas Cirebon dengan motif mega mendung",
        "obj_benar": "kemeja batik",
        "obj_pengecoh": "nasi tumpeng",
    },
]


def log(*a):
    print(*a, flush=True)


def l2norm(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / (np.linalg.norm(x) + 1e-12)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def softmax_pair(cos_a, cos_b, logit_scale=100.0):
    logits = np.array([cos_a, cos_b], dtype=np.float64) * float(logit_scale)
    logits -= np.max(logits)
    ex = np.exp(logits)
    p = ex / np.sum(ex)
    return float(p[0]), float(p[1])


def fuse(a, b):
    return l2norm(l2norm(a) + l2norm(b))


def ensemble_embed(encoder, captions, templates):
    flat = [t.format(c=str(c)) for c in captions for t in templates]
    emb = encoder.encode(
        flat,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    emb = emb.reshape(len(captions), len(templates), -1).mean(axis=1)
    return l2norm(emb)


def translate_id_to_en(texts, local_files_only=False):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MT_MODEL, local_files_only=local_files_only)
    mt = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL, local_files_only=local_files_only)
    mt.eval()
    out = []
    for i in range(0, len(texts), 16):
        batch = texts[i : i + 16]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            gen = mt.generate(**enc, max_length=128, num_beams=2)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return out


def df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def save_montage(data_dir, cases, hard_rows, out_path):
    from PIL import Image, ImageDraw

    img_dir = os.path.join(data_dir, "images")
    tile_w, tile_h = 260, 260
    pad_top, pad_bot = 36, 28
    canvas = Image.new("RGB", (tile_w * len(cases), tile_h + pad_top + pad_bot), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for idx, (case, row) in enumerate(zip(cases, hard_rows)):
        x0 = idx * tile_w
        img_path = os.path.join(img_dir, f"{case['image_id']}.jpg")
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((tile_w - 12, tile_h - 12))
            ox = x0 + (tile_w - im.width) // 2
            oy = pad_top + (tile_h - im.height) // 2
            canvas.paste(im, (ox, oy))
        except Exception:
            draw.rectangle([x0 + 6, pad_top + 6, x0 + tile_w - 6, pad_top + tile_h - 6], outline=(180, 180, 180))

        header = f"#{case['no']} {case['image_id']}"
        sub = f"{case['jenis']}"
        status = f"P(benar)={row['P(kandidat benar)']:.4f} | {row['Lolos?']}"
        draw.text((x0 + 8, 4), header, fill=(20, 40, 80))
        draw.text((x0 + 8, 19), sub[:36], fill=(80, 80, 80))
        color = (16, 120, 50) if row["Lolos?"] == "Ya" else (180, 30, 30)
        draw.text((x0 + 8, pad_top + tile_h + 6), status, fill=color)

    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser(description="M3 - Uji kasus sulit sistem terbaik M2 (CPU, frozen)")
    ap.add_argument("--data_dir", default="bundle-mahasiswa", help="Folder berisi val.csv dan images/")
    ap.add_argument("--cache_dir", default="cache", help="Folder cache embedding dari M1")
    ap.add_argument("--out_dir", default="outputs_m3", help="Folder keluaran hasil M3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--logit_scale",
        type=float,
        default=100.0,
        help="Skala logit softmax (bawaan CLIP ViT-B/32: exp(ln 100) = 100.0, tau = 0.01)",
    )
    ap.add_argument("--offline", action="store_true", help="Paksa baca model dari cache HuggingFace lokal")
    args = ap.parse_args()

    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.time()
    val = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    id_to_idx = {str(iid): i for i, iid in enumerate(val["image_id"])}

    # Pastikan semua 5 image_id ada di val.csv (test set tidak disentuh)
    for c in HARD_CASES:
        if c["image_id"] not in id_to_idx:
            log(f"!! image_id {c['image_id']} tidak ditemukan di val.csv")
            sys.exit(1)

    # Muat embedding gambar dari cache M1
    val_img_cache = os.path.join(args.cache_dir, "val_img.npy")
    if os.path.isfile(val_img_cache):
        log(f"[cache] {val_img_cache}")
        val_img_all = l2norm(np.load(val_img_cache))
        img_embs = {c["image_id"]: val_img_all[id_to_idx[c["image_id"]]] for c in HARD_CASES}
    else:
        log("Cache val_img.npy tidak ada; encoding 5 gambar dengan CLIP ViT-B/32 ...")
        from PIL import Image
        from sentence_transformers import SentenceTransformer

        im_model = SentenceTransformer(IMG_MODEL, device="cpu", local_files_only=args.offline)
        paths = [os.path.join(args.data_dir, "images", f"{c['image_id']}.jpg") for c in HARD_CASES]
        imgs = [Image.open(p).convert("RGB") for p in paths]
        vecs = l2norm(im_model.encode(imgs, convert_to_numpy=True, normalize_embeddings=True))
        img_embs = {c["image_id"]: vecs[i] for i, c in enumerate(HARD_CASES)}

    # Kumpulkan seluruh teks unik yang perlu disematkan (20 teks: 5 x 4)
    all_texts = []
    for c in HARD_CASES:
        all_texts.extend([c["query_a"], c["query_b"], c["obj_benar"], c["obj_pengecoh"]])

    log("Memuat encoder teks multilingual & model terjemahan (sistem terbaik M2) ...")
    from sentence_transformers import SentenceTransformer

    txt_model = SentenceTransformer(TXT_MODEL, device="cpu", local_files_only=args.offline)

    # 1) Embedding Baseline M1 (caption apa adanya) - untuk perbandingan tambahan
    m1_embs = l2norm(
        txt_model.encode(all_texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    )

    # 2) Embedding Terbaik M2: Varian B (prompt ensemble kontekstual ID) + Terjemahan ID->EN (fusi)
    log("Menghitung prompt ensemble Varian B ...")
    ens_b_embs = ensemble_embed(txt_model, all_texts, TEMPLATES_B)

    log("Menerjemahkan seluruh query uji ID->EN dengan opus-mt-id-en ...")
    trans_en = translate_id_to_en(all_texts, local_files_only=args.offline)
    tr_embs = l2norm(
        txt_model.encode(trans_en, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    )
    m2_embs = fuse(ens_b_embs, tr_embs)

    text_to_idx = {t: i for i, t in enumerate(all_texts)}
    text_to_en = {t: trans_en[i] for i, t in enumerate(all_texts)}

    def eval_pair(image_id, t_pos, t_neg, emb_mat):
        iv = img_embs[image_id]
        cos_pos = float(np.dot(iv, emb_mat[text_to_idx[t_pos]]))
        cos_neg = float(np.dot(iv, emb_mat[text_to_idx[t_neg]]))
        p_pos, p_neg = softmax_pair(cos_pos, cos_neg, args.logit_scale)
        return cos_pos, cos_neg, p_pos, p_neg, ("Ya" if p_pos > p_neg else "Tidak")

    # ---- Tabel 2: Rancangan 5 gambar uji kasus sulit ----
    design_rows = []
    for c in HARD_CASES:
        design_rows.append(
            {
                "#": c["no"],
                "Gambar (image_id)": c["image_id"],
                "Jenis kasus": c["jenis"],
                "Query A": c["query_a"],
                "Query B": c["query_b"],
            }
        )
    df_design = pd.DataFrame(design_rows)
    df_design.to_csv(os.path.join(args.out_dir, "rancangan_kasus_sulit.csv"), index=False)

    # ---- Tabel 3: Hasil 10 baris (1-5: kasus sulit; 6-10: kontrol objek tunggal) ----
    result_rows = []
    detail_rows = []

    # Baris 1-5: Kasus sulit (Query A benar vs Query B pengecoh)
    for c in HARD_CASES:
        cos_a, cos_b, p_a, p_b, ok = eval_pair(c["image_id"], c["query_a"], c["query_b"], m2_embs)
        m1_ca, m1_cb, m1_pa, m1_pb, m1_ok = eval_pair(c["image_id"], c["query_a"], c["query_b"], m1_embs)
        q_label = f"[{c['jenis']}] {c['query_a']} (vs: {c['query_b']})"
        result_rows.append(
            {
                "#": c["no"],
                "Query": q_label,
                "P(kandidat benar)": round(p_a, 4),
                "P(pengecoh)": round(p_b, 4),
                "Lolos?": ok,
            }
        )
        detail_rows.append(
            {
                "#": c["no"],
                "Grup": "Kasus sulit",
                "Gambar": c["image_id"],
                "Jenis": c["jenis"],
                "Kandidat benar": c["query_a"],
                "Pengecoh": c["query_b"],
                "Terjemahan benar (EN)": text_to_en[c["query_a"]],
                "Terjemahan pengecoh (EN)": text_to_en[c["query_b"]],
                "M2 cos_benar": round(cos_a, 4),
                "M2 cos_pengecoh": round(cos_b, 4),
                "M2 delta_cos": round(cos_a - cos_b, 4),
                "M2 P(benar)": round(p_a, 4),
                "M2 P(pengecoh)": round(p_b, 4),
                "M2 Lolos": ok,
                "M1 P(benar)": round(m1_pa, 4),
                "M1 Lolos": m1_ok,
            }
        )

    # Baris 6-10: Kontrol objek tunggal pada 5 gambar yang sama
    for idx, c in enumerate(HARD_CASES, start=6):
        cos_a, cos_b, p_a, p_b, ok = eval_pair(c["image_id"], c["obj_benar"], c["obj_pengecoh"], m2_embs)
        m1_ca, m1_cb, m1_pa, m1_pb, m1_ok = eval_pair(
            c["image_id"], c["obj_benar"], c["obj_pengecoh"], m1_embs
        )
        q_label = f"[Objek tunggal #{c['no']}] {c['obj_benar']} (vs: {c['obj_pengecoh']})"
        result_rows.append(
            {
                "#": idx,
                "Query": q_label,
                "P(kandidat benar)": round(p_a, 4),
                "P(pengecoh)": round(p_b, 4),
                "Lolos?": ok,
            }
        )
        detail_rows.append(
            {
                "#": idx,
                "Grup": "Objek tunggal",
                "Gambar": c["image_id"],
                "Jenis": f"Kontrol objek (#{c['no']})",
                "Kandidat benar": c["obj_benar"],
                "Pengecoh": c["obj_pengecoh"],
                "Terjemahan benar (EN)": text_to_en[c["obj_benar"]],
                "Terjemahan pengecoh (EN)": text_to_en[c["obj_pengecoh"]],
                "M2 cos_benar": round(cos_a, 4),
                "M2 cos_pengecoh": round(cos_b, 4),
                "M2 delta_cos": round(cos_a - cos_b, 4),
                "M2 P(benar)": round(p_a, 4),
                "M2 P(pengecoh)": round(p_b, 4),
                "M2 Lolos": ok,
                "M1 P(benar)": round(m1_pa, 4),
                "M1 Lolos": m1_ok,
            }
        )

    df_res = pd.DataFrame(result_rows)
    df_det = pd.DataFrame(detail_rows)
    df_res.to_csv(os.path.join(args.out_dir, "hasil_uji_kasus_sulit.csv"), index=False)
    df_det.to_csv(os.path.join(args.out_dir, "detail_uji_kasus_sulit.csv"), index=False)

    # Ringkasan agregat
    hard_df = df_det[df_det["Grup"] == "Kasus sulit"]
    obj_df = df_det[df_det["Grup"] == "Objek tunggal"]
    hard_pass = int((hard_df["M2 Lolos"] == "Ya").sum())
    obj_pass = int((obj_df["M2 Lolos"] == "Ya").sum())
    hard_mean_p = float(hard_df["M2 P(benar)"].mean())
    obj_mean_p = float(obj_df["M2 P(benar)"].mean())
    hard_mean_dcos = float(hard_df["M2 delta_cos"].mean())
    obj_mean_dcos = float(obj_df["M2 delta_cos"].mean())
    m1_hard_pass = int((hard_df["M1 Lolos"] == "Ya").sum())
    m1_obj_pass = int((obj_df["M1 Lolos"] == "Ya").sum())

    with open(os.path.join(args.out_dir, "hasil_uji_kasus_sulit.md"), "w", encoding="utf-8") as f:
        f.write(
            f"# Hasil Uji Kasus Sulit M3 (Model Terbaik M2: Varian B + Terjemahan, logit_scale={args.logit_scale}, seed={args.seed})\n\n"
        )
        f.write("## Rancangan 5 Gambar Uji\n\n")
        f.write(df_to_md(df_design) + "\n\n")
        f.write("## Hasil Probabilitas Softmax (10 Baris)\n\n")
        f.write(df_to_md(df_res) + "\n\n")
        f.write("## Ringkasan Agregat: Kasus Sulit vs Objek Tunggal\n\n")
        f.write(f"- **Kasus sulit (baris 1-5)**: Lolos **{hard_pass}/5**, rata-rata P(benar) = **{hard_mean_p:.4f}**, rata-rata delta cosine = **{hard_mean_dcos:+.4f}** (Baseline M1 lolos {m1_hard_pass}/5).\n")
        f.write(f"- **Objek tunggal (baris 6-10)**: Lolos **{obj_pass}/5**, rata-rata P(benar) = **{obj_mean_p:.4f}**, rata-rata delta cosine = **{obj_mean_dcos:+.4f}** (Baseline M1 lolos {m1_obj_pass}/5).\n\n")
        f.write("## Rincian Audit (Cosine & Terjemahan EN)\n\n")
        f.write(df_to_md(df_det) + "\n")

    # Montase visual 5 gambar
    save_montage(
        args.data_dir,
        HARD_CASES,
        result_rows[:5],
        os.path.join(args.out_dir, "montase_kasus_sulit.png"),
    )

    meta = {
        "seed": args.seed,
        "device": "cpu",
        "image_model": IMG_MODEL,
        "text_model": TXT_MODEL,
        "mt_model": MT_MODEL,
        "templates_B": TEMPLATES_B,
        "logit_scale": args.logit_scale,
        "split_used": "val (frozen M2, no tuning; test set untouched)",
        "hard_pass": hard_pass,
        "obj_pass": obj_pass,
        "hard_mean_p": round(hard_mean_p, 4),
        "obj_mean_p": round(obj_mean_p, 4),
        "python": platform.python_version(),
        "wall_time_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "run_meta_m3.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    log("\n" + "=" * 72)
    log("RINGKASAN HASIL M3 (Model Terbaik M2: Varian B + Terjemahan)")
    log("=" * 72)
    for _, r in df_det.iterrows():
        log(
            f"  #{int(r['#']):2d} [{r['Jenis']:32s}] "
            f"cos=({r['M2 cos_benar']:.4f} vs {r['M2 cos_pengecoh']:.4f}, d={r['M2 delta_cos']:+.4f}) "
            f"P=({r['M2 P(benar)']:.4f} vs {r['M2 P(pengecoh)']:.4f}) -> {r['M2 Lolos']} (M1:{r['M1 Lolos']})"
        )
    log(f"\nKasus sulit   : {hard_pass}/5 lolos | mean P(benar) = {hard_mean_p:.4f} | mean dcos = {hard_mean_dcos:+.4f}")
    log(f"Objek tunggal : {obj_pass}/5 lolos | mean P(benar) = {obj_mean_p:.4f} | mean dcos = {obj_mean_dcos:+.4f}")
    log(f"Selesai dalam {meta['wall_time_sec']}s. Output di '{args.out_dir}/'.")


if __name__ == "__main__":
    main()
