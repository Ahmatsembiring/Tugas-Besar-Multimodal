#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M4 - Protokol Evaluasi, Perbandingan Random vs Grouped Split, Audit Leakage Akhir,
     dan Pipeline Reproduksi Final untuk Prediksi Test Set Privat.
Kelompok 04 "Pasti Lulus" - IF25-40304 Pembelajaran Mesin Multimodal.

Model yang dibekukan (identik dengan sistem terbaik M2 & M3):
  - Image encoder : clip-ViT-B-32 (frozen, CPU)
  - Text encoder  : clip-ViT-B-32-multilingual-v1 (frozen, CPU)
  - Prompt Varian B (kontekstual Indonesia):
      ["{c}", "foto {c} di Indonesia", "gambar {c}", "{c}, budaya Indonesia"]
  - Terjemahan ID->EN : Helsinki-NLP/opus-mt-id-en (num_beams=2)
  - Fusi embedding    : l2norm(l2norm(ens_B) + l2norm(tr_EN))
  - Parameter dilatih : 0 (sepenuhnya frozen, deterministik, CPU)

Mode eksekusi:
  1. Evaluasi protokol M4 (default):
       python m4_protocol_eval.py --data_dir bundle-mahasiswa --cache_dir cache --out_dir outputs_m4 --seed 0
     Menjalankan:
       (a) Reproduksi metrik resmi pada val.csv (N=275, 4 arah, R@1/5/10, mAP@10)
       (b) Evaluasi per-kategori & penanganan kelas jarang (micro vs macro, flag n < 15)
       (c) Perbandingan Random Split vs Grouped Split (dikelompokkan menurut category)
           pada ukuran galeri terkontrol (N=273, 5 seed/fold) dan full GroupKFold,
           baik untuk model frozen M2 maupun probe Ridge (menunjukkan amplifikasi leakage)
       (d) Audit leakage akhir: overlap image_id, duplikat MD5, near-duplicate gambar
           (CLIP cos >= 0.95 & dHash <= 6), caption identik & near-duplicate (cos >= 0.95/0.98)
       (e) Dry-run generator prediksi format LMS pada val.csv untuk verifikasi format.

  2. Prediksi test set privat (saat berkas test dirilis Dosen Pengampu di LMS):
       python m4_protocol_eval.py --predict_test \
         --test_queries path/ke/test_queries.csv \
         --test_gallery path/ke/test_gallery.csv \
         --test_img_dir path/ke/test_images \
         --out_csv Tugas-M4/hasil_test_kelompok_04.csv \
         --top_k 10 --seed 0

Atribusi & Lisensi Data:
  Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan
  dari SEACrowd/sea-vl_crowdsourcing, lisensi CC BY-SA 4.0
  (https://creativecommons.org/licenses/by-sa/4.0/).
  Sitasi: Cahyawijaya et al. (2025), "Crowdsource, Crawl, or Generate? Creating
  SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia", ACL.
  Artefak turunan yang dibagikan memakai lisensi yang sama (CC BY-SA 4.0).
"""
import argparse
import hashlib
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

TEMPLATES_B = [
    "{c}",
    "foto {c} di Indonesia",
    "gambar {c}",
    "{c}, budaya Indonesia",
]

# 5 fold dikelompokkan berdasarkan kolom `category` (tanpa irisan kategori antar-fold).
# Setiap fold memiliki >= 273 sampel agar ukuran galeri dapat disetarakan dengan val (N=275).
CATEGORY_FOLDS = [
    ["kuliner"],                                                                          # 898
    ["lain-lain"],                                                                        # 446
    ["tarian"],                                                                           # 275
    ["arsitektur/bangunan", "flora/fauna", "alat musik"],                                 # 273
    ["wayang/seni", "tempat/alam", "pakaian/tekstil", "transportasi", "upacara/ritual"],  # 455
]

SEEDS = [0, 1, 2, 3, 4]


def log(*a):
    print(*a, flush=True)


def l2norm(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / (np.linalg.norm(x) + 1e-12)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def fuse(a, b):
    return l2norm(l2norm(a) + l2norm(b))


def rank_of_gt(sims, gt):
    order = np.argsort(-sims, axis=1)
    r = np.empty(sims.shape[0], dtype=int)
    for i in range(sims.shape[0]):
        r[i] = int(np.where(order[i] == gt[i])[0][0]) + 1
    return r


def retrieval_metrics(q_emb, g_emb, k_map=10):
    n = q_emb.shape[0]
    gt = np.arange(n)
    sims = l2norm(q_emb) @ l2norm(g_emb).T
    r = rank_of_gt(sims, gt)
    ap = np.where(r <= k_map, 1.0 / r, 0.0)
    return {
        "R@1": float(np.mean(r <= 1)),
        "R@5": float(np.mean(r <= 5)),
        "R@10": float(np.mean(r <= 10)),
        f"mAP@{k_map}": float(np.mean(ap)),
    }, r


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


def translate_id_to_en(texts, local_files_only=False, batch_size=32):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MT_MODEL, local_files_only=local_files_only)
    mt = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL, local_files_only=local_files_only)
    mt.eval()
    out = []
    n = len(texts)
    for i in range(0, n, batch_size):
        batch = [str(x) for x in texts[i : i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            gen = mt.generate(**enc, max_length=128, num_beams=2)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
        if (i // batch_size) % 10 == 0 and n > 100:
            log(f"  [MT] {min(i + batch_size, n)}/{n} ...")
    return out


def compute_dhash(img_path, hash_size=8):
    from PIL import Image

    im = Image.open(img_path).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def md5_file(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def df_to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def get_or_build_m2_text_embeddings(df, split_name, cache_dir, out_dir, offline=False):
    """Hitung atau muat cache embedding M2 terbaik (Varian B + Terjemahan ID->EN, fusi)."""
    os.makedirs(cache_dir, exist_ok=True)
    emb_path = os.path.join(cache_dir, f"{split_name}_m2_best_id.npy")
    tr_csv_path = os.path.join(cache_dir, f"{split_name}_terjemahan_id_en.csv")

    if os.path.isfile(emb_path):
        emb = l2norm(np.load(emb_path))
        if emb.shape[0] == len(df):
            log(f"[cache] {emb_path} {emb.shape}")
            return emb

    captions = df["caption_id"].astype(str).tolist()

    # Cek apakah terjemahan val dari M2 sudah tersedia
    m2_val_tr = os.path.join("outputs_m2", "terjemahan_val.csv")
    if split_name == "val" and os.path.isfile(m2_val_tr):
        tr_df = pd.read_csv(m2_val_tr)
        if len(tr_df) == len(df) and "terjemahan_en" in tr_df.columns:
            trans_en = tr_df["terjemahan_en"].astype(str).tolist()
            log(f"[cache] Memakai terjemahan val dari {m2_val_tr}")
        else:
            trans_en = None
    elif os.path.isfile(tr_csv_path):
        tr_df = pd.read_csv(tr_csv_path)
        if len(tr_df) == len(df) and "terjemahan_en" in tr_df.columns:
            trans_en = tr_df["terjemahan_en"].astype(str).tolist()
            log(f"[cache] Memakai terjemahan dari {tr_csv_path}")
        else:
            trans_en = None
    else:
        trans_en = None

    if trans_en is None:
        log(f"Menerjemahkan {len(captions)} caption ({split_name}) ID->EN dengan {MT_MODEL} ...")
        trans_en = translate_id_to_en(captions, local_files_only=offline)
        pd.DataFrame({"image_id": df["image_id"], "caption_id": captions, "terjemahan_en": trans_en}).to_csv(
            tr_csv_path, index=False
        )

    from sentence_transformers import SentenceTransformer

    log(f"Menyematkan Varian B + terjemahan ({split_name}) dengan {TXT_MODEL} ...")
    txt_model = SentenceTransformer(TXT_MODEL, device="cpu", local_files_only=offline)
    ens_b = ensemble_embed(txt_model, captions, TEMPLATES_B)
    tr_emb = l2norm(
        txt_model.encode(
            trans_en,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    )
    m2_emb = fuse(ens_b, tr_emb)
    np.save(emb_path, m2_emb.astype(np.float32))
    log(f"[saved] {emb_path} {m2_emb.shape}")
    return m2_emb


def ridge_align(x_tr, y_tr, x_ev, alpha=10.0):
    """Probe linear ridge sederhana (hanya untuk demonstrasi amplifikasi leakage random vs grouped)."""
    d = x_tr.shape[1]
    a = x_tr.T @ x_tr + alpha * np.eye(d, dtype=np.float32)
    b = x_tr.T @ y_tr
    w = np.linalg.solve(a, b)
    return l2norm(x_ev @ w)


def run_leakage_audit(tr_df, va_df, tr_img, va_img, tr_txt_m1, va_txt_m1, data_dir, out_dir):
    log("\n[1/4] Menjalankan audit leakage akhir (train vs val) ...")

    # 1. Overlap image_id
    id_overlap = sorted(set(tr_df["image_id"]).intersection(set(va_df["image_id"])))

    # 2. Exact MD5 hash
    tr_md5 = [md5_file(os.path.join(data_dir, f)) for f in tr_df["file"]]
    va_md5 = [md5_file(os.path.join(data_dir, f)) for f in va_df["file"]]
    md5_tr_set = set(tr_md5)
    md5_va_set = set(va_md5)
    md5_overlap = md5_tr_set.intersection(md5_va_set)
    md5_dup_within_tr = len(tr_md5) - len(md5_tr_set)
    md5_dup_within_va = len(va_md5) - len(md5_va_set)

    # 3. Perceptual dHash (Hamming <= 6)
    tr_dh = [compute_dhash(os.path.join(data_dir, f)) for f in tr_df["file"]]
    va_dh = [compute_dhash(os.path.join(data_dir, f)) for f in va_df["file"]]
    dhash_pairs = []
    for vi, vh in enumerate(va_dh):
        best_d = 65
        best_ti = -1
        for ti, th in enumerate(tr_dh):
            d = (vh ^ th).bit_count()
            if d < best_d:
                best_d = d
                best_ti = ti
        if best_d <= 6:
            dhash_pairs.append(
                {
                    "val_image_id": va_df.iloc[vi]["image_id"],
                    "train_image_id": tr_df.iloc[best_ti]["image_id"],
                    "dhash_hamming": best_d,
                    "val_category": va_df.iloc[vi]["category"],
                    "train_category": tr_df.iloc[best_ti]["category"],
                }
            )

    # 4. Near-duplicate images via CLIP ViT-B/32 cosine
    sim_img = l2norm(va_img) @ l2norm(tr_img).T
    max_img_idx = np.argmax(sim_img, axis=1)
    max_img_val = sim_img[np.arange(len(va_df)), max_img_idx]
    near_img_rows = []
    for vi in np.argsort(-max_img_val):
        s = float(max_img_val[vi])
        if s >= 0.92:
            ti = int(max_img_idx[vi])
            near_img_rows.append(
                {
                    "val_image_id": va_df.iloc[vi]["image_id"],
                    "train_image_id": tr_df.iloc[ti]["image_id"],
                    "img_cos": round(s, 4),
                    "same_category": va_df.iloc[vi]["category"] == tr_df.iloc[ti]["category"],
                    "val_category": va_df.iloc[vi]["category"],
                    "val_caption_id": va_df.iloc[vi]["caption_id"],
                    "train_caption_id": tr_df.iloc[ti]["caption_id"],
                }
            )
    pd.DataFrame(near_img_rows).to_csv(os.path.join(out_dir, "leakage_near_dup_images.csv"), index=False)

    # 5. Exact caption_id & caption_en overlap (case-insensitive, stripped)
    tr_cid = tr_df["caption_id"].astype(str).str.strip().str.lower()
    va_cid = va_df["caption_id"].astype(str).str.strip().str.lower()
    tr_cid_map = {}
    for ti, c in enumerate(tr_cid):
        tr_cid_map.setdefault(c, []).append(ti)

    exact_cap_rows = []
    for vi, c in enumerate(va_cid):
        if c in tr_cid_map:
            ti = tr_cid_map[c][0]
            exact_cap_rows.append(
                {
                    "val_image_id": va_df.iloc[vi]["image_id"],
                    "train_image_id": tr_df.iloc[ti]["image_id"],
                    "n_train_matches": len(tr_cid_map[c]),
                    "category": va_df.iloc[vi]["category"],
                    "caption_id": va_df.iloc[vi]["caption_id"],
                    "img_cos": round(float(sim_img[vi, ti]), 4),
                }
            )
    pd.DataFrame(exact_cap_rows).to_csv(os.path.join(out_dir, "leakage_exact_captions.csv"), index=False)

    tr_cen = tr_df["caption_en"].astype(str).str.strip().str.lower()
    va_cen = va_df["caption_en"].astype(str).str.strip().str.lower()
    exact_en_unique = len(set(tr_cen).intersection(set(va_cen)))
    exact_en_val_rows = int(va_cen.isin(set(tr_cen)).sum())

    # 6. Near-duplicate caption_id via multilingual CLIP text cosine
    sim_txt = l2norm(va_txt_m1) @ l2norm(tr_txt_m1).T
    max_txt_idx = np.argmax(sim_txt, axis=1)
    max_txt_val = sim_txt[np.arange(len(va_df)), max_txt_idx]
    near_txt_rows = []
    for vi in np.argsort(-max_txt_val):
        s = float(max_txt_val[vi])
        if s >= 0.98:
            ti = int(max_txt_idx[vi])
            near_txt_rows.append(
                {
                    "val_image_id": va_df.iloc[vi]["image_id"],
                    "train_image_id": tr_df.iloc[ti]["image_id"],
                    "txt_cos": round(s, 4),
                    "img_cos": round(float(sim_img[vi, ti]), 4),
                    "val_caption_id": va_df.iloc[vi]["caption_id"],
                    "train_caption_id": tr_df.iloc[ti]["caption_id"],
                }
            )
    pd.DataFrame(near_txt_rows).to_csv(os.path.join(out_dir, "leakage_near_dup_captions.csv"), index=False)

    summary = {
        "train_rows": int(len(tr_df)),
        "val_rows": int(len(va_df)),
        "image_id_overlap": len(id_overlap),
        "exact_md5_overlap_train_val": len(md5_overlap),
        "exact_md5_dup_within_train": int(md5_dup_within_tr),
        "exact_md5_dup_within_val": int(md5_dup_within_va),
        "dhash_hamming_le_6_train_val": len(dhash_pairs),
        "img_cos_ge_098": int((max_img_val >= 0.98).sum()),
        "img_cos_ge_095": int((max_img_val >= 0.95).sum()),
        "img_cos_ge_092": int((max_img_val >= 0.92).sum()),
        "img_cos_ge_090": int((max_img_val >= 0.90).sum()),
        "exact_caption_id_unique": len(set(tr_cid).intersection(set(va_cid))),
        "exact_caption_id_val_rows": len(exact_cap_rows),
        "exact_caption_en_unique": exact_en_unique,
        "exact_caption_en_val_rows": exact_en_val_rows,
        "txt_cos_ge_099": int((max_txt_val >= 0.99).sum()),
        "txt_cos_ge_098": int((max_txt_val >= 0.98).sum()),
        "txt_cos_ge_095": int((max_txt_val >= 0.95).sum()),
        "dhash_pairs": dhash_pairs,
    }
    with open(os.path.join(out_dir, "leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log(
        f"  Leakage: id_ov={summary['image_id_overlap']}, md5_ov={summary['exact_md5_overlap_train_val']}, "
        f"dhash<=6={summary['dhash_hamming_le_6_train_val']}, img>=0.95={summary['img_cos_ge_095']}, "
        f"exact_cap_id={summary['exact_caption_id_unique']} ({summary['exact_caption_id_val_rows']} val rows), "
        f"txt>=0.98={summary['txt_cos_ge_098']}, txt>=0.95={summary['txt_cos_ge_095']}"
    )
    return summary


def run_per_category_val(va_df, va_img, va_m2_id, out_dir):
    log("\n[2/4] Evaluasi val resmi & per-kategori (penanganan kelas jarang) ...")
    # Evaluasi pada galeri penuh val (N=275), lalu pecah skor rata-rata per kategori query
    m_id2g, r_id2g = retrieval_metrics(va_m2_id, va_img, k_map=10)
    m_g2id, r_g2id = retrieval_metrics(va_img, va_m2_id, k_map=10)

    rows = []
    cats = sorted(va_df["category"].unique(), key=lambda c: -int((va_df["category"] == c).sum()))
    for c in cats:
        mask = (va_df["category"] == c).values
        n_c = int(mask.sum())
        r1 = r_id2g[mask]
        ap1 = np.where(r1 <= 10, 1.0 / r1, 0.0)
        r2 = r_g2id[mask]
        ap2 = np.where(r2 <= 10, 1.0 / r2, 0.0)
        rows.append(
            {
                "category": c,
                "n_val": n_c,
                "status_kelas": "Jarang (n<15)" if n_c < 15 else "Cukup",
                "ID->G R@1": round(float(np.mean(r1 <= 1)), 4),
                "ID->G R@5": round(float(np.mean(r1 <= 5)), 4),
                "ID->G R@10": round(float(np.mean(r1 <= 10)), 4),
                "ID->G mAP@10": round(float(np.mean(ap1)), 4),
                "G->ID R@1": round(float(np.mean(r2 <= 1)), 4),
                "G->ID mAP@10": round(float(np.mean(ap2)), 4),
            }
        )
    # Tambahkan alat musik (n_val=0, n_train=4) secara eksplisit agar tidak hilang dari laporan
    rows.append(
        {
            "category": "alat musik",
            "n_val": 0,
            "status_kelas": "Absen di val (n_train=4)",
            "ID->G R@1": np.nan,
            "ID->G R@5": np.nan,
            "ID->G R@10": np.nan,
            "ID->G mAP@10": np.nan,
            "G->ID R@1": np.nan,
            "G->ID mAP@10": np.nan,
        }
    )

    df_cat = pd.DataFrame(rows)
    df_cat.to_csv(os.path.join(out_dir, "val_per_category.csv"), index=False)

    valid_cat = df_cat[df_cat["n_val"] > 0]
    macro_id2g = {
        "R@1": float(valid_cat["ID->G R@1"].mean()),
        "R@5": float(valid_cat["ID->G R@5"].mean()),
        "R@10": float(valid_cat["ID->G R@10"].mean()),
        "mAP@10": float(valid_cat["ID->G mAP@10"].mean()),
    }
    macro_g2id = {
        "R@1": float(valid_cat["G->ID R@1"].mean()),
        "mAP@10": float(valid_cat["G->ID mAP@10"].mean()),
    }
    log(
        f"  Val Micro ID->G: R@1={m_id2g['R@1']:.4f}, R@5={m_id2g['R@5']:.4f}, "
        f"R@10={m_id2g['R@10']:.4f}, mAP@10={m_id2g['mAP@10']:.4f}"
    )
    log(
        f"  Val Macro ID->G (10 kat): R@1={macro_id2g['R@1']:.4f}, R@5={macro_id2g['R@5']:.4f}, "
        f"R@10={macro_id2g['R@10']:.4f}, mAP@10={macro_id2g['mAP@10']:.4f}"
    )
    return m_id2g, m_g2id, macro_id2g, macro_g2id, df_cat


def run_random_vs_grouped(all_df, all_img, all_m2_id, out_dir):
    log("\n[3/4] Perbandingan Random Split vs Grouped Split (by category) ...")
    n_total = len(all_df)
    eval_n = 273  # ukuran galeri terkontrol, setara dengan fold terkecil (273) dan val resmi (275)

    # --- A. Model Frozen M2 Terbaik (ID->G dan G->ID) pada ukuran galeri terkontrol N=273 ---
    rand_id2g, rand_g2id = [], []
    rand_ridge_id2g = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        perm = rng.permutation(n_total)
        ev_idx = perm[:eval_n]
        tr_idx = perm[eval_n:]

        m1, _ = retrieval_metrics(all_m2_id[ev_idx], all_img[ev_idx], k_map=10)
        m2, _ = retrieval_metrics(all_img[ev_idx], all_m2_id[ev_idx], k_map=10)
        rand_id2g.append(m1)
        rand_g2id.append(m2)

        # Probe ridge (dilatih di tr_idx, diuji di ev_idx)
        pred_ev = ridge_align(all_m2_id[tr_idx], all_img[tr_idx], all_m2_id[ev_idx], alpha=10.0)
        mr, _ = retrieval_metrics(pred_ev, all_img[ev_idx], k_map=10)
        rand_ridge_id2g.append(mr)

    grp_id2g, grp_g2id = [], []
    grp_ridge_id2g = []
    grp_fold_details = []
    for fi, cats in enumerate(CATEGORY_FOLDS):
        mask = all_df["category"].isin(cats).values
        ev_all = np.where(mask)[0]
        tr_all = np.where(~mask)[0]

        # Untuk keadilan ukuran galeri (N=273), rata-ratakan 5 subsample N=273 dari fold ini
        sub_m1, sub_m2, sub_mr = [], [], []
        for sd in SEEDS:
            rng = np.random.default_rng(100 * fi + sd)
            if len(ev_all) > eval_n:
                ev_idx = rng.choice(ev_all, size=eval_n, replace=False)
            else:
                ev_idx = ev_all
            m1, _ = retrieval_metrics(all_m2_id[ev_idx], all_img[ev_idx], k_map=10)
            m2, _ = retrieval_metrics(all_img[ev_idx], all_m2_id[ev_idx], k_map=10)
            pred_ev = ridge_align(all_m2_id[tr_all], all_img[tr_all], all_m2_id[ev_idx], alpha=10.0)
            mr, _ = retrieval_metrics(pred_ev, all_img[ev_idx], k_map=10)
            sub_m1.append(m1)
            sub_m2.append(m2)
            sub_mr.append(mr)

        # Rata-rata per fold
        f_m1 = {k: float(np.mean([d[k] for d in sub_m1])) for k in sub_m1[0]}
        f_m2 = {k: float(np.mean([d[k] for d in sub_m2])) for k in sub_m2[0]}
        f_mr = {k: float(np.mean([d[k] for d in sub_mr])) for k in sub_mr[0]}
        grp_id2g.append(f_m1)
        grp_g2id.append(f_m2)
        grp_ridge_id2g.append(f_mr)

        # Juga hitung full-fold (tanpa subsampling) untuk transparansi
        full_m1, _ = retrieval_metrics(all_m2_id[ev_all], all_img[ev_all], k_map=10)
        grp_fold_details.append(
            {
                "fold": fi + 1,
                "categories": ", ".join(cats),
                "n_fold": int(len(ev_all)),
                "ID->G R@1 (N=273)": round(f_m1["R@1"], 4),
                "ID->G R@5 (N=273)": round(f_m1["R@5"], 4),
                "ID->G R@10 (N=273)": round(f_m1["R@10"], 4),
                "ID->G mAP@10 (N=273)": round(f_m1["mAP@10"], 4),
                "ID->G R@1 (full)": round(full_m1["R@1"], 4),
                "ID->G mAP@10 (full)": round(full_m1["mAP@10"], 4),
            }
        )

    def agg(list_of_dicts):
        keys = ["R@1", "R@5", "R@10", "mAP@10"]
        return {k: (float(np.mean([d[k] for d in list_of_dicts])), float(np.std([d[k] for d in list_of_dicts]))) for k in keys}

    r_id2g_agg = agg(rand_id2g)
    g_id2g_agg = agg(grp_id2g)
    r_g2id_agg = agg(rand_g2id)
    g_g2id_agg = agg(grp_g2id)
    r_rdg_agg = agg(rand_ridge_id2g)
    g_rdg_agg = agg(grp_ridge_id2g)

    comp_rows = []
    for label, d_rand, d_grp in [
        ("Frozen M2 Terbaik (ID->G, N=273)", r_id2g_agg, g_id2g_agg),
        ("Frozen M2 Terbaik (G->ID, N=273)", r_g2id_agg, g_g2id_agg),
        ("Probe Ridge terlatih (ID->G, N=273)", r_rdg_agg, g_rdg_agg),
    ]:
        comp_rows.append(
            {
                "Model & Arah": label,
                "Skema split": "Random split (5 seed)",
                "R@1": f"{d_rand['R@1'][0]:.4f} ± {d_rand['R@1'][1]:.4f}",
                "R@5": f"{d_rand['R@5'][0]:.4f} ± {d_rand['R@5'][1]:.4f}",
                "R@10": f"{d_rand['R@10'][0]:.4f} ± {d_rand['R@10'][1]:.4f}",
                "mAP@10": f"{d_rand['mAP@10'][0]:.4f} ± {d_rand['mAP@10'][1]:.4f}",
            }
        )
        comp_rows.append(
            {
                "Model & Arah": label,
                "Skema split": "Grouped split (category, 5 fold)",
                "R@1": f"{d_grp['R@1'][0]:.4f} ± {d_grp['R@1'][1]:.4f}",
                "R@5": f"{d_grp['R@5'][0]:.4f} ± {d_grp['R@5'][1]:.4f}",
                "R@10": f"{d_grp['R@10'][0]:.4f} ± {d_grp['R@10'][1]:.4f}",
                "mAP@10": f"{d_grp['mAP@10'][0]:.4f} ± {d_grp['mAP@10'][1]:.4f}",
            }
        )
        comp_rows.append(
            {
                "Model & Arah": label,
                "Skema split": "Selisih (Grouped - Random)",
                "R@1": f"{d_grp['R@1'][0] - d_rand['R@1'][0]:+.4f}",
                "R@5": f"{d_grp['R@5'][0] - d_rand['R@5'][0]:+.4f}",
                "R@10": f"{d_grp['R@10'][0] - d_rand['R@10'][0]:+.4f}",
                "mAP@10": f"{d_grp['mAP@10'][0] - d_rand['mAP@10'][0]:+.4f}",
            }
        )

    df_comp = pd.DataFrame(comp_rows)
    df_folds = pd.DataFrame(grp_fold_details)
    df_comp.to_csv(os.path.join(out_dir, "random_vs_grouped.csv"), index=False)
    df_folds.to_csv(os.path.join(out_dir, "grouped_fold_details.csv"), index=False)

    log("  Ringkasan Random vs Grouped (ID->G, N=273):")
    log(
        f"    Frozen M2 Random : R@1={r_id2g_agg['R@1'][0]:.4f}±{r_id2g_agg['R@1'][1]:.4f}, "
        f"R@5={r_id2g_agg['R@5'][0]:.4f}, R@10={r_id2g_agg['R@10'][0]:.4f}, mAP@10={r_id2g_agg['mAP@10'][0]:.4f}"
    )
    log(
        f"    Frozen M2 Grouped: R@1={g_id2g_agg['R@1'][0]:.4f}±{g_id2g_agg['R@1'][1]:.4f}, "
        f"R@5={g_id2g_agg['R@5'][0]:.4f}, R@10={g_id2g_agg['R@10'][0]:.4f}, mAP@10={g_id2g_agg['mAP@10'][0]:.4f}"
    )
    log(
        f"    Ridge    Random  : R@1={r_rdg_agg['R@1'][0]:.4f} -> Grouped: R@1={g_rdg_agg['R@1'][0]:.4f} "
        f"(delta={g_rdg_agg['R@1'][0] - r_rdg_agg['R@1'][0]:+.4f})"
    )
    return df_comp, df_folds, {
        "frozen_id2g_rand": r_id2g_agg,
        "frozen_id2g_grp": g_id2g_agg,
        "frozen_g2id_rand": r_g2id_agg,
        "frozen_g2id_grp": g_g2id_agg,
        "ridge_id2g_rand": r_rdg_agg,
        "ridge_id2g_grp": g_rdg_agg,
    }


def write_predictions_csv(query_ids, gallery_ids, q_emb, g_emb, out_csv, arah="teks_ID->gambar", top_k=10):
    """Tulis berkas prediksi sesuai format LMS: arah,query_id,rank,hasil_id."""
    sims = l2norm(q_emb) @ l2norm(g_emb).T
    k = min(top_k, len(gallery_ids))
    order = np.argsort(-sims, axis=1)[:, :k]
    rows = []
    for qi, qid in enumerate(query_ids):
        for rank_idx, gi in enumerate(order[qi], start=1):
            rows.append(
                {
                    "arah": arah,
                    "query_id": str(qid),
                    "rank": int(rank_idx),
                    "hasil_id": str(gallery_ids[gi]),
                }
            )
    out_df = pd.DataFrame(rows, columns=["arah", "query_id", "rank", "hasil_id"])
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


def run_predict_test(args):
    """Mode produksi untuk menghasilkan hasil_test_kelompok_04.csv saat test set dirilis Dosen Pengampu."""
    from PIL import Image
    from sentence_transformers import SentenceTransformer

    log("[PREDICT TEST] Menjalankan pipeline M2 Terbaik (frozen, CPU) pada test set privat ...")
    q_df = pd.read_csv(args.test_queries)
    g_df = pd.read_csv(args.test_gallery) if args.test_gallery else q_df

    # Deteksi kolom fleksibel sesuai pengumuman LMS
    def pick_col(df, cands):
        cols = {c.lower(): c for c in df.columns}
        for c in cands:
            if c in cols:
                return cols[c]
        raise ValueError(f"Kolom tidak ditemukan dari kandidat {cands}; kolom tersedia: {list(df.columns)}")

    qid_col = pick_col(q_df, ["query_id", "id", "image_id"])
    qtxt_col = pick_col(q_df, ["caption_id", "query", "text_id", "caption"])
    gid_col = pick_col(g_df, ["image_id", "hasil_id", "id"])
    gfile_col = pick_col(g_df, ["file", "image", "filename", "path", "image_id"])

    # 1. Encode gambar galeri test
    im_model = SentenceTransformer(IMG_MODEL, device="cpu", local_files_only=args.offline)
    imgs = []
    for val in g_df[gfile_col].astype(str):
        p = os.path.join(args.test_img_dir, val) if args.test_img_dir else val
        if not os.path.isfile(p) and not p.lower().endswith((".jpg", ".jpeg", ".png")):
            p = p + ".jpg"
        imgs.append(Image.open(p).convert("RGB"))
    g_emb = l2norm(im_model.encode(imgs, batch_size=32, convert_to_numpy=True, normalize_embeddings=True))

    # 2. Encode teks query test dengan Varian B + terjemahan ID->EN (fusi)
    captions = q_df[qtxt_col].astype(str).tolist()
    txt_model = SentenceTransformer(TXT_MODEL, device="cpu", local_files_only=args.offline)
    ens_b = ensemble_embed(txt_model, captions, TEMPLATES_B)
    trans_en = translate_id_to_en(captions, local_files_only=args.offline)
    tr_emb = l2norm(txt_model.encode(trans_en, batch_size=64, convert_to_numpy=True, normalize_embeddings=True))
    q_emb = fuse(ens_b, tr_emb)

    out_df = write_predictions_csv(
        q_df[qid_col].tolist(),
        g_df[gid_col].tolist(),
        q_emb,
        g_emb,
        args.out_csv,
        arah="teks_ID->gambar",
        top_k=args.top_k,
    )
    log(f"[SELESAI] Tersimpan {len(out_df)} baris prediksi ke {args.out_csv}")


def main():
    ap = argparse.ArgumentParser(description="M4 - Protokol Evaluasi, Random vs Grouped Split, Audit Leakage & Prediksi Test")
    ap.add_argument("--data_dir", default="bundle-mahasiswa", help="Folder berisi train.csv, val.csv, images/")
    ap.add_argument("--cache_dir", default="cache", help="Folder cache embedding .npy")
    ap.add_argument("--out_dir", default="outputs_m4", help="Folder keluaran hasil M4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offline", action="store_true", help="Paksa baca model dari cache lokal")

    # Argumen khusus mode prediksi test set privat
    ap.add_argument("--predict_test", action="store_true", help="Jalankan prediksi pada test set privat")
    ap.add_argument("--test_queries", default=None, help="Path CSV query test dari Dosen Pengampu")
    ap.add_argument("--test_gallery", default=None, help="Path CSV galeri gambar test (opsional jika sama dengan queries)")
    ap.add_argument("--test_img_dir", default="", help="Folder root gambar test")
    ap.add_argument("--out_csv", default="Tugas-M4/hasil_test_kelompok_04.csv", help="Path berkas prediksi CSV")
    ap.add_argument("--top_k", type=int, default=10, help="Jumlah peringkat teratas per query")
    args = ap.parse_args()

    np.random.seed(args.seed)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if args.predict_test:
        if not args.test_queries:
            log("!! --test_queries wajib diisi saat menggunakan --predict_test")
            sys.exit(1)
        run_predict_test(args)
        return

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    tr_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    va_df = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    all_df = pd.concat([tr_df, va_df], ignore_index=True)

    # Muat embedding gambar & teks baseline M1 dari cache
    tr_img = l2norm(np.load(os.path.join(args.cache_dir, "train_img.npy")))
    va_img = l2norm(np.load(os.path.join(args.cache_dir, "val_img.npy")))
    tr_txt_m1 = l2norm(np.load(os.path.join(args.cache_dir, "train_text_id.npy")))
    va_txt_m1 = l2norm(np.load(os.path.join(args.cache_dir, "val_text_id.npy")))

    # Hitung / muat embedding M2 terbaik (Varian B + Terjemahan ID->EN, fusi)
    va_m2_id = get_or_build_m2_text_embeddings(va_df, "val", args.cache_dir, args.out_dir, offline=args.offline)
    tr_m2_id = get_or_build_m2_text_embeddings(tr_df, "train", args.cache_dir, args.out_dir, offline=args.offline)

    all_img = np.vstack([tr_img, va_img])
    all_m2_id = np.vstack([tr_m2_id, va_m2_id])

    # 1. Audit leakage akhir
    leak_summary = run_leakage_audit(tr_df, va_df, tr_img, va_img, tr_txt_m1, va_txt_m1, args.data_dir, args.out_dir)

    # 2. Evaluasi val resmi & per-kategori
    val_id2g, val_g2id, macro_id2g, macro_g2id, df_cat = run_per_category_val(va_df, va_img, va_m2_id, args.out_dir)

    # 3. Random vs Grouped split
    df_comp, df_folds, split_stats = run_random_vs_grouped(all_df, all_img, all_m2_id, args.out_dir)

    # 4. Dry-run format pengajuan LMS pada val.csv (untuk memastikan skrip prediksi bebas bug)
    log("\n[4/4] Verifikasi dry-run format pengajuan LMS pada val.csv ...")
    dry_path = os.path.join(args.out_dir, "dryrun_prediksi_val_format_lms.csv")
    dry_df = write_predictions_csv(
        va_df["image_id"].tolist(),
        va_df["image_id"].tolist(),
        va_m2_id,
        va_img,
        dry_path,
        arah="teks_ID->gambar",
        top_k=10,
    )
    assert list(dry_df.columns) == ["arah", "query_id", "rank", "hasil_id"]
    assert len(dry_df) == len(va_df) * 10
    assert not dry_df.isna().any().any()
    log(f"  Dry-run OK: {len(dry_df)} baris, kolom={list(dry_df.columns)} -> {dry_path}")

    # Tulis ringkasan Markdown komprehensif
    md_path = os.path.join(args.out_dir, "ringkasan_m4.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Ringkasan Hasil Eksperimen & Audit M4 (Kelompok 04 - Pasti Lulus)\n\n")
        f.write("## 1. Perbandingan Random Split vs Grouped Split (by `category`, N=273)\n\n")
        f.write(df_to_md(df_comp) + "\n\n")
        f.write("### Rincian 5 Fold Grouped Split\n\n")
        f.write(df_to_md(df_folds) + "\n\n")
        f.write("## 2. Evaluasi Val Resmi (N=275) & Per-Kategori (Kelas Jarang)\n\n")
        f.write(f"- **Micro ID->G**: R@1={val_id2g['R@1']:.4f}, R@5={val_id2g['R@5']:.4f}, R@10={val_id2g['R@10']:.4f}, mAP@10={val_id2g['mAP@10']:.4f}\n")
        f.write(f"- **Macro ID->G (10 kategori di val)**: R@1={macro_id2g['R@1']:.4f}, R@5={macro_id2g['R@5']:.4f}, R@10={macro_id2g['R@10']:.4f}, mAP@10={macro_id2g['mAP@10']:.4f}\n")
        f.write(f"- **Micro G->ID**: R@1={val_g2id['R@1']:.4f}, R@5={val_g2id['R@5']:.4f}, R@10={val_g2id['R@10']:.4f}, mAP@10={val_g2id['mAP@10']:.4f}\n\n")
        f.write(df_to_md(df_cat) + "\n\n")
        f.write("## 3. Audit Leakage Akhir (Train vs Val)\n\n")
        for k, v in leak_summary.items():
            if k != "dhash_pairs":
                f.write(f"- `{k}`: **{v}**\n")

    meta = {
        "seed": args.seed,
        "seeds_split": SEEDS,
        "device": "cpu",
        "image_model": IMG_MODEL,
        "text_model": TXT_MODEL,
        "mt_model": MT_MODEL,
        "templates_B": TEMPLATES_B,
        "eval_gallery_size_controlled": 273,
        "val_micro_id2g": val_id2g,
        "val_micro_g2id": val_g2id,
        "val_macro_id2g": macro_id2g,
        "leakage_summary": {k: v for k, v in leak_summary.items() if k != "dhash_pairs"},
        "python": platform.python_version(),
        "wall_time_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "run_meta_m4.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    log(f"\nSelesai dalam {meta['wall_time_sec']}s. Semua artefak M4 di '{args.out_dir}/'.")


if __name__ == "__main__":
    main()
