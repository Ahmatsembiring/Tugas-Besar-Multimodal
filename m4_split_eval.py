#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M4 - Perbandingan random split vs grouped split + pemeriksaan leakage akhir.
Kelompok T04 "Pasti Lulus" - IF25-40304 Pembelajaran Mesin Multimodal.

Encoder BEKU (0 parameter dilatih), CPU, deterministik. Test set privat TIDAK disentuh:
skrip ini hanya membaca train.csv dan val.csv.

Ide uji
-------
Pool = train + val (semua pasangan gambar-caption yang boleh kami lihat). Pool dibagi dua cara:
  - random split : acak, 5 lipatan x beberapa seed (default 5 seed).
  - grouped split: dikelompokkan menurut kategori; tiap kategori bergantian menjadi data uji
                   (leave-one-group-out). Kategori yang lebih kecil dari --min_group digabung.
Pada tiap lipatan, sistem dipilih dari kandidat beku (M1 mentah, prompt ensemble B, terjemahan,
fusi ensemble+terjemahan dengan beberapa bobot) memakai bagian FIT saja, lalu dinilai pada bagian
HELDOUT. Dengan begitu langkah pemilihan sistem (yang di M2 dilakukan dengan melihat val)
ikut diuji. Selain skor, skrip mencatat tiga hal yang menjelaskan selisih kedua skema:
  1. kemiripan caption/gambar heldout dengan bagian fit (near-duplicate),
  2. optimisme pemilihan (R@1 fit - R@1 heldout pada gallery berukuran sama; regret terhadap
     kandidat terbaik di heldout),
  3. ukuran gallery (skor juga dihitung pada gallery berukuran sama, --gallery).

Metrik: Recall@1/5/10 dan mAP@K pada arah teks_ID->gambar dan gambar->teks_ID. Tiap gambar
punya tepat satu caption, sehingga AP@K = 1/peringkat bila peringkat <= K, dan 0 bila di luar K.

Jalankan:
  python m4_split_eval.py --data_dir "bundle-mahasiswa" --cache_dir cache --out_dir outputs_m4
  python m4_split_eval.py --inspect --data_dir "bundle-mahasiswa"   # hanya cek kolom & kategori
  python m4_split_eval.py --selftest                                # uji logika, data sintetis

Atribusi & Lisensi Data:
  Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan dari
  SEACrowd/sea-vl_crowdsourcing, lisensi CC BY-SA 4.0
  (https://creativecommons.org/licenses/by-sa/4.0/).
  Sitasi: Cahyawijaya et al. (2025), "Crowdsource, Crawl, or Generate? Creating SEA-VL, a
  Multicultural Vision-Language Dataset for Southeast Asia", ACL.
  Perubahan oleh kami: subset Indonesia dengan pembagian train/val; embedding dan skor dihitung
  ulang; tabel turunan dibagikan dengan lisensi yang sama (CC BY-SA 4.0).
"""
import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time

import numpy as np
import pandas as pd

IMG_MODEL = "clip-ViT-B-32"
TXT_MODEL = "clip-ViT-B-32-multilingual-v1"
MT_MODEL = "Helsinki-NLP/opus-mt-id-en"
TEMPLATES_B = ["{c}", "foto {c} di Indonesia", "gambar {c}", "{c}, budaya Indonesia"]
FUSE_WEIGHTS = (0.25, 0.5, 0.75)  # bobot ensemble; 0.5 = fusi L2-sum seperti M2

# Kategori turunan kata kunci (PENDEKATAN). Urutan = prioritas. Samakan dengan audit M1
# bila berbeda: pakai --group_col dengan kolom kategori hasil audit Anda.
KEYWORDS = [
    ("alat musik", ["gamelan", "angklung", "kolintang", "sasando", "gong", "kendang", "suling",
                    "alat musik", "tifa", "rebab", "sape", "talempong", "saluang"]),
    ("upacara", ["upacara", "ritual", "ngaben", "prosesi", "sesaji", "perayaan", "pernikahan",
                 "pengantin", "adat", "sekaten", "kirab", "festival"]),
    ("tarian", ["tari ", "tarian", "penari", "menari", "dance"]),
    ("kuliner", ["nasi", "soto", "sate", "rendang", "bakso", "kue", "makanan", "masakan", "kuliner",
                 "mie", "mi ", "ayam", "ikan", "sambal", "tumpeng", "gado", "coto", "pempek",
                 "gudeg", "rawon", "kopi", "teh", "jajanan", "minuman", "hidangan", "sayur",
                 "bubur", "lontong", "ketupat", "opor", "pecel", "tahu", "tempe"]),
]
CAPTION_CANDIDATES = ["caption_id", "caption", "caption_ind", "caption_indonesia", "text_id", "text"]


def log(*a):
    print(*a, flush=True)


def l2norm(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / (np.linalg.norm(x) + 1e-12)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def fuse_w(ens, mt, w):
    return l2norm(w * l2norm(ens) + (1.0 - w) * l2norm(mt))


def norm_caption(s):
    s = re.sub(r"[^\w\s]", " ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- data
def detect_caption_col(df, forced=None):
    if forced:
        return forced
    for c in CAPTION_CANDIDATES:
        if c in df.columns:
            return c
    raise SystemExit(f"Kolom caption tidak ditemukan. Kolom yang ada: {list(df.columns)}. "
                     f"Pakai --caption_col.")


def derive_category(caption):
    t = " " + str(caption).lower() + " "
    for name, kws in KEYWORDS:
        if any(k in t for k in kws):
            return name
    return "lain-lain"


def load_pool(data_dir, caption_col=None, group_col=None):
    tr = pd.read_csv(os.path.join(data_dir, "train.csv"))
    va = pd.read_csv(os.path.join(data_dir, "val.csv"))
    ccol = detect_caption_col(tr, caption_col)
    if ccol not in va.columns:
        raise SystemExit(f"Kolom {ccol} tidak ada di val.csv: {list(va.columns)}")
    tr = tr.assign(split="train")
    va = va.assign(split="val")
    pool = pd.concat([tr, va], ignore_index=True)
    pool["caption"] = pool[ccol].astype(str)
    pool["image_id"] = pool["image_id"].astype(str)
    if group_col:
        if group_col not in pool.columns:
            raise SystemExit(f"--group_col {group_col} tidak ada. Kolom: {list(pool.columns)}")
        pool["kategori"] = pool[group_col].astype(str)
        src = f"kolom '{group_col}'"
    else:
        pool["kategori"] = pool["caption"].map(derive_category)
        src = "kata kunci caption (PENDEKATAN; samakan dengan audit M1)"
    return pool, ccol, src


def merge_small_groups(cat, min_group):
    cat = pd.Series(cat).astype(str).copy()
    counts = cat.value_counts()
    small = counts[counts < min_group].index
    merged = cat.where(~cat.isin(small), "gabungan-kecil")
    n_small = int((merged == "gabungan-kecil").sum())
    if 0 < n_small < min_group:
        # gabungan pun masih terlalu kecil: lebur ke 'lain-lain' bila ada, jika tidak ke kategori terbesar
        target = "lain-lain" if "lain-lain" in counts.index and "lain-lain" not in small else counts.index[0]
        log(f"Gabungan kategori kecil hanya {n_small} baris (< {min_group}); dilebur ke '{target}'.")
        merged = merged.where(merged != "gabungan-kecil", target)
    return merged.to_numpy(), list(small)


# --------------------------------------------------------------------------- embedding
def ensemble_embed(encoder, captions, templates):
    flat = [t.format(c=str(c)) for c in captions for t in templates]
    emb = encoder.encode(flat, batch_size=64, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)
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
        enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            gen = mt.generate(**enc, max_length=128, num_beams=2)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return out


def build_embeddings(pool, args):
    """Kembalikan img (N,d) dan dict kandidat teks nama->(N,d). Memakai cache bila ada."""
    os.makedirs(args.cache_dir, exist_ok=True)
    n_tr = int((pool["split"] == "train").sum())
    n_va = int((pool["split"] == "val").sum())

    # --- gambar: pakai cache M1 bila barisnya cocok dengan csv
    p_tr = os.path.join(args.cache_dir, "train_img.npy")
    p_va = os.path.join(args.cache_dir, "val_img.npy")
    img = None
    if os.path.isfile(p_tr) and os.path.isfile(p_va):
        a, b = np.load(p_tr), np.load(p_va)
        if len(a) == n_tr and len(b) == n_va:
            img = l2norm(np.vstack([a, b]))
            log(f"[cache] gambar: {p_tr} + {p_va}")
        else:
            log(f"!! cache gambar tidak cocok jumlah baris (cache {len(a)}/{len(b)} vs csv {n_tr}/{n_va}); encode ulang")
    if img is None:
        from PIL import Image
        from sentence_transformers import SentenceTransformer
        im = SentenceTransformer(IMG_MODEL, device="cpu", local_files_only=args.offline)
        paths = [os.path.join(args.data_dir, "images", f"{i}.jpg") for i in pool["image_id"]]
        vecs = []
        for i in range(0, len(paths), 64):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + 64]]
            vecs.append(im.encode(ims, convert_to_numpy=True, normalize_embeddings=True))
            log(f"  gambar {min(i + 64, len(paths))}/{len(paths)}")
        img = l2norm(np.vstack(vecs))
        np.save(os.path.join(args.cache_dir, "m4_pool_img.npy"), img)

    # --- teks
    caps = pool["caption"].tolist()

    def cached(name, fn):
        p = os.path.join(args.cache_dir, f"m4_txt_{name}.npy")
        if os.path.isfile(p):
            x = np.load(p)
            if len(x) == len(caps):
                log(f"[cache] {p}")
                return x
        x = fn()
        np.save(p, x)
        return x

    from sentence_transformers import SentenceTransformer
    txt = SentenceTransformer(TXT_MODEL, device="cpu", local_files_only=args.offline)
    raw = cached("raw", lambda: l2norm(txt.encode(caps, batch_size=64, convert_to_numpy=True,
                                                  normalize_embeddings=True, show_progress_bar=False)))
    ens = cached("ensB", lambda: ensemble_embed(txt, caps, TEMPLATES_B))

    def mt_fn():
        log("Menerjemahkan caption ID->EN (CPU, beberapa menit) ...")
        en = translate_id_to_en(caps, local_files_only=args.offline)
        pd.DataFrame({"image_id": pool["image_id"], "caption": caps, "terjemahan_en": en}).to_csv(
            os.path.join(args.cache_dir, "m4_terjemahan_pool.csv"), index=False)
        return l2norm(txt.encode(en, batch_size=64, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False))
    mt = cached("mt", mt_fn)
    return img, candidates_from(raw, ens, mt)


def candidates_from(raw, ens, mt):
    c = {"M1_mentah": l2norm(raw), "ensemble_B": l2norm(ens), "terjemahan": l2norm(mt)}
    for w in FUSE_WEIGHTS:
        tag = "B+MT (L2-sum, M2)" if w == 0.5 else f"B+MT bobot ens={w}"
        c[tag] = fuse_w(ens, mt, w)
    return c


# --------------------------------------------------------------------------- metrik
def ranks_from_sim(sim):
    pos = np.diag(sim)
    return 1 + (sim > pos[:, None]).sum(axis=1)


def metrics_from_ranks(r, mapk):
    out = {"R@1": float((r <= 1).mean()), "R@5": float((r <= 5).mean()), "R@10": float((r <= 10).mean())}
    out[f"mAP@{mapk}"] = float(np.where(r <= mapk, 1.0 / r, 0.0).mean())
    return out


def eval_idx(img, txt, idx, mapk):
    sim = txt[idx] @ img[idx].T  # baris = query teks, kolom = gambar
    return {"t2i": metrics_from_ranks(ranks_from_sim(sim), mapk),
            "i2t": metrics_from_ranks(ranks_from_sim(sim.T), mapk)}


def eval_matched(img, txt, idx, G, reps, rng, mapk):
    if len(idx) < G:
        return None
    acc = {"t2i": [], "i2t": []}
    for _ in range(reps):
        sub = rng.choice(idx, size=G, replace=False)
        m = eval_idx(img, txt, sub, mapk)
        acc["t2i"].append(m["t2i"]); acc["i2t"].append(m["i2t"])
    return {d: {k: float(np.mean([x[k] for x in acc[d]])) for k in acc[d][0]} for d in acc}


_LEX = {}


def _lex_binary(caps_norm):
    """Matriks token biner (kata) tiap caption; dipakai untuk kemiripan leksikal (Jaccard)."""
    key = (id(caps_norm), len(caps_norm))
    if key not in _LEX:
        vocab, rows = {}, []
        for c in caps_norm:
            rows.append(sorted({vocab.setdefault(t, len(vocab)) for t in str(c).split()}))
        X = np.zeros((len(rows), len(vocab)), dtype=np.float32)
        for i, r in enumerate(rows):
            X[i, r] = 1.0
        _LEX.clear()
        _LEX[key] = X
    return _LEX[key]


def jaccard_max(X, a_idx, b_idx):
    A, B = X[a_idx], X[b_idx]
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return (inter / np.maximum(union, 1.0)).max(axis=1)


def dup_stats(img, raw, caps_norm, held, fit, cap_thr, img_thr):
    """cap_thr = ambang Jaccard kata (leksikal). Cosine caption CLIP-multibahasa TIDAK dipakai
    untuk 'mirip': ruangnya rapat (kalimat tak berhubungan pun bisa >0,95)."""
    ct = jaccard_max(_lex_binary(caps_norm), held, fit)
    it = (img[held] @ img[fit].T).max(axis=1)
    fit_set = set(caps_norm[fit])
    exact = np.array([caps_norm[i] in fit_set for i in held])
    return {"caption_identik": float(exact.mean()),
            "caption_mirip": float((ct >= cap_thr).mean()),
            "gambar_mirip": float((it >= img_thr).mean()),
            "jaccard_caption_maks_rata2": float(ct.mean())}


# --------------------------------------------------------------------------- split
def make_folds(scheme, n, groups, seed, k=5):
    if scheme == "random":
        perm = np.random.default_rng(seed).permutation(n)
        return [(f"fold{j + 1}", np.sort(f)) for j, f in enumerate(np.array_split(perm, k))]
    ug = list(pd.Series(groups).value_counts().index)
    if len(ug) < 2:
        raise SystemExit("Grouped split butuh minimal 2 kelompok.")
    return [(g, np.where(groups == g)[0]) for g in ug]


def run_core(img, cands, pool, groups, args):
    rng = np.random.default_rng(12345)
    n = len(pool)
    caps_norm = pool["caption"].map(norm_caption).to_numpy()
    names = list(cands)
    raw = cands["M1_mentah"]
    rows = []
    for scheme in ("random", "grouped"):
        seeds = args.seeds if scheme == "random" else [0]
        for seed in seeds:
            for fold, held in make_folds(scheme, n, groups, seed):
                fit = np.setdiff1d(np.arange(n), held)
                fit_r1 = {nm: eval_idx(img, cands[nm], fit, args.mapk)["t2i"]["R@1"] for nm in names}
                chosen = max(names, key=lambda z: fit_r1[z])
                held_all = {nm: eval_idx(img, cands[nm], held, args.mapk) for nm in names}
                best = max(names, key=lambda z: held_all[z]["t2i"]["R@1"])
                m = held_all[chosen]
                mm = eval_matched(img, cands[chosen], held, args.gallery, args.reps, rng, args.mapk)
                fm = eval_matched(img, cands[chosen], fit, args.gallery, args.reps, rng, args.mapk)
                row = {"skema": scheme, "seed": seed if scheme == "random" else "", "lipatan_atau_kelompok": fold,
                       "n_heldout": len(held), "n_fit": len(fit), "sistem_terpilih": chosen,
                       "R@1_fit": fit_r1[chosen] * 100,
                       "R@1_fit (gallery sama)": (fm["t2i"]["R@1"] * 100) if fm else np.nan,
                       "optimisme_R@1": ((fm["t2i"]["R@1"] - mm["t2i"]["R@1"]) * 100) if (fm and mm) else np.nan,
                       "regret_R@1": (held_all[best]["t2i"]["R@1"] - m["t2i"]["R@1"]) * 100,
                       "kandidat_terbaik_heldout": best}
                for d, lab in (("t2i", "teks_ID->gambar"), ("i2t", "gambar->teks_ID")):
                    for k, v in m[d].items():
                        row[f"{lab} {k}"] = v * 100
                        row[f"{lab} {k} (gallery={args.gallery})"] = (mm[d][k] * 100) if mm else np.nan
                row.update({f"dup_{k}": v for k, v in
                            dup_stats(img, raw, caps_norm, held, fit, args.cap_thr, args.img_thr).items()})
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(df, args):
    cols = [c for c in df.columns if c.startswith(("teks_ID->gambar", "gambar->teks_ID"))]
    extra = ["optimisme_R@1", "regret_R@1", "dup_caption_identik", "dup_caption_mirip", "dup_gambar_mirip",
             "n_heldout"]
    out = []

    def wmean(g, c):
        g = g.dropna(subset=[c])
        return float(np.average(g[c], weights=g["n_heldout"])) if len(g) else np.nan

    rnd = df[df.skema == "random"]
    per_seed = pd.DataFrame([{c: wmean(g, c) for c in cols + extra[:-1]} | {"n_heldout": g["n_heldout"].mean()}
                             for _, g in rnd.groupby("seed")])
    r = {"skema": "random split", "ukuran": f"{len(per_seed)} seed x 5 lipatan"}
    for c in cols + extra:
        r[c] = per_seed[c].mean()
        if c != "n_heldout":
            r[c + " [SD antar seed]"] = per_seed[c].std(ddof=1) if len(per_seed) > 1 else np.nan
    out.append(r)

    grp = df[df.skema == "grouped"]
    r = {"skema": "grouped split (rata-rata berbobot n)", "ukuran": f"{len(grp)} kelompok"}
    for c in cols + extra[:-1]:
        r[c] = wmean(grp, c)
    r["n_heldout"] = grp["n_heldout"].mean()
    out.append(r)
    r = {"skema": "grouped split (macro: rata-rata biasa per kelompok)", "ukuran": f"{len(grp)} kelompok"}
    for c in cols + extra[:-1]:
        r[c] = float(grp[c].mean(skipna=True))
    r["n_heldout"] = grp["n_heldout"].mean()
    out.append(r)
    s = pd.DataFrame(out)
    diff = {"skema": "selisih (grouped berbobot - random), poin", "ukuran": ""}
    for c in cols + extra[:-1]:
        diff[c] = s.loc[1, c] - s.loc[0, c]
    return pd.concat([s, pd.DataFrame([diff])], ignore_index=True)


# --------------------------------------------------------------------------- leakage train vs val
def leakage_trainval(pool, img, raw, args):
    tr = np.where(pool["split"] == "train")[0]
    va = np.where(pool["split"] == "val")[0]
    cn = pool["caption"].map(norm_caption).to_numpy()
    rows = []
    # 1) caption identik
    first_tr = {}
    for i in tr:
        first_tr.setdefault(cn[i], []).append(i)
    exact_pairs = set()
    for j in va:
        for i in first_tr.get(cn[j], []):
            rows.append({"jenis": "caption identik", "val_image_id": pool.image_id[j], "train_image_id": pool.image_id[i],
                         "skor": 1.0, "caption_val": pool.caption[j], "caption_train": pool.caption[i]})
            exact_pairs.add((j, i))
    # 2) caption sangat mirip (bukan identik)
    Xl = _lex_binary(cn)
    A, B = Xl[va], Xl[tr]
    inter = A @ B.T
    sim = inter / np.maximum(A.sum(1)[:, None] + B.sum(1)[None, :] - inter, 1.0)
    for a, b in zip(*np.where(sim >= args.cap_thr)):
        j, i = va[a], tr[b]
        if (j, i) in exact_pairs:
            continue
        rows.append({"jenis": "caption sangat mirip", "val_image_id": pool.image_id[j], "train_image_id": pool.image_id[i],
                     "skor": float(sim[a, b]), "caption_val": pool.caption[j], "caption_train": pool.caption[i]})
    # 3) gambar mirip / duplikat (embedding CLIP)
    isim = img[va] @ img[tr].T
    for a, b in zip(*np.where(isim >= args.img_thr)):
        j, i = va[a], tr[b]
        rows.append({"jenis": "gambar mirip/duplikat (cos CLIP)", "val_image_id": pool.image_id[j],
                     "train_image_id": pool.image_id[i], "skor": float(isim[a, b]),
                     "caption_val": pool.caption[j], "caption_train": pool.caption[i]})
    # 4) duplikat byte-identik (md5) bila folder images ada
    img_dir = os.path.join(args.data_dir, "images") if args.data_dir else None
    if img_dir and os.path.isdir(img_dir):
        def md5(iid):
            p = os.path.join(img_dir, f"{iid}.jpg")
            return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None
        h_tr = {}
        for i in tr:
            h = md5(pool.image_id[i])
            if h:
                h_tr.setdefault(h, []).append(i)
        for j in va:
            h = md5(pool.image_id[j])
            for i in h_tr.get(h, []) if h else []:
                rows.append({"jenis": "gambar byte-identik (md5)", "val_image_id": pool.image_id[j],
                             "train_image_id": pool.image_id[i], "skor": 1.0,
                             "caption_val": pool.caption[j], "caption_train": pool.caption[i]})
    return pd.DataFrame(rows, columns=["jenis", "val_image_id", "train_image_id", "skor", "caption_val", "caption_train"])


# --------------------------------------------------------------------------- main
def synthetic(n=700, d=64, seed=0):
    rng = np.random.default_rng(seed)
    sizes = {"kuliner": 300, "tarian": 200, "upacara": 120, "alat musik": 50, "lain-lain": n - 670}
    cat = np.concatenate([[k] * v for k, v in sizes.items()])
    centers = {k: l2norm(rng.normal(size=d)) for k in sizes}
    img = l2norm(np.stack([centers[c] * 1.0 + rng.normal(size=d) * 0.9 for c in cat]))
    raw = l2norm(img + rng.normal(size=img.shape) * 1.1)
    ens = l2norm(img + rng.normal(size=img.shape) * 1.0)
    mt = l2norm(img + rng.normal(size=img.shape) * 1.2)
    split = np.array(["train"] * (n - 80) + ["val"] * 80)
    caps = [f"{c} contoh nomor {i}" for i, c in enumerate(cat)]
    for k in range(10):  # 10 caption identik train-val, gambar val duplikat gambar train
        j = n - 80 + k
        caps[j] = caps[k]
        img[j] = img[k]
        raw[j] = raw[k]
    pool = pd.DataFrame({"image_id": [f"syn_{i:04d}" for i in range(n)], "caption": caps,
                         "split": split, "kategori": cat})
    return pool, l2norm(img), candidates_from(raw, ens, mt)


def main():
    ap = argparse.ArgumentParser(description="M4 - random vs grouped split + leakage (CPU, frozen)")
    ap.add_argument("--data_dir", default="bundle-mahasiswa", help="Folder berisi train.csv, val.csv, images/")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--out_dir", default="outputs_m4")
    ap.add_argument("--caption_col", default=None)
    ap.add_argument("--group_col", default=None, help="Kolom kategori hasil audit (disarankan)")
    ap.add_argument("--min_group", type=int, default=50, help="Kelompok lebih kecil digabung (>= --gallery)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--mapk", type=int, default=10, help="K untuk mAP@K (samakan dengan M1)")
    ap.add_argument("--gallery", type=int, default=50, help="Ukuran gallery seragam untuk pembanding")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--cap_thr", type=float, default=0.8, help="Ambang Jaccard kata caption 'sangat mirip' (leksikal)")
    ap.add_argument("--img_thr", type=float, default=0.98, help="Ambang cosine gambar 'mirip/duplikat'")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--inspect", action="store_true", help="Hanya tampilkan kolom dan sebaran kategori")
    ap.add_argument("--selftest", action="store_true", help="Uji logika dengan data sintetis (bukan hasil nyata)")
    args = ap.parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    if args.selftest:
        pool, img, cands = synthetic()
        cat_src = "sintetis"
        args.out_dir = os.path.join(args.out_dir, "_selftest")
        args.data_dir = None
        log("*** SELFTEST: data sintetis, angka di bawah BUKAN hasil kelompok ***")
    else:
        pool, ccol, cat_src = load_pool(args.data_dir, args.caption_col, args.group_col)
        log(f"Kolom caption: {ccol} | kategori dari: {cat_src}")
        log(f"Baris: train={int((pool.split == 'train').sum())}, val={int((pool.split == 'val').sum())}, total={len(pool)}")
        log("Sebaran kategori (bandingkan dengan audit M1, mis. kuliner 38,3%):")
        log((pool["kategori"].value_counts(normalize=True) * 100).round(1).to_string())
        if args.inspect:
            log("Kolom train.csv/val.csv:", list(pool.columns))
            return
        img, cands = build_embeddings(pool, args)

    os.makedirs(args.out_dir, exist_ok=True)
    groups, merged_from = merge_small_groups(pool["kategori"], args.min_group)
    log(f"Kelompok grouped split: {pd.Series(groups).value_counts().to_dict()} (digabung dari: {merged_from})")
    df = run_core(img, cands, pool, groups, args)
    summ = summarize(df, args)
    per_group = df[df.skema == "grouped"][["lipatan_atau_kelompok", "n_heldout", "sistem_terpilih",
                                           "teks_ID->gambar R@1", "teks_ID->gambar R@5", "teks_ID->gambar R@10",
                                           f"teks_ID->gambar mAP@{args.mapk}", "gambar->teks_ID R@1"]]
    leak = leakage_trainval(pool, img, cands["M1_mentah"], args)

    df.round(4).to_csv(os.path.join(args.out_dir, "hasil_per_lipatan.csv"), index=False)
    summ.round(4).to_csv(os.path.join(args.out_dir, "ringkasan_split.csv"), index=False)
    per_group.round(4).to_csv(os.path.join(args.out_dir, "per_kategori_grouped.csv"), index=False)
    leak.round(4).to_csv(os.path.join(args.out_dir, "leakage_train_val.csv"), index=False)
    counts = leak["jenis"].value_counts().to_dict()
    meta = {"image_model": IMG_MODEL, "text_model": TXT_MODEL, "mt_model": MT_MODEL, "templates_B": TEMPLATES_B,
            "kandidat": list(cands), "seeds": args.seeds, "mapk": args.mapk, "gallery_seragam": args.gallery,
            "min_group": args.min_group, "kategori_sumber": cat_src, "ambang_caption": args.cap_thr,
            "ambang_gambar": args.img_thr, "n_pool": len(pool), "kelompok": pd.Series(groups).value_counts().to_dict(),
            "leakage_train_val": counts, "split_dipakai": "train+val (test privat TIDAK disentuh)",
            "selftest": bool(args.selftest), "python": platform.python_version(),
            "wall_time_sec": round(time.time() - t0, 1)}
    with open(os.path.join(args.out_dir, "run_meta_m4.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    show = ["skema", "n_heldout", "teks_ID->gambar R@1", "teks_ID->gambar R@5", "teks_ID->gambar R@10",
            f"teks_ID->gambar mAP@{args.mapk}", f"teks_ID->gambar R@1 (gallery={args.gallery})",
            "optimisme_R@1", "regret_R@1", "dup_caption_mirip"]
    log("\nRINGKASAN (persen / poin):")
    log(summ[show].round(2).to_string(index=False))
    log("\nLEAKAGE train-val:", counts if counts else "tidak ada temuan pada ambang ini")
    log(f"Selesai {meta['wall_time_sec']} dtk -> {args.out_dir}")
    if not args.selftest:
        log("\nPENGINGAT: centang 'tidak ada penyetelan yang melihat val' HANYA bila benar. "
            "Di M2 Varian B dipilih dengan melihat val; tuliskan apa adanya.")


if __name__ == "__main__":
    main()
