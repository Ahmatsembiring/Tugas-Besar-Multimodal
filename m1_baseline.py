#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M1 - Baseline cross-modal retrieval SEA-VL (Indonesian subset)
Kelompok T04 "Pasti Lulus" - IF25-40304 Pembelajaran Mesin Multimodal

Alur: baca train.csv/val.csv -> embed gambar & caption (encoder BEKU/frozen)
      -> cosine similarity -> peringkat -> Recall@1/5/10 & mAP@K, 4 arah.

Prinsip:
  * Encoder tidak dilatih (frozen). Hanya inferensi.
  * Semua embedding di-cache (.npy) supaya M2 tidak mengulang kerja mahal.
  * Angka metrik HANYA dari val.csv.
  * Contoh query untuk ditampilkan diambil dari TRAIN (hindari leakage ke val).
  * Jalan di CPU, tanpa GPU.

Model (multilingual CLIP, ringan untuk CPU, satu ruang embedding bersama):
  - Gambar      : clip-ViT-B-32                     (image encoder OpenAI CLIP)
  - Teks ID/EN  : clip-ViT-B-32-multilingual-v1     (teks 50+ bahasa, sejajar CLIP)
Keduanya menghasilkan vektor 512-dim di ruang yang sama, jadi gambar, teks
Indonesia, dan teks Inggris bisa dibandingkan langsung dengan cosine.

Jalankan:
  python m1_baseline.py --data_dir "PATH/bundle-mahasiswa" --seed 0
  python m1_baseline.py --data_dir "PATH/bundle-mahasiswa" --inspect   # cek kolom dulu

Atribusi & Lisensi Data:
  Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan
  dari SEACrowd/sea-vl_crowdsourcing, lisensi CC BY-SA 4.0
  (https://creativecommons.org/licenses/by-sa/4.0/).
  Sitasi: Cahyawijaya et al. (2025), "Crowdsource, Crawl, or Generate? Creating
  SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia", ACL.
  Artefak turunan yang dibagikan memakai lisensi yang sama (CC BY-SA 4.0).
"""
import argparse, os, sys, json, time, platform
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 0. KONFIG kolom. Script mencoba deteksi otomatis; kalau salah, isi manual di
#    bawah ini (lihat hasil --inspect) lalu jalankan lagi.
# ----------------------------------------------------------------------------
COL = {
    "id_text": None,    # kolom caption Bahasa Indonesia (mis. "caption")
    "en_text": None,    # kolom caption Bahasa Inggris  (mis. "caption_en")
    "image":   None,    # kolom nama/berkas gambar       (mis. "image" / "image_id")
}
ID_CAND  = ["caption", "caption_id", "caption_ind", "caption_indonesia", "text_id",
            "caption_local", "local_caption", "caption_ori", "text_ind"]
EN_CAND  = ["caption_en", "caption_eng", "caption_english", "english_caption",
            "text_en", "en_caption", "caption_translated", "translation", "caption_en_mt"]
IMG_CAND = ["image", "image_path", "filename", "file", "img", "image_file",
            "path", "image_id", "img_path", "image_name"]
IMG_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".JPG", ".JPEG", ".PNG", ".WEBP"]

IMG_MODEL = "clip-ViT-B-32"
TXT_MODEL = "clip-ViT-B-32-multilingual-v1"


# ----------------------------------------------------------------------------
# 1. util
# ----------------------------------------------------------------------------
def log(*a):
    print(*a, flush=True)

def find_images_dir(data_dir):
    for name in ["images", "image", "img", "imgs"]:
        p = os.path.join(data_dir, name)
        if os.path.isdir(p):
            return p
    return data_dir  # fallback: gambar langsung di data_dir

def resolve_image_path(images_dir, key):
    """Dari nilai kolom gambar -> path file nyata. key bisa sudah berekstensi
    atau hanya id. Mendukung gambar di subfolder (cari rekursif bila perlu)."""
    key = str(key).strip()
    p = os.path.join(images_dir, key)
    if os.path.isfile(p):
        return p
    for ext in IMG_EXTS:
        p2 = os.path.join(images_dir, key + ext)
        if os.path.isfile(p2):
            return p2
    return None

def autodetect_columns(df, images_dir):
    cols = {c.lower(): c for c in df.columns}
    def pick(cands):
        for c in cands:
            if c in cols:
                return cols[c]
        return None
    id_c = COL["id_text"] or pick(ID_CAND)
    en_c = COL["en_text"] or pick(EN_CAND)
    img_c = COL["image"]
    if img_c is None:
        # pilih kolom gambar: yang nilainya bisa di-resolve ke file nyata
        best, best_hit = None, -1
        for cand in IMG_CAND:
            real = cols.get(cand)
            if real is None:
                continue
            hit = sum(resolve_image_path(images_dir, v) is not None
                      for v in df[real].head(20))
            if hit > best_hit:
                best, best_hit = real, hit
        img_c = best if best_hit > 0 else None
    return id_c, en_c, img_c

def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------
# 2. encoding + cache
# ----------------------------------------------------------------------------
def encode_texts(model, texts, cache_path, batch=64):
    if os.path.isfile(cache_path):
        log(f"  [cache] {os.path.basename(cache_path)}")
        return np.load(cache_path)
    log(f"  encoding {len(texts)} teks ...")
    emb = model.encode(list(texts), batch_size=batch, show_progress_bar=True,
                       convert_to_numpy=True, normalize_embeddings=True)
    np.save(cache_path, emb)
    return emb

def encode_images(model, paths, cache_path, batch=32):
    if os.path.isfile(cache_path):
        log(f"  [cache] {os.path.basename(cache_path)}")
        return np.load(cache_path)
    from PIL import Image
    log(f"  encoding {len(paths)} gambar ...")
    out = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i+batch]
        imgs = []
        for p in chunk:
            try:
                imgs.append(Image.open(p).convert("RGB"))
            except Exception as e:
                log(f"    ! gagal buka {p}: {e}; pakai gambar kosong")
                imgs.append(Image.new("RGB", (224, 224)))
        emb = model.encode(imgs, batch_size=len(imgs), convert_to_numpy=True,
                           normalize_embeddings=True)
        out.append(emb)
        log(f"    {min(i+batch,len(paths))}/{len(paths)}")
    emb = np.vstack(out)
    np.save(cache_path, emb)
    return emb


# ----------------------------------------------------------------------------
# 3. metrik retrieval (satu pasangan benar per query)
# ----------------------------------------------------------------------------
def rank_of_gt(sims, gt_idx):
    order = np.argsort(-sims, axis=1)
    ranks = np.empty(sims.shape[0], dtype=int)
    for i in range(sims.shape[0]):
        ranks[i] = int(np.where(order[i] == gt_idx[i])[0][0]) + 1
    return ranks, order

def metrics_from_ranks(ranks, ks=(1, 5, 10), k_map=10):
    out = {f"R@{k}": float(np.mean(ranks <= k)) for k in ks}
    ap = np.where(ranks <= k_map, 1.0 / ranks, 0.0)   # AP@K = 1/rank (1 relevan)
    out[f"mAP@{k_map}"] = float(np.mean(ap))
    return out


# ----------------------------------------------------------------------------
# 4. contoh query (dari TRAIN): teks ID -> gambar, top-3 + montase
# ----------------------------------------------------------------------------
def make_examples(train_texts_id, train_img_emb, train_paths, gt_idx, out_dir,
                  seed, n=10, min_fail=2):
    """Pilih 10 contoh yang MEWAKILI rentang perilaku (berhasil / nyaris / gagal),
    bukan hanya yang berhasil maupun hanya yang gagal. Acak dalam tiap kelompok
    dengan seed tetap, jadi reproducible dan tidak di-cherry-pick."""
    sims = l2norm(train_texts_id) @ l2norm(train_img_emb).T
    ranks, order = rank_of_gt(sims, gt_idx)
    rng = np.random.default_rng(seed)
    succ = np.where(ranks == 1)[0]              # peringkat 1 (berhasil)
    near = np.where((ranks >= 2) & (ranks <= 10))[0]  # nyaris (masuk top-10)
    fail = np.where(ranks > 10)[0]              # gagal (di luar top-10)
    for arr in (succ, near, fail):
        rng.shuffle(arr)
    # komposisi target: 3 berhasil, 3 nyaris, 4 gagal (gagal sengaja >= min_fail)
    quota = [("berhasil", succ, 3), ("nyaris", near, 3), ("gagal", fail, 4)]
    chosen, cats = [], {}
    for label, arr, k in quota:
        for q in arr[:k]:
            chosen.append(int(q)); cats[int(q)] = label
    # lengkapi sampai n dari sisa (acak) bila ada kelompok yang kurang
    if len(chosen) < n:
        pool = [int(q) for q in rng.permutation(len(ranks)) if int(q) not in cats]
        for q in pool[:n - len(chosen)]:
            chosen.append(q)
            cats[q] = "berhasil" if ranks[q] == 1 else ("nyaris" if ranks[q] <= 10 else "gagal")
    chosen = chosen[:n]
    # jamin minimal `min_fail` contoh gagal benar-benar tampil
    nfail = sum(cats[q] == "gagal" for q in chosen)
    fi = 0
    while nfail < min_fail and fi < len(fail):
        f = int(fail[fi]); fi += 1
        if f in cats:
            continue
        for j in range(len(chosen) - 1, -1, -1):
            if cats[chosen[j]] == "berhasil":
                del cats[chosen[j]]; chosen[j] = f; cats[f] = "gagal"; break
        nfail = sum(cats[q] == "gagal" for q in chosen)
    # urutkan tampilan: berhasil -> nyaris -> gagal
    order_cat = {"berhasil": 0, "nyaris": 1, "gagal": 2}
    chosen.sort(key=lambda q: (order_cat[cats[q]], ranks[q]))
    return chosen, ranks, order, sims, cats

def save_example_montage(chosen, ranks, order, sims, train_texts_id, train_paths,
                         out_dir, cats):
    from PIL import Image, ImageDraw
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    G = len(train_paths)
    r1 = float(np.mean(ranks == 1)); r5 = float(np.mean(ranks <= 5))
    rows_md = ["| # | Kategori | Query (ID) | Hasil teratas (top-3, nama file) | Benar? | Peringkat GT |",
               "|---|----------|------------|----------------------------------|--------|-------------|"]
    for n, q in enumerate(chosen, 1):
        top3 = order[q][:3]
        correct = "ya" if ranks[q] == 1 else "TIDAK"
        names = [os.path.basename(train_paths[t]) for t in top3]
        qtext = str(train_texts_id[q]).replace("|", "/")[:80]
        rows_md.append(f"| {n} | {cats[q]} | {qtext} | {', '.join(names)} | {correct} | {ranks[q]} |")
        # montase: [GT | top1 | top2 | top3]
        th = 200
        panels, labels = [], []
        def load(p):
            try: return Image.open(p).convert("RGB").resize((th, th))
            except Exception: return Image.new("RGB", (th, th), (220, 220, 220))
        gt_idx_global = q
        panels.append(load(train_paths[gt_idx_global])); labels.append("GT")
        for r, t in enumerate(top3, 1):
            panels.append(load(train_paths[t]))
            labels.append(f"top{r}" + ("*" if t == gt_idx_global else ""))
        W = th * len(panels); canvas = Image.new("RGB", (W, th + 24), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for k, (im, lab) in enumerate(zip(panels, labels)):
            canvas.paste(im, (k * th, 24))
            d.text((k * th + 4, 6), lab, fill=(0, 0, 0))
        d.text((4, th + 6), ("BENAR" if correct == "ya" else "GAGAL") + f" | {qtext[:60]}",
               fill=(0, 0, 0))
        canvas.save(os.path.join(fig_dir, f"contoh_{n:02d}.png"))
    with open(os.path.join(out_dir, "contoh_query_id.md"), "w", encoding="utf-8") as f:
        f.write("# 10 contoh query Indonesia (teks ID -> gambar), split TRAIN\n\n")
        f.write(f"Galeri = {G} gambar train. Train R@1={r1:.3f}, R@5={r5:.3f} "
                f"(lebih rendah dari val karena galeri train jauh lebih besar).\n\n")
        f.write("Contoh dipilih untuk MEWAKILI rentang perilaku (berhasil / nyaris / "
                "gagal), acak dalam tiap kelompok dengan seed tetap -- bukan memilih "
                "hanya yang berhasil, bukan pula hanya yang gagal. Diambil dari train "
                "untuk menghindari leakage ke val. '*' pada montase = posisi gambar GT.\n\n")
        f.write("\n".join(rows_md) + "\n")
    log(f"  contoh -> {out_dir}/contoh_query_id.md  &  figures/contoh_*.png")


# ----------------------------------------------------------------------------
# 5. audit data ringkas (bantu Peran 1) - opsional, murah
# ----------------------------------------------------------------------------
def quick_audit(train, val, out_dir, id_col):
    lines = ["# Audit data ringkas (otomatis)\n"]
    lines.append(f"- Jumlah baris: train={len(train)}, val={len(val)}")
    for name, df in [("train", train), ("val", val)]:
        for cat_col in ["category", "kategori", "cat"]:
            if cat_col in df.columns:
                vc = df[cat_col].value_counts(normalize=True).head(12)
                lines.append(f"\n## Sebaran kategori ({name}, kolom '{cat_col}')")
                for k, v in vc.items():
                    lines.append(f"- {k}: {v*100:.1f}%")
                break
        for loc_col in ["loc", "location", "lokasi"]:
            if loc_col in df.columns:
                vc = df[loc_col].value_counts(normalize=True).head(5)
                lines.append(f"\n## Sebaran lokasi ({name}, kolom '{loc_col}')")
                for k, v in vc.items():
                    lines.append(f"- {k}: {v*100:.1f}%")
                break
    # caption identik train<->val (indikasi leakage teks)
    if id_col in train.columns and id_col in val.columns:
        inter = set(train[id_col].astype(str)) & set(val[id_col].astype(str))
        lines.append(f"\n## Caption ID identik di train & val: {len(inter)}")
    with open(os.path.join(out_dir, "audit_ringkas.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"  audit -> {out_dir}/audit_ringkas.md")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="folder berisi train.csv, val.csv, images/")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k_map", type=int, default=10)
    ap.add_argument("--inspect", action="store_true", help="hanya cek kolom & path, tanpa encoding")
    args = ap.parse_args()

    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    images_dir = find_images_dir(args.data_dir)

    train = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    val   = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    id_c, en_c, img_c = autodetect_columns(train, images_dir)

    log("=" * 60)
    log("Kolom terdeteksi:")
    log(f"  teks ID  : {id_c}")
    log(f"  teks EN  : {en_c}")
    log(f"  gambar   : {img_c}")
    log(f"  images/  : {images_dir}")
    log(f"  kolom csv: {list(train.columns)}")
    log("=" * 60)
    if None in (id_c, en_c, img_c):
        log("!! Ada kolom yang tidak terdeteksi. Buka file ini, isi dict COL di atas "
            "sesuai nama kolom yang benar, lalu jalankan lagi.")
        if args.inspect:
            log("\nContoh 3 baris pertama:")
            log(train.head(3).to_string())
        sys.exit(1)

    # path gambar
    def paths_of(df):
        ps = [resolve_image_path(images_dir, k) for k in df[img_c]]
        miss = [i for i, p in enumerate(ps) if p is None]
        if miss:
            log(f"  ! {len(miss)} gambar tidak ditemukan (contoh baris {miss[:5]})")
        return ps
    train_paths = paths_of(train)
    val_paths   = paths_of(val)

    if args.inspect:
        log("\nContoh 3 baris pertama (train):")
        log(train[[img_c, id_c, en_c]].head(3).to_string())
        log("\nInspect selesai. Kalau kolom & gambar sudah benar, jalankan tanpa --inspect.")
        quick_audit(train, val, args.out_dir, id_c)
        return

    # ---- model (frozen) ----
    t0 = time.time()
    from sentence_transformers import SentenceTransformer
    log("Memuat model (unduh sekali, lalu cache lokal HuggingFace) ...")
    img_model = SentenceTransformer(IMG_MODEL, device="cpu")
    txt_model = SentenceTransformer(TXT_MODEL, device="cpu")
    log(f"  model siap ({time.time()-t0:.1f}s)")

    # ---- encode + cache ----
    log("Encoding VAL ...")
    val_img = encode_images(img_model, val_paths,  os.path.join(args.cache_dir, "val_img.npy"))
    val_tid = encode_texts (txt_model, val[id_c],  os.path.join(args.cache_dir, "val_text_id.npy"))
    val_ten = encode_texts (txt_model, val[en_c],  os.path.join(args.cache_dir, "val_text_en.npy"))
    log("Encoding TRAIN (untuk contoh) ...")
    tr_img  = encode_images(img_model, train_paths, os.path.join(args.cache_dir, "train_img.npy"))
    tr_tid  = encode_texts (txt_model, train[id_c], os.path.join(args.cache_dir, "train_text_id.npy"))

    # ---- 4 arah pada VAL (GT = diagonal) ----
    N = len(val)
    gt = np.arange(N)
    directions = {
        "gambar->teks ID": (val_img, val_tid),
        "gambar->teks EN": (val_img, val_ten),
        "teks ID->gambar": (val_tid, val_img),
        "teks EN->gambar": (val_ten, val_img),
    }
    rows = []
    for name, (q, g) in directions.items():
        sims = l2norm(q) @ l2norm(g).T
        ranks, _ = rank_of_gt(sims, gt)
        m = metrics_from_ranks(ranks, k_map=args.k_map)
        rows.append({"Arah": name, **{k: round(v, 4) for k, v in m.items()}})
        log(f"  {name:18s} R@1={m['R@1']:.3f} R@5={m['R@5']:.3f} "
            f"R@10={m['R@10']:.3f} mAP@{args.k_map}={m[f'mAP@{args.k_map}']:.4f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out_dir, "metrics_val.csv"), index=False)

    def df_to_md(df):
        cols = list(df.columns)
        out = ["| " + " | ".join(cols) + " |",
               "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in df.iterrows():
            out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(out)

    # language gap = R@1(EN) - R@1(ID) pada arah yang sama
    gap_i2t = res.loc[res.Arah == "gambar->teks EN", "R@1"].iloc[0] - \
              res.loc[res.Arah == "gambar->teks ID", "R@1"].iloc[0]
    gap_t2i = res.loc[res.Arah == "teks EN->gambar", "R@1"].iloc[0] - \
              res.loc[res.Arah == "teks ID->gambar", "R@1"].iloc[0]

    with open(os.path.join(args.out_dir, "metrics_val.md"), "w", encoding="utf-8") as f:
        f.write(f"# Hasil VAL (seed={args.seed}, N={N}, CPU)\n\n")
        f.write(df_to_md(res) + "\n\n")
        f.write(f"Random baseline R@1 = 1/N = {1/N:.4f}\n\n")
        f.write(f"Language gap R@1 (gambar->teks): EN-ID = {gap_i2t:+.4f}\n\n")
        f.write(f"Language gap R@1 (teks->gambar): EN-ID = {gap_t2i:+.4f}\n")

    # ---- contoh dari TRAIN ----
    log("Membuat 10 contoh query (train) ...")
    chosen, tr_ranks, tr_order, tr_sims, tr_cats = make_examples(
        tr_tid, tr_img, train_paths, np.arange(len(train)), args.out_dir, args.seed)
    save_example_montage(chosen, tr_ranks, tr_order, tr_sims, train[id_c].values,
                         train_paths, args.out_dir, tr_cats)

    quick_audit(train, val, args.out_dir, id_c)

    # ---- meta reproduksi ----
    meta = {
        "seed": args.seed, "N_val": int(N), "N_train": int(len(train)),
        "image_model": IMG_MODEL, "text_model": TXT_MODEL,
        "columns": {"id_text": id_c, "en_text": en_c, "image": img_c},
        "k_map": args.k_map,
        "device": "cpu",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "wall_time_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    log(f"Selesai dalam {meta['wall_time_sec']}s. Semua hasil di '{args.out_dir}/', cache di '{args.cache_dir}/'.")


if __name__ == "__main__":
    main()
