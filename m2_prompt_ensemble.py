#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M2 - Pendekatan (b): prompt ensemble berbahasa Indonesia (+ terjemahan).
Kelompok T04 "Pasti Lulus" - IF25-40304 Pembelajaran Mesin Multimodal.

Konsisten dengan proposal M0 & kesimpulan M1. Protokol identik M1:
split val, metrik (R@1/5/10, mAP@10), seed 0. Encoder BEKU (0 parameter dilatih).

Ide: encoder gambar & teks TETAP sama seperti M1. Yang diubah hanya cara teks
Indonesia dibungkus sebelum disematkan:
  - Baseline M1 : caption ID apa adanya (dari cache M1).
  - Varian A    : prompt ensemble set templat 1 (rata-rata embedding beberapa templat).
  - Varian B    : prompt ensemble set templat 2 (templat kontekstual Indonesia).
  - Komponen +T : terjemahan ID->EN lalu disematkan, DIFUSI dengan ensemble (ablation).
Embedding GAMBAR dan teks EN diambil dari cache M1 (tidak dihitung ulang).
Arah EN tidak diubah -> jadi "langit-langit" pembanding; gap = R@1(EN) - R@1(ID).

Jalankan:
  pip install -r requirements_m2.txt   (sentencepiece, sacremoses untuk terjemahan)
  python m2_prompt_ensemble.py --data_dir "bundle-mahasiswa" --cache_dir cache --seed 0
  # tanpa komponen terjemahan (lebih cepat, tanpa unduh model MT):
  python m2_prompt_ensemble.py --data_dir "bundle-mahasiswa" --cache_dir cache --no_translate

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

IMG_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".JPG", ".JPEG", ".PNG", ".WEBP"]
ID_CAND  = ["caption_id", "caption", "caption_ind", "text_id"]
EN_CAND  = ["caption_en", "caption_eng", "english_caption", "text_en"]
IMG_CAND = ["image_id", "file", "image", "filename", "img", "image_file", "path"]

TXT_MODEL = "clip-ViT-B-32-multilingual-v1"
IMG_MODEL = "clip-ViT-B-32"
MT_MODEL  = "Helsinki-NLP/opus-mt-id-en"

# Set templat ditetapkan DI MUKA (hipotesis), bukan dipilih dari hasil val.
# {c} = caption asli. Templat "{c}" sendiri = identitas (seperti baseline).
TEMPLATES_A = ["{c}", "foto {c}", "sebuah foto yang menunjukkan {c}"]
TEMPLATES_B = ["{c}", "foto {c} di Indonesia", "gambar {c}", "{c}, budaya Indonesia"]

def log(*a): print(*a, flush=True)

def find_images_dir(d):
    for n in ["images", "image", "img", "imgs"]:
        p = os.path.join(d, n)
        if os.path.isdir(p): return p
    return d

def resolve_image_path(images_dir, key):
    key = str(key).strip()
    p = os.path.join(images_dir, key)
    if os.path.isfile(p): return p
    for ext in IMG_EXTS:
        q = os.path.join(images_dir, key + ext)
        if os.path.isfile(q): return q
    return None

def autodetect(df, images_dir):
    cols = {c.lower(): c for c in df.columns}
    def pick(c):
        for x in c:
            if x in cols: return cols[x]
        return None
    idc, enc = pick(ID_CAND), pick(EN_CAND)
    imgc, best = None, -1
    for cand in IMG_CAND:
        real = cols.get(cand)
        if real is None: continue
        hit = sum(resolve_image_path(images_dir, v) is not None for v in df[real].head(20))
        if hit > best: imgc, best = real, hit
    return idc, enc, (imgc if best > 0 else None)

def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

def rank_of_gt(sims, gt):
    order = np.argsort(-sims, axis=1)
    r = np.empty(sims.shape[0], dtype=int)
    for i in range(sims.shape[0]):
        r[i] = int(np.where(order[i] == gt[i])[0][0]) + 1
    return r

def four_dir_metrics(img, tid, ten, k_map=10):
    N = img.shape[0]; gt = np.arange(N)
    dirs = {"G->ID": (img, tid), "G->EN": (img, ten),
            "ID->G": (tid, img), "EN->G": (ten, img)}
    out = {}
    for name, (q, g) in dirs.items():
        sims = l2norm(q) @ l2norm(g).T
        r = rank_of_gt(sims, gt)
        out[name] = {"R@1": float(np.mean(r <= 1)), "R@5": float(np.mean(r <= 5)),
                     "R@10": float(np.mean(r <= 10)),
                     f"mAP@{k_map}": float(np.mean(np.where(r <= k_map, 1.0/r, 0.0)))}
    return out

def ensemble_embed(encoder, captions, templates):
    """Rata-rata embedding beberapa templat per caption, lalu L2-normalisasi."""
    flat = [t.format(c=str(c)) for c in captions for t in templates]
    emb = encoder.encode(flat, batch_size=64, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)
    emb = emb.reshape(len(captions), len(templates), -1).mean(axis=1)
    return l2norm(emb)

def fuse(a, b):
    return l2norm(l2norm(a) + l2norm(b))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--out_dir", default="outputs_m2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k_map", type=int, default=10)
    ap.add_argument("--no_translate", action="store_true", help="lewati komponen terjemahan")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True); os.makedirs(args.cache_dir, exist_ok=True)
    km = f"mAP@{args.k_map}"

    images_dir = find_images_dir(args.data_dir)
    val = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    idc, enc, imgc = autodetect(val, images_dir)
    log(f"Kolom: id={idc} en={enc} img={imgc} | N={len(val)}")
    if None in (idc, enc, imgc): log("!! kolom tak terdeteksi"); sys.exit(1)

    from sentence_transformers import SentenceTransformer
    txt = SentenceTransformer(TXT_MODEL, device="cpu")

    # ---- gambar & baseline teks: pakai cache M1 bila ada ----
    def load_or(path, fn):
        if os.path.isfile(path):
            log(f"  [cache] {os.path.basename(path)}"); return np.load(path)
        log(f"  (hitung) {os.path.basename(path)}"); e = fn(); np.save(path, e); return e
    val_img = load_or(os.path.join(args.cache_dir, "val_img.npy"),
                      lambda: _enc_images(args, val, imgc, images_dir))
    base_tid = load_or(os.path.join(args.cache_dir, "val_text_id.npy"),
                       lambda: txt.encode(list(val[idc]), convert_to_numpy=True, normalize_embeddings=True))
    base_ten = load_or(os.path.join(args.cache_dir, "val_text_en.npy"),
                       lambda: txt.encode(list(val[enc]), convert_to_numpy=True, normalize_embeddings=True))
    val_img, base_tid, base_ten = l2norm(val_img), l2norm(base_tid), l2norm(base_ten)

    t0 = time.time()
    # ---- varian ensemble (hanya teks ID yang berubah; EN = baseline) ----
    log("Prompt ensemble A ..."); tA0 = time.time()
    tidA = ensemble_embed(txt, val[idc], TEMPLATES_A); tA = time.time() - tA0
    log("Prompt ensemble B ..."); tB0 = time.time()
    tidB = ensemble_embed(txt, val[idc], TEMPLATES_B); tB = time.time() - tB0

    rows = [("Baseline M1 (caption apa adanya)", four_dir_metrics(val_img, base_tid, base_ten, args.k_map)),
            ("Varian A: ensemble templat-1",      four_dir_metrics(val_img, tidA, base_ten, args.k_map)),
            ("Varian B: ensemble templat-2",      four_dir_metrics(val_img, tidB, base_ten, args.k_map))]
    costs = [{"Konfigurasi": "Baseline M1", "Waktu": "(cache M1)", "Dilatih": 0, "Kompleksitas": "rendah"},
             {"Konfigurasi": "Varian A (ensemble x%d)" % len(TEMPLATES_A),
              "Waktu": f"{tA:.1f}s (teks saja)", "Dilatih": 0, "Kompleksitas": "rendah (bungkus templat)"},
             {"Konfigurasi": "Varian B (ensemble x%d)" % len(TEMPLATES_B),
              "Waktu": f"{tB:.1f}s (teks saja)", "Dilatih": 0, "Kompleksitas": "rendah (bungkus templat)"}]

    # ---- komponen terjemahan + ablation ----
    tid_tr = None
    if not args.no_translate:
        try:
            log("Menerjemahkan ID->EN (unduh/model MT sekali) ...")
            tmt0 = time.time()
            # panggil MarianMT langsung (pipeline "translation" sudah dihapus di transformers baru)
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            tok_mt = AutoTokenizer.from_pretrained(MT_MODEL)
            mt = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL); mt.eval()
            caps = [str(c) for c in val[idc]]
            trans = []
            for i in range(0, len(caps), 16):
                batch = caps[i:i+16]
                enc_mt = tok_mt(batch, return_tensors="pt", padding=True,
                                truncation=True, max_length=128)
                with torch.no_grad():
                    gen = mt.generate(**enc_mt, max_length=128, num_beams=2)
                trans += tok_mt.batch_decode(gen, skip_special_tokens=True)
                log(f"    terjemah {min(i+16,len(caps))}/{len(caps)}")
            tid_tr = l2norm(txt.encode(trans, convert_to_numpy=True, normalize_embeddings=True))
            t_mt = time.time() - tmt0
            # simpan hasil terjemahan untuk audit
            pd.DataFrame({"caption_id": caps, "terjemahan_en": trans}).to_csv(
                os.path.join(args.out_dir, "terjemahan_val.csv"), index=False)
            rows.append(("Varian B + terjemahan (fusi)",
                         four_dir_metrics(val_img, fuse(tidB, tid_tr), base_ten, args.k_map)))
            costs.append({"Konfigurasi": "+ terjemahan (opus-mt-id-en)",
                          "Waktu": f"{t_mt:.1f}s + unduh ~300MB", "Dilatih": 0,
                          "Kompleksitas": "sedang (model MT tambahan)"})
        except Exception as e:
            log(f"  ! terjemahan dilewati (error): {repr(e)[:160]}")
            tid_tr = None

    # ---- tabel perbandingan 4 arah ----
    def flat(m):
        d = {}
        for dr in ["G->ID", "G->EN", "ID->G", "EN->G"]:
            for k in ["R@1", "R@5", "R@10", km]:
                d[f"{dr} {k}"] = round(m[dr][k], 4)
        d["gap R@1 (EN-ID, teks->G)"] = round(m["EN->G"]["R@1"] - m["ID->G"]["R@1"], 4)
        d["gap R@1 (EN-ID, G->teks)"] = round(m["G->EN"]["R@1"] - m["G->ID"]["R@1"], 4)
        return d
    df = pd.DataFrame([{"Konfigurasi": lbl, **flat(m)} for lbl, m in rows])
    df.to_csv(os.path.join(args.out_dir, "perbandingan.csv"), index=False)

    def df_to_md(d):
        cols = list(d.columns)
        o = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"]*len(cols)) + "|"]
        for _, r in d.iterrows():
            o.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(o)

    base_gap = df.iloc[0]["gap R@1 (EN-ID, teks->G)"]
    with open(os.path.join(args.out_dir, "perbandingan.md"), "w", encoding="utf-8") as f:
        f.write(f"# M2 (b) prompt ensemble - perbandingan VAL (seed {args.seed}, N={len(val)})\n\n")
        f.write("Baris pertama = baseline M1. Arah EN tidak diubah (langit-langit). "
                "gap kecil = language gap menyempit.\n\n")
        f.write(df_to_md(df) + "\n\n")
        f.write(f"Gap baseline (teks->G) = {base_gap:.4f}. "
                "Bandingkan kolom gap tiap varian terhadap ini.\n")

    # ---- tabel ablation (komponen A=prompt ensemble, B=terjemahan) pada ID->G R@1 ----
    base_r1 = rows[0][1]["ID->G"]["R@1"]
    abl = [("baseline (A off, B off)", base_r1)]
    abl.append(("A on (ensemble templat-1), B off", rows[1][1]["ID->G"]["R@1"]))
    if tid_tr is not None:
        r_bonly = four_dir_metrics(val_img, tid_tr, base_ten, args.k_map)["ID->G"]["R@1"]
        r_ab    = four_dir_metrics(val_img, fuse(tidA, tid_tr), base_ten, args.k_map)["ID->G"]["R@1"]
        abl.append(("A off, B on (terjemahan saja)", r_bonly))
        abl.append(("A on + B on (fusi)", r_ab))
    adf = pd.DataFrame([{"Konfigurasi": k, "R@1 (ID->G)": round(v, 4),
                         "Selisih vs baseline": round(v - base_r1, 4)} for k, v in abl])
    adf.to_csv(os.path.join(args.out_dir, "ablation.csv"), index=False)
    with open(os.path.join(args.out_dir, "ablation.md"), "w", encoding="utf-8") as f:
        f.write("# Ablation (A = prompt ensemble, B = terjemahan) pada ID->G R@1\n\n")
        f.write(df_to_md(adf) + "\n")

    pd.DataFrame(costs).to_csv(os.path.join(args.out_dir, "biaya.csv"), index=False)
    with open(os.path.join(args.out_dir, "run_meta_m2.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "N_val": len(val), "k_map": args.k_map, "device": "cpu",
                   "text_model": TXT_MODEL, "mt_model": (None if args.no_translate else MT_MODEL),
                   "templates_A": TEMPLATES_A, "templates_B": TEMPLATES_B,
                   "python": platform.python_version(),
                   "wall_time_sec": round(time.time() - t0, 1)}, f, indent=2, ensure_ascii=False)
    log(f"Selesai {time.time()-t0:.1f}s. Lihat {args.out_dir}/perbandingan.md & ablation.md")

def _enc_images(args, val, imgc, images_dir):
    """Encode gambar val bila cache M1 tak ada (fallback)."""
    from sentence_transformers import SentenceTransformer
    from PIL import Image
    im = SentenceTransformer(IMG_MODEL, device="cpu")
    paths = [resolve_image_path(images_dir, k) for k in val[imgc]]
    out = []
    for i in range(0, len(paths), 32):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i+32]]
        out.append(im.encode(imgs, convert_to_numpy=True, normalize_embeddings=True))
    return np.vstack(out)

if __name__ == "__main__":
    main()
