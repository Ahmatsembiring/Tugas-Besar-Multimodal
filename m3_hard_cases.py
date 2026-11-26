#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3 - Uji kasus sulit, etika, dan atribusi.
Kelompok T04 "Pasti Lulus" - IF25-40304 Pembelajaran Mesin Multimodal.

Menguji sistem dari M2 pada lima kasus sulit (negasi, atribut, relasi, penanda
budaya). Tiap gambar punya query BENAR vs PENGECOH yang kata-katanya hampir
sama. Dilaporkan probabilitas tiap kandidat (softmax atas cosine similarity).

Dua konfigurasi dijalankan agar analisis jujur:
  * "best"     = Varian B M2: prompt ensemble templat-2 + terjemahan ID->EN, fusi.
                 (Ini sistem TERBAIK M2, dipakai sebagai hasil utama.)
  * "ensemble" = Varian B tanpa terjemahan (ablation; isolasi efek MT).
Untuk tiap konfigurasi juga diukur cosine(query_benar, query_pengecoh):
seberapa terpisah kedua kandidat di ruang embedding teks. Bila mendekati 1.0,
encoder nyaris tidak membedakan kedua makna -- kegagalan representasi, bukan
sekadar peringkat.

Atribusi data:
  Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id),
  diturunkan dari SEACrowd/sea-vlcrowdsourcing, lisensi CC BY-SA 4.0
  (creativecommons.org/licenses/by-sa/4.0). Sitasi: Cahyawijaya et al. (2025),
  "Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural
  Vision-Language Dataset for Southeast Asia", ACL.
  Kode dan hasil turunan ini memakai lisensi yang sama: CC BY-SA 4.0.

Jalankan:
  python m3_hard_cases.py --data_dir "bundle-mahasiswa" --out_dir "outputs_m3"
"""
import argparse, os, sys, json
import numpy as np
import pandas as pd

IMG_MODEL = "clip-ViT-B-32"
TXT_MODEL = "clip-ViT-B-32-multilingual-v1"
MT_MODEL  = "Helsinki-NLP/opus-mt-id-en"
TEMPLATES_B = ["{c}", "foto {c} di Indonesia", "gambar {c}", "{c}, budaya Indonesia"]

# Lima kasus sulit. `correct` = deskripsi yang sesuai gambar; `distractor` =
# edit minimal yang mengubah makna; `single_object` = gist tanpa detail.
CASES = [
    dict(image_id="svl_140083990", case_type="negasi",
         note="Nasi padang DENGAN perkedel vs TANPA perkedel",
         correct="nasi padang dengan perkedel kentang",
         distractor="nasi padang tanpa perkedel kentang",
         single_object="nasi padang"),
    dict(image_id="svl_144424965", case_type="atribut",
         note="Topeng MERAH vs BIRU (tari topeng Betawi)",
         correct="tari topeng betawi dengan topeng berwarna merah",
         distractor="tari topeng betawi dengan topeng berwarna biru",
         single_object="tari topeng"),
    dict(image_id="svl_140084397", case_type="relasi",
         note="Berfoto di DEPAN vs di BELAKANG candi Borobudur",
         correct="penari gambyong berfoto di depan candi borobudur",
         distractor="penari gambyong berfoto di belakang candi borobudur",
         single_object="penari gambyong"),
    dict(image_id="svl_140084452", case_type="penanda budaya",
         note="Sate ayam khas MADURA vs khas PONOROGO",
         correct="sate ayam khas madura dengan lontong dan bumbu kacang",
         distractor="sate ayam khas ponorogo dengan lontong dan bumbu kacang",
         single_object="sate ayam"),
    dict(image_id="svl_140084508", case_type="relasi",
         note="Berfoto di DEPAN vs di BELAKANG Kawah Putih",
         correct="dua orang berfoto di depan kawah putih",
         distractor="dua orang berfoto di belakang kawah putih",
         single_object="kawah putih"),
]


def log(*a):
    print(*a, flush=True)


def l2norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def softmax(logits):
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / e.sum()


def resolve_image(images_dir, image_id, df):
    row = df[df["image_id"] == image_id]
    if len(row):
        p = os.path.join(os.path.dirname(images_dir), row.iloc[0]["file"])
        if os.path.isfile(p):
            return p
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        p = os.path.join(images_dir, image_id + ext)
        if os.path.isfile(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="bundle-mahasiswa")
    ap.add_argument("--out_dir", default="outputs_m3")
    ap.add_argument("--tau", type=float, default=0.05,
                    help="suhu softmax atas cosine (argmax tidak terpengaruh)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    images_dir = os.path.join(args.data_dir, "images")
    df = pd.concat([pd.read_csv(os.path.join(args.data_dir, "train.csv")),
                    pd.read_csv(os.path.join(args.data_dir, "val.csv"))],
                   ignore_index=True)

    from sentence_transformers import SentenceTransformer
    from PIL import Image
    log("Memuat model gambar & teks (beku) ...")
    img_model = SentenceTransformer(IMG_MODEL, device="cpu")
    txt_model = SentenceTransformer(TXT_MODEL, device="cpu")

    # terjemahan (untuk konfigurasi "best")
    import torch
    from transformers import MarianTokenizer, MarianMTModel
    log(f"Memuat model terjemahan {MT_MODEL} ...")
    tok_mt = MarianTokenizer.from_pretrained(MT_MODEL)
    mt = MarianMTModel.from_pretrained(MT_MODEL); mt.eval()

    def translate(texts):
        out = []
        for i in range(0, len(texts), 8):
            b = texts[i:i+8]
            enc = tok_mt(b, return_tensors="pt", padding=True,
                         truncation=True, max_length=128)
            with torch.no_grad():
                gen = mt.generate(**enc, max_length=128, num_beams=2)
            out += tok_mt.batch_decode(gen, skip_special_tokens=True)
        return out

    def embed_ensemble(text):
        flats = [t.format(c=text) for t in TEMPLATES_B]
        emb = txt_model.encode(flats, convert_to_numpy=True,
                               normalize_embeddings=True, show_progress_bar=False)
        return l2norm(emb.mean(axis=0, keepdims=True))[0]

    def embed_best(text, en):
        e_id = embed_ensemble(text)
        e_en = txt_model.encode([en], convert_to_numpy=True,
                                normalize_embeddings=True,
                                show_progress_bar=False)[0]
        return l2norm((e_id + e_en).reshape(1, -1))[0]

    results = []
    detail = []
    for c in CASES:
        path = resolve_image(images_dir, c["image_id"], df)
        if path is None:
            log(f"  ! gambar tak ditemukan: {c['image_id']}"); continue
        img = Image.open(path).convert("RGB")
        e_img = img_model.encode([img], convert_to_numpy=True,
                                 normalize_embeddings=True,
                                 show_progress_bar=False)[0]
        e_img = l2norm(e_img)

        texts = [c["correct"], c["distractor"], c["single_object"]]
        ens = translate(texts)

        for cfg in ["best", "ensemble"]:
            embs = np.vstack([embed_best(t, e) if cfg == "best" else embed_ensemble(t)
                              for t, e in zip(texts, ens)])
            sims = (embs @ e_img).ravel()
            p2 = softmax(sims[:2] / args.tau)
            p3 = softmax(sims / args.tau)
            qcos = float(l2norm(embs[0]) @ l2norm(embs[1]))  # keterpisahan kandidat
            results.append(dict(
                konfigurasi=cfg, image_id=c["image_id"], case_type=c["case_type"],
                note=c["note"], query_benar=c["correct"], query_pengecoh=c["distractor"],
                query_objek_tunggal=c["single_object"],
                sim_benar=round(float(sims[0]), 4),
                sim_pengecoh=round(float(sims[1]), 4),
                sim_objek=round(float(sims[2]), 4),
                margin=round(float(sims[0] - sims[1]), 4),
                P_benar=round(float(p2[0]), 4), P_pengecoh=round(float(p2[1]), 4),
                lolos=bool(np.argmax(sims[:2]) == 0),
                P3_benar=round(float(p3[0]), 4), P3_objek=round(float(p3[2]), 4),
                gist_menang=bool(sims[2] > sims[0]),
                qcos_benar_pengecoh=round(qcos, 4),
            ))
        detail.append(dict(image_id=c["image_id"], case_type=c["case_type"],
                           terjemahan_en=ens))
        b = [r for r in results if r["image_id"] == c["image_id"]]
        bb = {r["konfigurasi"]: r for r in b}
        log(f"  [{c['case_type']:14s}] {c['image_id']}  "
            f"best: {'LOLOS' if bb['best']['lolos'] else 'GAGAL'} "
            f"(margin {bb['best']['margin']:+.4f}) | "
            f"ensemble: {'LOLOS' if bb['ensemble']['lolos'] else 'GAGAL'} "
            f"(margin {bb['ensemble']['margin']:+.4f})")

    res = pd.DataFrame(results)
    res.to_csv(os.path.join(args.out_dir, "uji_kasus_sulit.csv"), index=False)

    # ringkasan per konfigurasi x jenis
    summ = (res.groupby(["konfigurasi", "case_type"])
            .agg(n=("lolos", "size"), lolos=("lolos", "sum"),
                 margin_mean=("margin", "mean"), qcos_mean=("qcos_benar_pengecoh", "mean"))
            .reset_index())
    summ["lolos"] = summ["lolos"].astype(int)
    summ["akurasi"] = (summ["lolos"] / summ["n"]).round(3)
    summ.to_csv(os.path.join(args.out_dir, "ringkasan_jenis.csv"), index=False)

    tot = (res.groupby("konfigurasi")
           .agg(n=("lolos", "size"), lolos=("lolos", "sum"),
                margin_mean=("margin", "mean"))
           .reset_index())
    tot["lolos"] = tot["lolos"].astype(int)
    tot["akurasi"] = (tot["lolos"] / tot["n"]).round(3)
    tot.to_csv(os.path.join(args.out_dir, "ringkasan_total.csv"), index=False)

    def md_table(d):
        cols = list(d.columns)
        o = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in d.iterrows():
            o.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(o)

    best = res[res.konfigurasi == "best"]
    ens = res[res.konfigurasi == "ensemble"]
    cols_main = ["image_id", "case_type", "query_benar", "query_pengecoh",
                 "sim_benar", "sim_pengecoh", "margin", "P_benar", "P_pengecoh", "lolos"]
    cols_abl = ["image_id", "case_type", "margin", "lolos", "qcos_benar_pengecoh"]

    with open(os.path.join(args.out_dir, "uji_kasus_sulit.md"), "w", encoding="utf-8") as f:
        f.write("# M3 - Uji kasus sulit (Kelompok T04)\n\n")
        f.write(f"Softmax atas cosine similarity, suhu tau={args.tau}. "
                "Argmax (kolom **lolos**) tidak bergantung pada tau; skor mentah "
                "(sim) dilaporkan agar transparan.\n\n")
        f.write("## Tabel 1. Hasil utama - sistem TERBAIK M2 (Varian B + terjemahan)\n\n")
        f.write(md_table(best[cols_main]) + "\n\n")
        f.write("## Tabel 2. Ablation - Varian B tanpa terjemahan\n\n")
        f.write(md_table(ens[cols_main]) + "\n\n")
        f.write("## Tabel 3. Perbandingan & keterpisahan embedding kandidat\n\n")
        f.write("`qcos_benar_pengecoh` = cosine antara embedding query benar dan "
                "pengecoh. Mendekati 1.0 berarti encoder nyaris tidak membedakan "
                "kedua makna (kegagalan representasi).\n\n")
        comp_rows = []
        for img in best.image_id.unique():
            b = best[best.image_id == img].iloc[0]
            e = ens[ens.image_id == img].iloc[0]
            comp_rows.append(dict(
                image_id=img, case_type=b.case_type,
                margin_best=b.margin, lolos_best=b.lolos,
                qcos_best=b.qcos_benar_pengecoh,
                margin_ens=e.margin, lolos_ens=e.lolos,
                qcos_ens=e.qcos_benar_pengecoh,
            ))
        comp = pd.DataFrame(comp_rows)
        f.write(md_table(comp) + "\n\n")
        f.write("## Tabel 4. Ringkasan per jenis kasus\n\n")
        f.write(md_table(summ) + "\n\n")
        f.write("## Tabel 5. Total\n\n")
        f.write(md_table(tot) + "\n\n")
        f.write("## Tabel 6. Analisis objek-tunggal vs relasi (gist)\n\n")
        f.write("`gist_menang=True`: sistem lebih memilih deskripsi objek-tunggal "
                "generik daripada deskripsi benar yang memuat relasi/atribut.\n\n")
        f.write(md_table(res[["konfigurasi", "image_id", "case_type",
                              "query_objek_tunggal", "sim_benar", "sim_objek",
                              "P3_benar", "P3_objek", "gist_menang"]]) + "\n")

    with open(os.path.join(args.out_dir, "uji_kasus_detail.json"), "w", encoding="utf-8") as f:
        json.dump({"tau": args.tau, "templates_B": TEMPLATES_B, "cases": detail},
                  f, indent=2, ensure_ascii=False)

    log("\nRingkasan total:")
    for _, r in tot.iterrows():
        log(f"  {r['konfigurasi']:9s}: {r['lolos']}/{r['n']} lolos "
            f"(akurasi {r['akurasi']:.2f})")
    log(f"Hasil -> {args.out_dir}/")


if __name__ == "__main__":
    main()
