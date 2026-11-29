"""
Generator Kartu Latihan Multi-Baris Tahan Blur/Pasangan/Teks-Latin & Pelatih Fine-Tune GPU GTX 1650
untuk AksaraScan v4.1 (`training/finetune_v4_gpu.py`).

Menggabungkan:
  1. `synth_v4_cards_blur` (baru): kartu multi-baris berisi pasangan + pangkon + sandhangan
     dengan kolom/header teks Latin tanpa label box (tekan FP teks Latin) + blur/JPEG kuat (~55%).
  2. `synth_v4` (`train`/`val` only) — font OFL & deformasi elastis TPS.
  3. `non_aksara_distractors_v4` (887 train / 163 val) — sampel negatif murni teks Latin & latar.
  4. `synth_v3`, `synth_v2`, `jawa_syllables_v4`, `setilanaji_teacher_v4` (4x), `hanacaraka_v4` (`train`/`val`).

Strictly zero-leakage: hanya menggunakan split `train` & `val`, dilarang menyentuh `test_heldout` atau `eval/`.
"""
import argparse
import glob
import json
import os
import random
import shutil
import sys

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT_DIR = os.path.join(ROOT_DIR, "dataset", "external")
MANIFEST_DIR = os.path.join(EXT_DIR, "manifests_v4")

sys.path.insert(0, os.path.join(ROOT_DIR, "tools"))
sys.path.insert(0, os.path.join(ROOT_DIR, "tools", "datasets"))
sys.path.insert(0, os.path.join(ROOT_DIR, "tools", "synth_v2"))

from schema_55 import CLASSES_55
from v4_common import write_yolo_label_file
from orthography_rules import validate_javanese_unicode
from generate_v2 import render_cluster_cached, select_weighted_sentences
from generate_v3_blur_hw import discover_expanded_fonts
from generate_v4_elastic_hw import (
    LATIN_DISTRACTOR_PHRASES,
    RARE_COMPLETE_LINES,
    discover_latin_fonts,
    draw_latin_block,
    make_complex_surface_bg,
    paste_bw_patch,
    sample_ink_color,
)

# Kalimat fokus pasangan + pangkon + taling-tarung + sandhangan rapat (umum dari korpus, terpisah dari heldout_real)
PASANGAN_PANGKON_CARDS = [
    "ꦧꦥꦏ꧀ꦠꦸꦏꦸꦧꦸꦏꦸ", "ꦱꦥꦸꦱꦢꦤꦺꦥꦸꦠꦸꦱ꧀", "ꦮꦸꦭꦤ꧀ꦥꦸꦂꦤꦩ", "ꦏꦽꦠꦼꦒ꧀ꦧꦠꦸ",
    "ꦒꦼꦝꦁꦒꦺꦴꦫꦺꦁ", "ꦱꦼꦒꦥꦼꦕꦼꦭ꧀", "ꦠꦸꦏꦸꦱꦠꦺꦲꦪꦩ꧀", "ꦗꦫꦤ꧀ꦏꦼꦥꦁ",
    "ꦥꦤꦱ꧀ꦧꦔꦼꦠ꧀", "ꦩꦔꦤ꧀ꦏꦿꦸꦥꦸꦏ꧀", "ꦲꦺꦴꦩꦃꦠꦸꦮ", "ꦔꦺꦴꦩ꧀ꦧꦺꦮꦺꦢꦁ",
    "ꦭꦫꦲꦠꦶ", "ꦱꦸꦫꦏꦂꦠꦲꦢꦶꦤꦶꦁꦫꦠ꧀", "ꦩꦕꦧꦸꦏꦸꦗꦮ", "ꦲꦤꦏ꧀ꦱꦶꦗꦶ",
    "ꦮꦺꦴꦁꦠꦸꦮꦲꦥꦶꦏ꧀", "ꦥꦔꦤꦤ꧀ꦲꦺꦤꦏ꧀", "ꦠꦔꦤ꧀ꦏꦶꦮ", "ꦒꦸꦤꦸꦁꦩꦼꦫꦥꦶ",
    "ꦱꦼꦏꦺꦴꦭꦃꦢꦱꦂ", "ꦏꦥꦭ꧀ꦭꦻꦴꦠ꧀", "ꦗꦩ꧀ꦠꦸꦗꦸꦃꦲꦺꦱꦸꦏ꧀", "ꦲꦝꦶꦏ꧀ꦭꦒꦶꦱꦶꦤꦻꦴ",
]


def apply_strong_blur_and_jpeg(img_bgr, rng):
    """Terapkan kombinasi blur defokus, downscale-upscale, gerak, dan kompresi JPEG realistis."""
    out = img_bgr.copy()
    mode = rng.random()
    if mode < 0.38:
        # Blur defokus Gaussian + sedikit kompresi JPEG
        k = rng.choice([3, 5])
        sig = rng.uniform(0.75, 1.45)
        out = cv2.GaussianBlur(out, (k, k), sig)
    elif mode < 0.56:
        # Downscale-upscale blur seperti foto/screenshot resolusi rendah
        h, w = out.shape[:2]
        sc = rng.uniform(0.55, 0.78)
        small = cv2.resize(out, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif mode < 0.70:
        # Motion blur ringan horisontal/diagonal
        sz = rng.choice([3, 5])
        kern = np.zeros((sz, sz), dtype=np.float32)
        if rng.random() < 0.5:
            kern[sz // 2, :] = 1.0 / sz
        else:
            np.fill_diagonal(kern, 1.0 / sz)
        out = cv2.filter2D(out, -1, kern)

    # Kompresi JPEG realistis pada sebagian besar sampel kartu
    if rng.random() < 0.65:
        q = rng.randint(36, 78)
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


def generate_cards_blur_dataset(n_train=500, n_val=80, seed=204):
    """Bangun dataset `synth_v4_cards_blur` berisi kartu pasangan/pangkon/Latin/blur."""
    out_dir = os.path.join(EXT_DIR, "synth_v4_cards_blur")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    for sp in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", sp), exist_ok=True)

    full_fonts, _ = discover_expanded_fonts()
    if not full_fonts:
        raise RuntimeError("Font OpenType full tidak ditemukan di dataset/external/fonts")
    latin_fonts = discover_latin_fonts()
    rng = random.Random(seed)

    corpus_path = os.path.join(EXT_DIR, "corpus_v2", "sentences_validated.jsonl")
    sentences = list(PASANGAN_PANGKON_CARDS) + list(RARE_COMPLETE_LINES)
    if os.path.exists(corpus_path):
        rows = [json.loads(ln) for i, ln in enumerate(open(corpus_path, encoding="utf-8")) if ln.strip() and i < 8000]
        if rows:
            wts = select_weighted_sentences(rows)
            sentences.extend([r["unicode"] for r in rng.choices(rows, weights=wts, k=1500) if r.get("unicode")])

    counts = {"train": 0, "val": 0}
    for sp, total_n in (("train", n_train), ("val", n_val)):
        for idx in range(total_n):
            fname, fsize, pil_font = rng.choice(full_fonts)
            fsize = rng.randint(34, 48)
            n_lines = rng.choice([2, 3, 4, 5])
            has_left_latin = bool(latin_fonts) and rng.random() < 0.65
            has_top_latin = bool(latin_fonts) and rng.random() < 0.55

            line_clusters = []
            for _ in range(n_lines):
                cand = rng.choice(PASANGAN_PANGKON_CARDS if rng.random() < 0.55 else sentences)
                ok, _, clus = validate_javanese_unicode(cand, strict_55=True)
                if clus and len(clus) >= 2:
                    line_clusters.append(clus[:rng.randint(5, 14)])
            if not line_clusters:
                line_clusters = [["ꦲ", "ꦤ", "ꦕ", "ꦫ", "ꦏ"]]

            left_col_w = rng.randint(230, 340) if has_left_latin else rng.randint(28, 56)
            W = left_col_w + rng.randint(440, 620)
            top_margin = rng.randint(68, 102) if has_top_latin else rng.randint(28, 48)
            line_step = int(fsize * rng.uniform(1.85, 2.35))
            H = top_margin + len(line_clusters) * line_step + 44

            if rng.random() < 0.55:
                # Latar kartu putih/terang bersih dengan bingkai berwarna opsional (mirip contoh buku/slide)
                v = rng.randint(242, 255)
                bg = np.full((H, W, 3), (v, v, v), dtype=np.uint8)
                if rng.random() < 0.65:
                    border_col = rng.choice([(185, 168, 52), (160, 120, 40), (90, 90, 90), (65, 115, 175)])
                    cv2.rectangle(bg, (6, 6), (W - 7, H - 7), border_col, rng.randint(4, 10))
                ink = sample_ink_color(rng, is_dark_bg=False)
            else:
                bg, _, is_dark = make_complex_surface_bg(W, H, rng)
                ink = sample_ink_color(rng, is_dark_bg=is_dark)

            latin_col = (min(55, int(ink[0]) + 15), min(55, int(ink[1]) + 15), min(55, int(ink[2]) + 15))
            if has_top_latin:
                lf = rng.choice([f for f in latin_fonts if f[2] >= 22] or latin_fonts)
                title = rng.choice(["Contoh Penulisan dalam Aksara Jawa", "Latihan Membaca Aksara", "Bab 3: Pasangan & Sandhangan", "Aksara Jawa Carakan"])
                draw_latin_block(bg, title, rng.randint(24, max(26, W // 5)), rng.randint(12, 28), lf, latin_col)

            labels = []
            for li, clus_row in enumerate(line_clusters):
                cy = top_margin + li * line_step
                if has_left_latin:
                    lf_row = rng.choice([f for f in latin_fonts if 18 <= f[2] <= 30] or latin_fonts)
                    l_txt = rng.choice(["bapak tuku", "sega pecel", "jaran kepang", "panas banget", "omah tuwa", "macan putih", "wulan purnama", "contoh " + str(li + 1), "latin baris " + str(li + 1)])
                    draw_latin_block(bg, l_txt, rng.randint(24, 48), max(8, cy - lf_row[2] // 2), lf_row, latin_col)

                cur_x = left_col_w + rng.randint(8, 24)
                for cluster in clus_row:
                    if cur_x >= W - 64:
                        break
                    alpha_mask, rel_b = render_cluster_cached(cluster, fname, fsize, pil_font)
                    if alpha_mask is None or not rel_b:
                        cur_x += int(fsize * 0.42)
                        continue
                    px0 = cur_x
                    py0 = max(6, cy - alpha_mask.shape[0] // 2 + rng.randint(-3, 3))
                    if px0 + alpha_mask.shape[1] >= W - 12:
                        break
                    if paste_bw_patch(bg, alpha_mask, ink, px0, py0):
                        for cid, bx0, by0, bx1, by1 in rel_b:
                            labels.append((cid, px0 + bx0, py0 + by0, px0 + bx1, py0 + by1))
                    cur_x += max(alpha_mask.shape[1] + rng.randint(0, 3), 8)

            out_im = apply_strong_blur_and_jpeg(bg, rng) if rng.random() < 0.62 else bg
            stem = f"card_v4_{sp}_{idx:04d}"
            img_path = os.path.join(out_dir, "images", sp, f"{stem}.jpg")
            lbl_path = os.path.join(out_dir, "labels", sp, f"{stem}.txt")
            cv2.imwrite(img_path, out_im, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(80, 95)])
            norm_boxes = [
                {
                    "cid": int(cid),
                    "bbox": [
                        max(0.0, min(1.0, ((x0 + x1) * 0.5) / W)),
                        max(0.0, min(1.0, ((y0 + y1) * 0.5) / H)),
                        max(0.002, min(1.0, (x1 - x0) / W)),
                        max(0.002, min(1.0, (y1 - y0) / H)),
                    ],
                }
                for cid, x0, y0, x1, y1 in labels if (x1 - x0) >= 2 and (y1 - y0) >= 2
            ]
            write_yolo_label_file(lbl_path, norm_boxes)
            counts[sp] += 1

    print(f"[Generated synth_v4_cards_blur] train={counts['train']} | val={counts['val']} -> {out_dir}")
    return out_dir


def ensure_distractor_empty_labels():
    """Pastikan semua negatif di non_aksara_distractors_v4 memiliki berkas .txt kosong (0 box)."""
    base = os.path.join(EXT_DIR, "non_aksara_distractors_v4")
    created = 0
    for sp in ("train", "val"):
        img_dir = os.path.join(base, "images", sp)
        lbl_dir = os.path.join(base, "labels", sp)
        os.makedirs(lbl_dir, exist_ok=True)
        for p in glob.glob(os.path.join(img_dir, "*.*")):
            stem = os.path.splitext(os.path.basename(p))[0]
            lp = os.path.join(lbl_dir, stem + ".txt")
            if not os.path.exists(lp):
                open(lp, "w", encoding="utf-8").close()
                created += 1
    print(f"[Distractors Labels] ensured empty .txt labels (newly created={created})")


def load_manifest_images(jsonl_name, split, limit=0, rng=None):
    mp = os.path.join(MANIFEST_DIR, jsonl_name)
    if not os.path.exists(mp):
        return []
    out = []
    for ln in open(mp, "r", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("split") != split:
            continue
        ip = os.path.abspath(os.path.join(ROOT_DIR, r["image"]))
        if os.path.exists(ip):
            out.append(ip)
    if limit > 0 and len(out) > limit and rng is not None:
        rng.shuffle(out)
        out = out[:limit]
    return out


def build_v4_combined_yaml(seed=204):
    rng = random.Random(seed)
    out_dir = os.path.join(EXT_DIR, "yolo_v4_gpu_combined")
    os.makedirs(out_dir, exist_ok=True)

    ensure_distractor_empty_labels()

    def collect_dir(rel_dir, limit=0, repeat=1):
        d = os.path.join(ROOT_DIR, rel_dir)
        files = sorted(os.path.abspath(p) for p in glob.glob(os.path.join(d, "*.*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))
        if limit > 0 and len(files) > limit:
            rng.shuffle(files)
            files = files[:limit]
        return files * repeat

    train_files = []
    train_files += collect_dir("dataset/external/synth_v4_cards_blur/images/train", repeat=2)
    train_files += load_manifest_images("synth_v4.jsonl", "train")
    train_files += load_manifest_images("non_aksara_distractors_v4.jsonl", "train")
    train_files += collect_dir("dataset/external/synth_v3/images/train", limit=1200)
    train_files += collect_dir("dataset/external/synth_v2/images/train", limit=850)
    train_files += load_manifest_images("jawa_syllables_v4.jsonl", "train", limit=550, rng=rng)
    train_files += load_manifest_images("setilanaji_teacher_v4.jsonl", "train") * 4
    train_files += load_manifest_images("hanacaraka_v4.jsonl", "train", limit=350, rng=rng)

    val_files = []
    val_files += collect_dir("dataset/external/synth_v4_cards_blur/images/val")
    val_files += load_manifest_images("synth_v4.jsonl", "val")
    val_files += load_manifest_images("non_aksara_distractors_v4.jsonl", "val")
    val_files += collect_dir("dataset/external/synth_v3/images/val", limit=200)
    val_files += load_manifest_images("jawa_syllables_v4.jsonl", "val", limit=140, rng=rng)
    val_files += load_manifest_images("hanacaraka_v4.jsonl", "val", limit=100, rng=rng)

    rng.shuffle(train_files)
    tr_txt = os.path.join(out_dir, "train_list.txt")
    va_txt = os.path.join(out_dir, "val_list.txt")
    with open(tr_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(p.replace("\\", "/") for p in train_files) + "\n")
    with open(va_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(p.replace("\\", "/") for p in val_files) + "\n")

    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {out_dir.replace(os.sep, '/')}\n")
        f.write(f"train: {tr_txt.replace(os.sep, '/')}\n")
        f.write(f"val: {va_txt.replace(os.sep, '/')}\n")
        f.write(f"nc: {len(CLASSES_55)}\n")
        f.write("names:\n")
        for i, n in enumerate(CLASSES_55):
            f.write(f"  {i}: {n}\n")
    print(f"[Combined v4 GPU] train={len(train_files)} | val={len(val_files)} -> {yaml_path}")
    return yaml_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--lr0", type=float, default=0.0008)
    p.add_argument("--cards-train", type=int, default=500)
    p.add_argument("--cards-val", type=int, default=80)
    p.add_argument("--run-name", default="aksara_v4_gpu_polish")
    p.add_argument("--resume-pt", default="runs_yolo/aksara_v3_polish/weights/best.pt")
    p.add_argument("--skip-gen", action="store_true")
    args = p.parse_args()

    if not args.skip_gen:
        generate_cards_blur_dataset(n_train=args.cards_train, n_val=args.cards_val)
    yaml_path = build_v4_combined_yaml()

    base_pt = args.resume_pt if os.path.isabs(args.resume_pt) else os.path.join(ROOT_DIR, args.resume_pt)
    if not os.path.exists(base_pt):
        raise FileNotFoundError(f"Base weight tidak ditemukan: {base_pt}")

    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[YOLOv8 v4 Fine-Tune] base={base_pt} | device={device} | epochs={args.epochs} | batch={args.batch}")
    model = YOLO(base_pt)
    model.train(
        data=yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        device=device,
        project=os.path.join(ROOT_DIR, "runs_yolo"),
        name=args.run_name,
        exist_ok=True,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=1.0,
        fliplr=0.0,
        flipud=0.0,
        degrees=4.0,
        shear=2.0,
        scale=0.45,
        translate=0.08,
        mosaic=0.10,
        close_mosaic=min(3, max(1, args.epochs // 3)),
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.35,
        patience=5,
        amp=(device != "cpu"),
        verbose=True,
    )

    best_out = os.path.join(ROOT_DIR, "runs_yolo", args.run_name, "weights", "best.pt")
    if not os.path.exists(best_out):
        best_out = os.path.join(ROOT_DIR, "runs_yolo", args.run_name, "weights", "last.pt")

    best_m = YOLO(best_out)
    val_res = best_m.val(data=yaml_path, imgsz=args.imgsz, batch=args.batch, workers=0, device=device)
    metrics = {
        "map50": round(float(val_res.box.map50) * 100.0, 2),
        "map50_95": round(float(val_res.box.map) * 100.0, 2),
        "precision": round(float(val_res.box.mp) * 100.0, 2),
        "recall": round(float(val_res.box.mr) * 100.0, 2),
        "epochs": args.epochs,
    }
    print(f"[VAL v4 GPU] {metrics}")

    exported = best_m.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=False, dynamic=False)
    sess = ort.InferenceSession(exported, providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, args.imgsz, args.imgsz), dtype=np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: dummy})[0]
    print(f"[ONNX VERIFY] {exported} | out_shape={out.shape} | size={os.path.getsize(exported)/(1024*1024):.2f} MB")
    with open(os.path.join(ROOT_DIR, "runs_yolo", args.run_name, "val_metrics.json"), "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)


if __name__ == "__main__":
    main()
