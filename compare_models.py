"""
Dört yangin tespit yapilandirmasini AYNI etiketli goruntuler uzerinde karsilastirir:
  1) YOLOv8 (egitilmis)          2) YOLO-World (sifir atis)
  3) Hybrid (YOLOv8 + World)     4) Mask R-CNN (egitilmis)

Test seti: YOLO/images/val (171 goruntu). Bu goruntuler hem YOLO egitiminde gorulmedi
hem de Mask R-CNN'in ayirdigi validation bolumunde (VIA goruntuleri ilk %20'ye dahil) yer aliyor.
Gercek etiketler MASKRCNN/MaskRcnn_coco.json icindeki bbox'lardan alinir.

Kullanim:  python compare_models.py [--limit N] [--iou 0.5]
Cikti:     comparison_results/results.json, results.md, comparison.png
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "comparison_results"
MIN_SCORE = 0.05  # AP icin dusuk esik; operasyon esigi ayrica uygulanir


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_ground_truth(limit=None):
    coco = json.load(open(ROOT / "MASKRCNN" / "MaskRcnn_coco.json", encoding="utf-8"))
    val_names = sorted(os.listdir(ROOT / "YOLO" / "images" / "val"))
    by_name = {i["file_name"]: i for i in coco["images"]}
    anns = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        anns.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    data = []
    for n in val_names:
        if n in by_name:
            data.append((ROOT / "YOLO" / "images" / "val" / n, anns.get(by_name[n]["id"], [])))
    return data[:limit] if limit else data


def read_bgr(path):
    """Turkce karakterli yollarda da calisan imread."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_yolo(data, device):
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "YOLO" / "forest_fire_detection" / "weights" / "best.pt"))
    m.predict(np.zeros((640, 640, 3), np.uint8), verbose=False, device=device)  # isinitma
    res, times = [], []
    for p, _ in data:
        t = time.perf_counter()
        r = m.predict(read_bgr(p), conf=MIN_SCORE, verbose=False, device=device)[0]
        sync(); times.append(time.perf_counter() - t)
        res.append([(b.xyxy[0].tolist(), float(b.conf[0])) for b in r.boxes])
    return res, times


def run_world(data, device, size="s"):
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "YOLO" / f"yolov8{size}-world.pt"))
    m.set_classes(["fire", "smoke", "flame", "burning", "forest fire"])
    m.predict(np.zeros((640, 640, 3), np.uint8), verbose=False, device=device)
    res, times = [], []
    for p, _ in data:
        t = time.perf_counter()
        r = m.predict(read_bgr(p), conf=MIN_SCORE, verbose=False, device=device)[0]
        sync(); times.append(time.perf_counter() - t)
        # "smoke" (sinif 1) yangin degildir, atlanir
        res.append([(b.xyxy[0].tolist(), float(b.conf[0])) for b in r.boxes if int(b.cls[0]) != 1])
    return res, times


def run_maskrcnn(data, device):
    sys.path.insert(0, str(ROOT / "MASKRCNN"))
    cwd = os.getcwd()
    os.chdir(ROOT / "MASKRCNN")
    from test_inference import load_model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(str(ROOT / "MASKRCNN" / "epoch" / "maskrcnn_maskrcnn_fire_detection_best.pth"), dev)
    os.chdir(cwd)
    res, times = [], []
    with torch.no_grad():
        for i, (p, _) in enumerate(data):
            img = cv2.cvtColor(read_bgr(p), cv2.COLOR_BGR2RGB)
            t_in = torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(dev)
            t = time.perf_counter()
            out = model([t_in])[0]
            sync(); times.append(time.perf_counter() - t)
            res.append([(b.tolist(), float(s)) for b, s in zip(out["boxes"].cpu(), out["scores"].cpu()) if s >= MIN_SCORE])
    return res, times


def make_hybrid(yolo_res, world_res, world_conf=0.3, agree_iou=0.5, solo_conf=0.7):
    """YOLO kutusu, World ile ortusuyorsa (veya cok yuksek guvenliyse) kabul edilir."""
    out = []
    for yd, wd in zip(yolo_res, world_res):
        wboxes = [b for b, s in wd if s >= world_conf]
        keep = []
        for b, s in yd:
            if s >= solo_conf or any(iou(b, w) >= agree_iou for w in wboxes):
                keep.append((b, s))
        out.append(keep)
    return out


def merge_boxes(results, thr):
    """Parcali tespitleri tek birlesik kutuya cevirir (etiketler goruntu basina tek buyuk kutu)."""
    out = []
    for dets in results:
        ds = [d for d in dets if d[1] >= thr]
        if not ds:
            out.append([])
            continue
        b = [min(d[0][0] for d in ds), min(d[0][1] for d in ds), max(d[0][2] for d in ds), max(d[0][3] for d in ds)]
        out.append([(b, max(d[1] for d in ds))])
    return out


def match(dets, gts, thr, iou_thr):
    """Bir goruntu icin (tp_flags, n_gt) dondurur; skor sirasina gore greedy eslestirme."""
    dets = sorted([d for d in dets if d[1] >= thr], key=lambda d: -d[1])
    used = set()
    flags = []
    for b, s in dets:
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(b, g)
            if v > best:
                best, bj = v, j
        if best >= iou_thr:
            used.add(bj)
            flags.append((s, 1))
        else:
            flags.append((s, 0))
    return flags


def evaluate(results, data, thr, iou_thr):
    tp = fp = fn = 0
    img_tp = img_fp = img_fn = img_tn = 0
    for dets, (_, gts) in zip(results, data):
        flags = match(dets, gts, thr, iou_thr)
        t = sum(f for _, f in flags)
        tp += t; fp += len(flags) - t; fn += len(gts) - t
        has_gt, has_det = len(gts) > 0, len(flags) > 0
        img_tp += has_gt and has_det; img_fp += (not has_gt) and has_det
        img_fn += has_gt and (not has_det); img_tn += (not has_gt) and (not has_det)
    found = 0
    for dets, (_, gts) in zip(results, data):
        if any(d[1] >= thr and iou(d[0], g) >= 0.1 for d in dets for g in gts):
            found += 1
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    ip = img_tp / (img_tp + img_fp) if img_tp + img_fp else 0.0
    ir = img_tp / (img_tp + img_fn) if img_tp + img_fn else 0.0
    return dict(img_detect=found / max(len(data), 1), tp=int(tp), fp=int(fp), fn=int(fn), precision=P, recall=R, f1=F1,
                img_precision=ip, img_recall=ir, img_fp=int(img_fp), img_fn=int(img_fn))


def average_precision(results, data, iou_thr):
    all_flags, n_gt = [], 0
    for dets, (_, gts) in zip(results, data):
        all_flags += match(dets, gts, MIN_SCORE, iou_thr)
        n_gt += len(gts)
    if not all_flags or n_gt == 0:
        return 0.0
    all_flags.sort(key=lambda x: -x[0])
    tp = np.cumsum([f for _, f in all_flags]); fp = np.cumsum([1 - f for _, f in all_flags])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    data = load_ground_truth(args.limit)
    n_gt = sum(len(g) for _, g in data)
    print(f"[*] {len(data)} goruntu, {n_gt} etiketli yangin kutusu")
    device = 0 if torch.cuda.is_available() else "cpu"
    print("[*] Cihaz:", torch.cuda.get_device_name(0) if device == 0 else "CPU")

    raw, timing = {}, {}
    for name, fn in [("YOLOv8", run_yolo), ("YOLO-World", run_world),
                     ("YOLO-World-x", lambda d, dev: run_world(d, dev, "x")), ("Mask R-CNN", run_maskrcnn)]:
        print(f"[*] {name} calisiyor...")
        raw[name], timing[name] = fn(data, device)
    # Proje varsayilani: world_conf=0.3 (World fiilen hic onay vermez -> solo_conf=0.7 filtresi)
    raw["Hybrid (varsayilan)"] = make_hybrid(raw["YOLOv8"], raw["YOLO-World"])
    timing["Hybrid (varsayilan)"] = [a + b for a, b in zip(timing["YOLOv8"], timing["YOLO-World"])]
    # World esigi dusuruldugunda
    raw["Hybrid (world_conf=0.05)"] = make_hybrid(raw["YOLOv8"], raw["YOLO-World-x"], world_conf=0.05)
    timing["Hybrid (world_conf=0.05)"] = [a + b for a, b in zip(timing["YOLOv8"], timing["YOLO-World-x"])]

    raw["Mask R-CNN (birlestirilmis)"] = merge_boxes(raw["Mask R-CNN"], 0.5)
    timing["Mask R-CNN (birlestirilmis)"] = timing["Mask R-CNN"]
    raw["YOLOv8 (birlestirilmis)"] = merge_boxes(raw["YOLOv8"], 0.5)
    timing["YOLOv8 (birlestirilmis)"] = timing["YOLOv8"]

    op_thr = {"Mask R-CNN (birlestirilmis)": 0.5, "YOLOv8 (birlestirilmis)": 0.5,"YOLOv8": 0.5, "YOLO-World": 0.05, "YOLO-World-x": 0.05, "Hybrid (varsayilan)": 0.5,
              "Hybrid (world_conf=0.05)": 0.5, "Mask R-CNN": 0.5}
    table = {}
    for name in raw:
        m = evaluate(raw[name], data, op_thr[name], args.iou)
        m["ap50"] = average_precision(raw[name], data, args.iou)
        ms = float(np.mean(timing[name]) * 1000)
        m["ms_per_image"] = ms
        m["fps"] = 1000.0 / ms if ms else 0.0
        m["threshold"] = op_thr[name]
        table[name] = m
        print(f"  {name:24s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"AP50={m['ap50']:.3f} bulma={m['img_detect']:.3f} {ms:.1f} ms/img")

    OUT.mkdir(exist_ok=True)
    json.dump({"images": len(data), "gt_boxes": n_gt, "iou": args.iou, "results": table},
              open(OUT / "results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    lines = [f"# Model Karsilastirmasi\n", f"Test: {len(data)} goruntu, {n_gt} etiketli kutu, IoU >= {args.iou}\n",
             "| Model | Esik | Precision | Recall | F1 | AP50 | Goruntude buldu | ms/img | FPS | FP | FN |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, m in table.items():
        lines.append(f"| {n} | {m['threshold']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                     f"{m['ap50']:.3f} | {m['img_detect']:.3f} | {m['ms_per_image']:.1f} | {m['fps']:.1f} | {m['fp']} | {m['fn']} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(table)
        fig, ax = plt.subplots(1, 2, figsize=(15, 5))
        x = np.arange(len(names)); w = 0.2
        for i, k in enumerate(["precision", "recall", "f1", "img_detect"]):
            ax[0].bar(x + (i - 1.5) * w, [table[n][k] for n in names], w, label=k)
        ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=25, fontsize=7); ax[0].set_ylim(0, 1.05)
        ax[0].legend(); ax[0].set_title("Dogruluk metrikleri")
        ax[1].bar(names, [table[n]["fps"] for n in names], color="tab:orange")
        ax[1].set_title("Hiz (FPS, GPU)"); ax[1].tick_params(axis="x", rotation=25, labelsize=7)
        plt.tight_layout(); plt.savefig(OUT / "comparison.png", dpi=130)
    except Exception as e:
        print("[!] Grafik uretilemedi:", e)
    print("[OK] Sonuclar:", OUT)


if __name__ == "__main__":
    main()
