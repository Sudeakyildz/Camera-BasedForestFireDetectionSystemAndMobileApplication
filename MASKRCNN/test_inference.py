"""
Test Görselleri Üzerinde Inference (Tahmin)
Eğitilmiş Mask R-CNN modelini FIRE/Test klasöründeki görseller üzerinde test eder.
"""

# Windows'ta OpenMP çakışmasını önlemek için (numpy/torch)
import os
if os.name == "nt":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torchvision
from torch.utils.data import DataLoader
from fire_dataset import FireDataset, collate_fn
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def load_model(model_path, device):
    """
    Eğitilmiş modeli yükle
    """
    # Model yapısını oluştur (özel ağırlık yüklenecek)
    try:
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=None)
    except TypeError:
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=False)
    
    # Sınıf sayısını ayarla (background + fire = 2)
    num_classes = 2
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    
    # Mask predictor'ı da güncelle
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = torchvision.models.detection.mask_rcnn.MaskRCNNPredictor(
        in_features_mask, hidden_layer, num_classes
    )
    
    # Model ağırlıklarını yükle (tam checkpoint veya sadece state_dict)
    ckpt = torch.load(model_path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    
    return model


def visualize_prediction(image, prediction, save_path=None, threshold=0.5):
    """
    Tahmin sonuçlarını görselleştir
    
    Args:
        image: PIL Image veya numpy array
        prediction: Model çıktısı (dict)
        save_path: Kaydedilecek dosya yolu (None ise gösterir)
        threshold: Güven eşiği (0.5 = %50)
    """
    # Görseli numpy array'e çevir
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = image
    
    # Figure oluştur
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(img_array)
    
    # Boxes ve maskeleri çiz
    boxes = prediction['boxes'].cpu().numpy()
    scores = prediction['scores'].cpu().numpy()
    labels = prediction['labels'].cpu().numpy()
    masks = prediction['masks'].cpu().numpy()
    
    # Sadece threshold üzerindeki tahminleri göster
    valid_indices = scores >= threshold
    
    for i, (box, score, label, mask) in enumerate(zip(boxes, scores, labels, masks)):
        if not valid_indices[i]:
            continue
        
        # Bounding box çiz
        x1, y1, x2, y2 = box
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor='red', facecolor='none'
        )
        ax.add_patch(rect)
        
        # Skor yazısı
        ax.text(x1, y1 - 10, f'Fire: {score:.2f}',
                bbox=dict(boxstyle='round', facecolor='red', alpha=0.7),
                fontsize=10, color='white', weight='bold')
        
        # Maske çiz (yarı saydam)
        mask_binary = mask[0] > 0.5
        mask_colored = np.zeros((*mask_binary.shape, 4))
        mask_colored[mask_binary] = [1, 0, 0, 0.3]  # Kırmızı, yarı saydam
        ax.imshow(mask_colored)
    
    num_found = int(valid_indices.sum())
    ax.set_title(f'Yangın Tespiti - {num_found} yangın bulundu', 
                 fontsize=14, weight='bold')
    ax.axis('off')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"[SAVE] Gorsel kaydedildi: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_test_summary(results, output_dir, threshold=0.5):
    """
    Test sonuçlarının grafiksel özetini oluşturur ve kaydeder.
    
    Args:
        results: Liste of dict; her biri 'file_name', 'num_detections', 'scores' içerir
        output_dir: Grafiklerin kaydedileceği klasör
        threshold: Kullanılan güven eşiği
    """
    if not results:
        return

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Mask R-CNN Yangın Tespiti - Test Sonuçları Özeti", fontsize=16, weight="bold", y=1.02)

    # 1) Görsel başına tespit sayısı (çubuk grafik)
    ax1 = fig.add_subplot(2, 2, 1)
    names = [r["file_name"] for r in results]
    counts = [r["num_detections"] for r in results]
    colors = ["#e74c3c" if c > 0 else "#95a5a6" for c in counts]
    x_pos = range(len(names))
    bars = ax1.bar(x_pos, counts, color=colors, edgecolor="darkred", linewidth=0.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Tespit sayısı")
    ax1.set_title("Görsel başına yangın tespit sayısı")
    ax1.axhline(y=0, color="gray", linestyle="-", linewidth=0.5)

    # 2) Güven skorları dağılımı (histogram)
    ax2 = fig.add_subplot(2, 2, 2)
    all_scores = []
    for r in results:
        all_scores.extend(r["scores"])
    if all_scores:
        n_bins = min(20, max(1, len(all_scores)))
        ax2.hist(all_scores, bins=n_bins, color="#e74c3c", alpha=0.7, edgecolor="white")
        ax2.axvline(x=threshold, color="navy", linestyle="--", linewidth=2, label=f"Eşik = {threshold}")
        ax2.set_xlabel("Güven skoru")
        ax2.set_ylabel("Adet")
        ax2.set_title("Güven skorları dağılımı")
        ax2.legend()
    else:
        ax2.text(0.5, 0.5, "Tespit yok", ha="center", va="center", fontsize=14, transform=ax2.transAxes)
        ax2.set_title("Güven skorları dağılımı")

    # 3) Özet istatistikler (metin kutusu)
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.axis("off")
    total_detections = sum(r["num_detections"] for r in results)
    images_with_fire = sum(1 for r in results if r["num_detections"] > 0)
    n_images = len(results)
    lines = [
        f"Test edilen görsel: {n_images}",
        f"Yangın tespit edilen görsel: {images_with_fire}",
        f"Toplam tespit sayısı: {total_detections}",
        f"Güven eşiği: {threshold}",
    ]
    if all_scores:
        lines.extend([
            f"Ortalama güven skoru: {np.mean(all_scores):.3f}",
            f"Min / Max skor: {np.min(all_scores):.3f} / {np.max(all_scores):.3f}",
        ])
    text = "\n".join(lines)
    ax3.text(0.1, 0.9, text, transform=ax3.transAxes, fontsize=12, verticalalignment="top",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5), family="monospace")

    # 4) Görsel başına ortalama skor (sadece tespit olanlar)
    ax4 = fig.add_subplot(2, 2, 4)
    avg_scores = []
    labels_avg = []
    for r in results:
        if r["scores"]:
            avg_scores.append(np.mean(r["scores"]))
            labels_avg.append(r["file_name"])
    if avg_scores:
        x_pos4 = range(len(labels_avg))
        ax4.barh(x_pos4, avg_scores, color="#c0392b", alpha=0.8)
        ax4.set_yticks(x_pos4)
        ax4.set_yticklabels(labels_avg, fontsize=8)
        ax4.set_xlabel("Ortalama güven skoru")
        ax4.set_title("Görsel başına ortalama skor (tespit olanlar)")
        ax4.axvline(x=threshold, color="navy", linestyle="--", linewidth=1)
    else:
        ax4.text(0.5, 0.5, "Tespit yok", ha="center", va="center", fontsize=14, transform=ax4.transAxes)
        ax4.set_title("Görsel başına ortalama skor")

    plt.tight_layout()
    summary_path = os.path.join(output_dir, "test_sonuclari_ozet.png")
    plt.savefig(summary_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"[SAVE] Grafiksel ozet kaydedildi: {summary_path}")


# Varsayılan: YOLO ile aynı eğitim çıktısı (train_maskrcnn.py -> runs/maskrcnn/.../best.pth)
# Yoksa epoch/ (her 10 epoch kayıt) veya eski Colab çıktısı (MASKRCNN_trained_models/...)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_NEW = os.path.join(_SCRIPT_DIR, "runs", "maskrcnn", "forest_fire_detection", "weights", "best.pth")
_DEFAULT_EPOCH = os.path.join(_SCRIPT_DIR, "epoch", "maskrcnn_maskrcnn_fire_detection_best.pth")
_DEFAULT_OLD = os.path.join(
    _SCRIPT_DIR,
    "MASKRCNN_trained_models", "maskrcnn_fire_detection", "weights",
    "maskrcnn_maskrcnn_fire_detection_best.pth"
)
_DEFAULT_MODEL = (
    _DEFAULT_NEW if os.path.isfile(_DEFAULT_NEW) else
    _DEFAULT_EPOCH if os.path.isfile(_DEFAULT_EPOCH) else
    _DEFAULT_OLD
)


def test_inference(model_path=None, 
                   num_images=10,
                   threshold=0.5,
                   output_dir="test_results"):
    """
    Test görselleri üzerinde inference yap
    
    Args:
        model_path: Eğitilmiş model dosyası yolu (None ise runs/maskrcnn/forest_fire_detection/weights/best.pth veya eski Colab best.pth kullanılır)
        num_images: Test edilecek görsel sayısı
        threshold: Güven eşiği
        output_dir: Sonuçların kaydedileceği klasör
    """
    print("[INFERENCE] Test Gorselleri Uzerinde Inference Basliyor...\n")
    
    if model_path is None:
        model_path = _DEFAULT_MODEL
    if not os.path.isfile(model_path):
        fallback = os.path.join(os.path.dirname(__file__), "maskrcnn_fire_final.pth")
        if os.path.isfile(fallback):
            model_path = fallback
            print(f"[INFO] Varsayilan model bulunamadi, kullaniliyor: {model_path}")
        else:
            raise FileNotFoundError(f"Model dosyasi bulunamadi: {model_path}")
    print(f"[MODEL] {model_path}\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[DEVICE] Device: {device}\n")
    
    # Model yükle
    if not os.path.exists(model_path):
        print(f"[ERROR] Model dosyasi bulunamadi: {model_path}")
        print("[INFO] Once modeli egitmeniz gerekiyor: python train_maskrcnn.py")
        return
    
    print(f"[LOAD] Model yukleniyor: {model_path}")
    model = load_model(model_path, device)
    print("[OK] Model yuklendi\n")
    
    # Test dataset
    print("[LOAD] Test dataset yukleniyor...")
    test_dataset = FireDataset(mode="test")
    print(f"[OK] {len(test_dataset)} test gorseli yuklendi\n")
    
    if len(test_dataset) == 0:
        print("[ERROR] Test gorseli bulunamadi!")
        print("[INFO] FIRE/Test klasorunde gorseller oldugundan emin olun")
        return
    
    # Output klasörü oluştur
    os.makedirs(output_dir, exist_ok=True)
    
    # Test görsellerini işle
    print("=" * 60)
    print("[INFERENCE] INFERENCE BASLIYOR")
    print("=" * 60)
    
    num_to_test = min(num_images, len(test_dataset))
    results = []  # Grafiksel ozet icin

    for idx in range(num_to_test):
        print(f"\n[IMAGE] Gorsel {idx + 1}/{num_to_test}")
        
        # Görseli al
        image_tensor, _ = test_dataset[idx]
        image_tensor = image_tensor.to(device)
        
        # Orijinal görseli al (görselleştirme için)
        item = test_dataset.data[idx]
        original_image = Image.open(item['image_path']).convert('RGB')
        
        # Inference
        with torch.no_grad():
            prediction = model([image_tensor])[0]
        
        # Sonuçları göster
        scores_np = prediction['scores'].cpu().numpy()
        valid_mask = scores_np >= threshold
        num_detections = int(valid_mask.sum())
        valid_scores = scores_np[valid_mask].tolist()
        print(f"  [OK] {num_detections} yangin tespit edildi")
        
        if num_detections > 0:
            print(f"  [SCORE] Guven skorlari: {valid_scores}")
        
        # Grafiksel ozet icin kaydet
        results.append({
            "file_name": item["file_name"],
            "num_detections": num_detections,
            "scores": valid_scores,
        })
        
        # Görselleştir ve kaydet
        save_path = os.path.join(output_dir, f"test_{idx + 1}_{item['file_name']}")
        visualize_prediction(original_image, prediction, save_path, threshold)
    
    # Grafiksel ozet olustur
    plot_test_summary(results, output_dir, threshold)
    
    print("\n" + "=" * 60)
    print("[OK] INFERENCE TAMAMLANDI")
    print("=" * 60)
    print(f"[SAVE] Sonuclar kaydedildi: {output_dir}/")
    print(f"[SAVE] Grafiksel ozet: {output_dir}/test_sonuclari_ozet.png")
    print(f"[INFO] {num_to_test} gorsel test edildi")


if __name__ == "__main__":
    # Test inference (varsayılan: .../maskrcnn_maskrcnn_fire_detection_best.pth)
    test_inference(
        model_path=None,  # None = best.pth (en iyi val loss, epoch 3)
        num_images=10,  # İlk 10 görseli test et
        threshold=0.5,  # %50 güven eşiği
        output_dir="test_results"
    )

