"""
YOLO Format Bbox Görselleştirme
YOLO etiketlerini görüntü üzerinde gösterir (doğrulama için).
"""

import cv2
import numpy as np
from pathlib import Path
import random

def draw_yolo_bbox(image, bbox, class_id, class_names, color=None):
    """
    YOLO formatında bbox'ı görüntü üzerine çizer.
    
    Args:
        image: OpenCV görüntü (BGR formatında)
        bbox: [x_center, y_center, width, height] (0-1 arası normalize)
        class_id: Sınıf ID'si
        class_names: Sınıf isimleri listesi
        color: BGR renk (opsiyonel)
    """
    h, w = image.shape[:2]
    
    # Normalize koordinatları piksel değerlerine çevir
    x_center = bbox[0] * w
    y_center = bbox[1] * h
    box_width = bbox[2] * w
    box_height = bbox[3] * h
    
    # Köşe koordinatlarını hesapla
    x_min = int(x_center - box_width / 2)
    y_min = int(y_center - box_height / 2)
    x_max = int(x_center + box_width / 2)
    y_max = int(y_center + box_height / 2)
    
    # Sınırları kontrol et
    x_min = max(0, min(x_min, w))
    y_min = max(0, min(y_min, h))
    x_max = max(0, min(x_max, w))
    y_max = max(0, min(y_max, h))
    
    # Renk belirle
    if color is None:
        # Her sınıf için farklı renk
        colors = [
            (0, 0, 255),    # Kırmızı (fire)
            (255, 0, 0),    # Mavi (smoke)
            (0, 255, 0),    # Yeşil
            (0, 255, 255),  # Sarı
            (255, 0, 255),  # Magenta
        ]
        color = colors[class_id % len(colors)]
    
    # Bbox çiz
    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, 2)
    
    # Sınıf etiketi ekle
    if class_id < len(class_names):
        label = class_names[class_id]
    else:
        label = f"Class {class_id}"
    
    # Etiket arka planı
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    label_y = max(y_min, label_size[1] + 10)
    
    cv2.rectangle(
        image,
        (x_min, label_y - label_size[1] - 10),
        (x_min + label_size[0], label_y + 5),
        color,
        -1
    )
    
    cv2.putText(
        image,
        label,
        (x_min, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    
    return image

def visualize_yolo_labels(
    images_dir,
    labels_dir,
    class_names=None,
    num_samples=10,
    output_dir="visualizations"
):
    """
    YOLO etiketlerini görselleştirir.
    
    Args:
        images_dir: Görüntülerin bulunduğu klasör
        labels_dir: Etiketlerin bulunduğu klasör
        class_names: Sınıf isimleri listesi (None ise classes.txt'den okur)
        num_samples: Görselleştirilecek örnek sayısı
        output_dir: Görselleştirmelerin kaydedileceği klasör
    """
    
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    if not images_path.exists():
        print(f"❌ Hata: Görüntü klasörü bulunamadı: {images_dir}")
        return
    
    if not labels_path.exists():
        print(f"❌ Hata: Etiket klasörü bulunamadı: {labels_dir}")
        return
    
    # Sınıf isimlerini yükle
    if class_names is None:
        classes_file = Path(labels_dir).parent / "classes.txt"
        if classes_file.exists():
            with open(classes_file, 'r', encoding='utf-8') as f:
                class_names = [line.strip() for line in f.readlines()]
        else:
            class_names = ["fire", "smoke"]  # Varsayılan
            print(f"⚠️  classes.txt bulunamadı, varsayılan sınıflar kullanılıyor")
    
    print(f"✅ Sınıflar: {class_names}")
    
    # Görüntü dosyalarını bul
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(list(images_path.glob(f"*{ext}")))
        image_files.extend(list(images_path.glob(f"*{ext.upper()}")))
    
    if len(image_files) == 0:
        print(f"❌ Hata: Görüntü dosyası bulunamadı!")
        return
    
    # Etiketli görüntüleri filtrele
    labeled_images = []
    for img_file in image_files:
        label_file = labels_path / f"{img_file.stem}.txt"
        if label_file.exists():
            with open(label_file, 'r') as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]
            if len(lines) > 0:  # Boş değilse
                labeled_images.append((img_file, label_file, lines))
    
    if len(labeled_images) == 0:
        print(f"❌ Hata: Etiketli görüntü bulunamadı!")
        return
    
    print(f"✅ Bulunan etiketli görüntü: {len(labeled_images)}")
    
    # Örnekleri rastgele seç
    num_samples = min(num_samples, len(labeled_images))
    samples = random.sample(labeled_images, num_samples)
    
    # Çıktı klasörünü oluştur
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n🎨 Görselleştirme başlıyor...")
    
    for idx, (img_file, label_file, label_lines) in enumerate(samples, 1):
        # Görüntüyü yükle
        image = cv2.imread(str(img_file))
        if image is None:
            print(f"⚠️  Görüntü yüklenemedi: {img_file.name}")
            continue
        
        # Her bbox'ı çiz
        for line in label_lines:
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                bbox = [float(x) for x in parts[1:5]]
                
                image = draw_yolo_bbox(image, bbox, class_id, class_names)
        
        # Kaydet
        output_file = output_path / f"{idx:03d}_{img_file.stem}_annotated.jpg"
        cv2.imwrite(str(output_file), image)
        
        print(f"   ✅ {idx}/{num_samples}: {img_file.name} → {output_file.name}")
    
    print(f"\n✅ Görselleştirme tamamlandı!")
    print(f"   📁 Çıktı klasörü: {output_dir}")
    print(f"   📸 Görselleştirilen görüntü: {num_samples}")

if __name__ == "__main__":
    # ═══════════════════════════════════════════════════════════
    # AYARLAR
    # ═══════════════════════════════════════════════════════════
    
    print("🎨 YOLO Bbox Görselleştirme")
    print("=" * 50)
    
    visualize_yolo_labels(
        images_dir="images/all",
        labels_dir="labels/all",
        class_names=None,  # None ise classes.txt'den okur
        num_samples=10,    # Kaç örnek görselleştirilecek
        output_dir="visualizations"
    )

