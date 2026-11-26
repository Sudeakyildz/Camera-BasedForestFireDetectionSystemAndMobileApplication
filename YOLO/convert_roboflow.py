"""
Roboflow COCO JSON → YOLO Format Dönüştürücü
Roboflow'tan export edilen COCO formatını YOLO'ya çevirir.
"""

import json
from pathlib import Path
from collections import defaultdict
import sys

# Mask R-CNN dönüştürücü fonksiyonlarını import et
sys.path.append('.')
from coco_to_yolo import coco_bbox_to_yolo, segmentation_to_bbox

def convert_roboflow_to_yolo(
    roboflow_json_path,
    output_labels_dir,
    images_source_dir=None
):
    """
    Roboflow COCO JSON'unu YOLO formatına çevirir.
    
    Args:
        roboflow_json_path: Roboflow COCO JSON dosyası
        output_labels_dir: YOLO .txt dosyalarının kaydedileceği klasör
        images_source_dir: Görüntülerin bulunduğu klasör (opsiyonel, kontrol için)
    """
    
    print(f"[*] Roboflow COCO JSON dosyasi okunuyor: {roboflow_json_path}")
    
    try:
        with open(roboflow_json_path, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
    except Exception as e:
        print(f"[HATA] JSON okunamadi: {e}")
        return None
    
    # Klasör oluştur
    Path(output_labels_dir).mkdir(parents=True, exist_ok=True)
    
    # Image ID → Image bilgisi mapping
    images_dict = {}
    for img in coco_data['images']:
        images_dict[img['id']] = img
    
    # Category ID → Class ID mapping
    categories_dict = {}
    class_names = []
    for cat in coco_data['categories']:
        class_id = len(categories_dict)
        categories_dict[cat['id']] = class_id
        class_names.append(cat['name'])
    
    print(f"[OK] Bulunan siniflar: {class_names}")
    print(f"[OK] Toplam goruntu sayisi: {len(images_dict)}")
    print(f"[OK] Toplam annotation sayisi: {len(coco_data['annotations'])}")
    
    # Image ID → Annotations mapping
    annotations_dict = defaultdict(list)
    for ann in coco_data['annotations']:
        image_id = ann['image_id']
        annotations_dict[image_id].append(ann)
    
    # Her görüntü için YOLO formatında .txt dosyası oluştur
    converted_count = 0
    skipped_count = 0
    not_found_images = []
    
    for image_id, image_info in images_dict.items():
        file_name = image_info['file_name']
        img_width = image_info['width']
        img_height = image_info['height']
        
        # .txt dosya adı (resim adı ile aynı, uzantı .txt)
        base_name = Path(file_name).stem
        txt_file_path = Path(output_labels_dir) / f"{base_name}.txt"
        
        # Bu görüntüye ait annotation'ları al
        annotations = annotations_dict.get(image_id, [])
        
        if len(annotations) == 0:
            # Negative örnek (yangın yok) - boş dosya oluştur
            with open(txt_file_path, 'w') as f:
                pass
            skipped_count += 1
            continue
        
        # YOLO formatında satırlar
        yolo_lines = []
        
        for ann in annotations:
            category_id = ann['category_id']
            class_id = categories_dict.get(category_id)
            
            if class_id is None:
                print(f"[UYARI] category_id={category_id} bulunamadi, atlaniyor")
                continue
            
            # Önce COCO bbox'ını kullan (varsa)
            if 'bbox' in ann and ann['bbox']:
                bbox = ann['bbox']
            # Yoksa segmentasyon polygon'dan bbox hesapla
            elif 'segmentation' in ann and ann['segmentation']:
                bbox = segmentation_to_bbox(ann['segmentation'])
                if bbox is None:
                    continue
            else:
                continue
            
            # YOLO formatına çevir
            x_center, y_center, width_norm, height_norm = coco_bbox_to_yolo(
                bbox, img_width, img_height
            )
            
            # YOLO format: class_id x_center y_center width height
            yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}"
            yolo_lines.append(yolo_line)
        
        # .txt dosyasını yaz
        with open(txt_file_path, 'w') as f:
            f.write('\n'.join(yolo_lines))
            if yolo_lines:
                f.write('\n')
        
        if yolo_lines:
            converted_count += 1
    
    print(f"\n[OK] Donusturme tamamlandi!")
    print(f"   [-] Etiketlenmis goruntu: {converted_count}")
    print(f"   [-] Bos (negative) goruntu: {skipped_count}")
    print(f"   [-] Etiket dosyalari: {output_labels_dir}")
    
    return class_names

def organize_roboflow_images(
    roboflow_images_dir="FIRE/trainn",
    labels_dir="labels/roboflow",
    output_images_dir="images",
    output_labels_dir="labels"
):
    """
    Roboflow görüntülerini organize eder ve train setine ekler.
    """
    
    print("\n" + "=" * 60)
    print("ROBOFLOW GORUNTULERI ORGANIZE EDILIYOR")
    print("=" * 60)
    
    roboflow_path = Path(roboflow_images_dir)
    labels_path = Path(labels_dir)
    
    if not roboflow_path.exists():
        print(f"[HATA] Bulunamadi: {roboflow_images_dir}")
        return
    
    # Görüntü dosyalarını bul
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    images = []
    for ext in image_extensions:
        images.extend(list(roboflow_path.glob(f"*{ext}")))
        images.extend(list(roboflow_path.glob(f"*{ext.upper()}")))
    
    print(f"[*] Roboflow goruntu sayisi: {len(images)}")
    
    # Mevcut etiketleri kontrol et
    existing_labels = {}
    if labels_path.exists():
        for label_file in labels_path.glob("*.txt"):
            label_stem = label_file.stem
            existing_labels[label_stem] = label_file
        print(f"[*] Mevcut Roboflow etiket sayisi: {len(existing_labels)}")
    
    # Train klasörlerine ekle
    train_images_dir = Path(output_images_dir) / "train"
    train_labels_dir = Path(output_labels_dir) / "train"
    
    train_images_dir.mkdir(parents=True, exist_ok=True)
    train_labels_dir.mkdir(parents=True, exist_ok=True)
    
    added_count = 0
    with_label_count = 0
    without_label_count = 0
    
    import shutil
    
    print(f"\n[*] Train klasorune ekleniyor...")
    
    for img_file in images:
        img_stem = img_file.stem
        dst_img = train_images_dir / img_file.name
        
        # Görüntüyü kopyala
        shutil.copy2(img_file, dst_img)
        added_count += 1
        
        # Etiket var mı kontrol et
        if img_stem in existing_labels:
            src_label = existing_labels[img_stem]
            dst_label = train_labels_dir / f"{img_stem}.txt"
            shutil.copy2(src_label, dst_label)
            with_label_count += 1
        else:
            # Boş etiket dosyası oluştur
            dst_label = train_labels_dir / f"{img_stem}.txt"
            dst_label.touch()
            without_label_count += 1
    
    print(f"\n[OK] Roboflow goruntuleri eklendi!")
    print(f"   [-] Eklenen goruntu: {added_count}")
    print(f"   [-] Etiketli: {with_label_count}")
    print(f"   [-] Etiketsiz: {without_label_count}")
    
    # Yeni toplam sayıları göster
    train_count = len(list(train_images_dir.glob("*.*")))
    print(f"\n[*] Train klasorundeki toplam goruntu: {train_count}")

if __name__ == "__main__":
    print("=" * 60)
    print("ROBOFLOW COCO -> YOLO DONUSTURUCU")
    print("=" * 60)
    
    # 1. Roboflow JSON'unu YOLO formatına çevir
    class_names = convert_roboflow_to_yolo(
        roboflow_json_path="Roboflow_coco.json",
        output_labels_dir="labels/roboflow"
    )
    
    if class_names:
        # 2. Roboflow görüntülerini train klasörüne ekle
        organize_roboflow_images(
            roboflow_images_dir="FIRE/trainn",
            labels_dir="labels/roboflow",
            output_images_dir="images",
            output_labels_dir="labels"
        )
    
    print("\n" + "=" * 60)
    print("[OK] Tum islemler tamamlandi!")



