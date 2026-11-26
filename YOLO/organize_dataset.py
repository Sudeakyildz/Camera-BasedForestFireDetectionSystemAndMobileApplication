"""
Veri Seti Organizasyon Scripti
FIRE klasöründeki görüntüleri YOLOv8 formatına uygun şekilde organize eder.
"""

import shutil
from pathlib import Path
import os

def organize_fire_dataset(
    fire_train_dir="FIRE/Train",
    fire_test_dir="FIRE/Test",
    labels_dir="labels/all",
    output_images_dir="images",
    output_labels_dir="labels"
):
    """
    FIRE klasöründeki görüntüleri YOLO formatına uygun şekilde organize eder.
    
    Args:
        fire_train_dir: FIRE/Train klasörü yolu
        fire_test_dir: FIRE/Test klasörü yolu
        labels_dir: Mevcut etiket klasörü
        output_images_dir: Çıktı görüntü klasörü (images/)
        output_labels_dir: Çıktı etiket klasörü (labels/)
    """
    
    print("=" * 60)
    print("VERI SETI ORGANIZASYON")
    print("=" * 60)
    
    fire_train_path = Path(fire_train_dir)
    fire_test_path = Path(fire_test_dir)
    labels_path = Path(labels_dir)
    
    # Klasörleri kontrol et
    if not fire_train_path.exists():
        print(f"[HATA] Bulunamadi: {fire_train_dir}")
        return
    
    # Çıktı klasörlerini oluştur
    train_images_dir = Path(output_images_dir) / "train"
    val_images_dir = Path(output_images_dir) / "val"
    test_images_dir = Path(output_images_dir) / "test"
    
    train_labels_dir = Path(output_labels_dir) / "train"
    val_labels_dir = Path(output_labels_dir) / "val"
    test_labels_dir = Path(output_labels_dir) / "test"
    
    for dir_path in [train_images_dir, val_images_dir, test_images_dir,
                     train_labels_dir, val_labels_dir, test_labels_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[*] Klasorler olusturuldu")
    print(f"    Images: {output_images_dir}/")
    print(f"    Labels: {output_labels_dir}/")
    
    # Train görüntülerini kontrol et
    train_images = []
    if fire_train_path.exists():
        # PNG dosyaları
        train_images.extend(list(fire_train_path.glob("*.png")))
        train_images.extend(list(fire_train_path.glob("*.PNG")))
        # JPG dosyaları
        train_images.extend(list(fire_train_path.glob("*.jpg")))
        train_images.extend(list(fire_train_path.glob("*.JPG")))
        train_images.extend(list(fire_train_path.glob("*.jpeg")))
        train_images.extend(list(fire_train_path.glob("*.JPEG")))
    
    print(f"\n[*] Train klasorunden bulunan goruntu: {len(train_images)}")
    
    # Test görüntülerini kontrol et
    test_images = []
    if fire_test_path.exists():
        test_images.extend(list(fire_test_path.glob("*.png")))
        test_images.extend(list(fire_test_path.glob("*.PNG")))
        test_images.extend(list(fire_test_path.glob("*.jpg")))
        test_images.extend(list(fire_test_path.glob("*.JPG")))
        test_images.extend(list(fire_test_path.glob("*.jpeg")))
        test_images.extend(list(fire_test_path.glob("*.JPEG")))
    
    print(f"[*] Test klasorunden bulunan goruntu: {len(test_images)}")
    
    # Mevcut etiketleri kontrol et
    existing_labels = {}
    if labels_path.exists():
        for label_file in labels_path.glob("*.txt"):
            # Dosya adından uzantıyı kaldır
            label_stem = label_file.stem
            existing_labels[label_stem] = label_file
    
    print(f"[*] Mevcut etiket dosyasi: {len(existing_labels)}")
    
    # Train görüntülerini kopyala ve etiketleri eşleştir
    train_copied = 0
    train_with_labels = 0
    train_no_labels = 0
    
    print(f"\n[*] Train goruntuleri kopyalaniyor...")
    
    for img_file in train_images:
        img_stem = img_file.stem
        dst_img = train_images_dir / img_file.name
        
        # Görüntüyü kopyala
        shutil.copy2(img_file, dst_img)
        train_copied += 1
        
        # Etiket var mı kontrol et
        if img_stem in existing_labels:
            # Etiket dosyasını kopyala
            src_label = existing_labels[img_stem]
            dst_label = train_labels_dir / f"{img_stem}.txt"
            shutil.copy2(src_label, dst_label)
            train_with_labels += 1
        else:
            # Boş etiket dosyası oluştur (negative örnek olabilir)
            dst_label = train_labels_dir / f"{img_stem}.txt"
            dst_label.touch()
            train_no_labels += 1
    
    # Test görüntülerini kopyala
    test_copied = 0
    test_with_labels = 0
    test_no_labels = 0
    
    print(f"\n[*] Test goruntuleri kopyalaniyor...")
    
    for img_file in test_images:
        img_stem = img_file.stem
        dst_img = test_images_dir / img_file.name
        
        # Görüntüyü kopyala
        shutil.copy2(img_file, dst_img)
        test_copied += 1
        
        # Etiket var mı kontrol et
        if img_stem in existing_labels:
            src_label = existing_labels[img_stem]
            dst_label = test_labels_dir / f"{img_stem}.txt"
            shutil.copy2(src_label, dst_label)
            test_with_labels += 1
        else:
            # Boş etiket dosyası oluştur
            dst_label = test_labels_dir / f"{img_stem}.txt"
            dst_label.touch()
            test_no_labels += 1
    
    # Train'den %20'sini validation'a taşı
    print(f"\n[*] Validation seti olusturuluyor...")
    
    train_image_files = list(train_images_dir.glob("*.*"))
    import random
    random.seed(42)
    random.shuffle(train_image_files)
    
    val_count = int(len(train_image_files) * 0.2)
    val_files = train_image_files[:val_count]
    
    val_moved = 0
    for img_file in val_files:
        img_stem = img_file.stem
        
        # Görüntüyü taşı
        dst_img = val_images_dir / img_file.name
        shutil.move(str(img_file), str(dst_img))
        
        # Etiket dosyasını taşı
        src_label = train_labels_dir / f"{img_stem}.txt"
        if src_label.exists():
            dst_label = val_labels_dir / f"{img_stem}.txt"
            shutil.move(str(src_label), str(dst_label))
        
        val_moved += 1
    
    # Özet
    print("\n" + "=" * 60)
    print("ORGANIZASYON TAMAMLANDI!")
    print("=" * 60)
    
    print(f"\nTRAIN:")
    print(f"  Goruntu: {len(list(train_images_dir.glob('*.*')))}")
    print(f"  Etiketli: {train_with_labels}")
    print(f"  Etiketsiz: {train_no_labels}")
    
    print(f"\nVALIDATION:")
    print(f"  Goruntu: {val_moved}")
    
    print(f"\nTEST:")
    print(f"  Goruntu: {len(list(test_images_dir.glob('*.*')))}")
    print(f"  Etiketli: {test_with_labels}")
    print(f"  Etiketsiz: {test_no_labels}")
    
    print(f"\n[OK] Veri seti hazir!")
    print(f"    {output_images_dir}/train/")
    print(f"    {output_images_dir}/val/")
    print(f"    {output_images_dir}/test/")
    
    # data.yaml'ı güncelle
    update_yaml(output_images_dir, output_labels_dir)

def update_yaml(images_dir="images", labels_dir="labels"):
    """data.yaml dosyasını günceller"""
    yaml_path = Path("data.yaml")
    
    if not yaml_path.exists():
        print("[UYARI] data.yaml bulunamadi, olusturuluyor...")
    
    yaml_content = f"""# YOLOv8 Orman Yangini Tespit Veri Seti
# Mask R-CNN (COCO) formatindan donusturulmustur

path: {Path('.').absolute()}  # dataset root dir
train: {images_dir}/train  # train images (relative to 'path')
val: {images_dir}/val      # val images (relative to 'path')
test: {images_dir}/test    # test images (optional, relative to 'path')

# Classes
names:
  0: fire

# Number of classes
nc: 1
"""
    
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"\n[OK] data.yaml guncellendi!")

if __name__ == "__main__":
    organize_fire_dataset(
        fire_train_dir="FIRE/Train",
        fire_test_dir="FIRE/Test",
        labels_dir="labels/all",
        output_images_dir="images",
        output_labels_dir="labels"
    )



