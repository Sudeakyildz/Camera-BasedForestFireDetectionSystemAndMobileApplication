"""
Veri Seti Bölme Scripti
COCO'dan YOLO'ya dönüştürülmüş veri setini train/val/test olarak böler.
"""

import os
import shutil
import random
from pathlib import Path

def split_dataset(
    images_dir="images/all",
    labels_dir="labels/all",
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    seed=42
):
    """
    Veri setini train/val/test olarak böler.
    
    Args:
        images_dir: Tüm görüntülerin bulunduğu klasör
        labels_dir: Tüm etiketlerin bulunduğu klasör
        train_ratio: Train oranı (örn. 0.7 = %70)
        val_ratio: Validation oranı (örn. 0.2 = %20)
        test_ratio: Test oranı (örn. 0.1 = %10)
        seed: Random seed (tekrarlanabilirlik için)
    """
    
    # Oranlar toplamı 1 olmalı
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 0.001:
        print(f"❌ Hata: Oranların toplamı 1 olmalı! (Toplam: {total_ratio})")
        return
    
    # Klasörleri kontrol et
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    if not images_path.exists():
        print(f"❌ Hata: Görüntü klasörü bulunamadı: {images_dir}")
        return
    
    if not labels_path.exists():
        print(f"❌ Hata: Etiket klasörü bulunamadı: {labels_dir}")
        return
    
    # Görüntü dosyalarını bul
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(list(images_path.glob(f"*{ext}")))
        image_files.extend(list(images_path.glob(f"*{ext.upper()}")))
    
    if len(image_files) == 0:
        print(f"❌ Hata: Görüntü dosyası bulunamadı!")
        return
    
    print(f"✅ Bulunan görüntü sayısı: {len(image_files)}")
    
    # Random seed ayarla
    random.seed(seed)
    
    # Dosyaları karıştır
    image_files_shuffled = image_files.copy()
    random.shuffle(image_files_shuffled)
    
    # Bölme noktalarını hesapla
    total = len(image_files_shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_files = image_files_shuffled[:train_end]
    val_files = image_files_shuffled[train_end:val_end]
    test_files = image_files_shuffled[val_end:]
    
    print(f"\n📊 Bölme planı:")
    print(f"   Train:   {len(train_files)} görüntü (%{len(train_files)/total*100:.1f})")
    print(f"   Val:     {len(val_files)} görüntü (%{len(val_files)/total*100:.1f})")
    print(f"   Test:    {len(test_files)} görüntü (%{len(test_files)/total*100:.1f})")
    
    # Hedef klasörleri oluştur
    for split in ['train', 'val', 'test']:
        (Path(images_dir).parent / split).mkdir(parents=True, exist_ok=True)
        (Path(labels_dir).parent / split).mkdir(parents=True, exist_ok=True)
    
    # Dosyaları kopyala
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    copied_images = 0
    copied_labels = 0
    missing_labels = 0
    
    for split_name, files in splits.items():
        print(f"\n📁 {split_name.upper()} klasörüne kopyalanıyor...")
        
        for img_file in files:
            # Görüntüyü kopyala
            dst_img = Path(images_dir).parent / split_name / img_file.name
            shutil.copy2(img_file, dst_img)
            copied_images += 1
            
            # Etiket dosyasını bul ve kopyala
            label_file = labels_path / f"{img_file.stem}.txt"
            
            if label_file.exists():
                dst_label = Path(labels_dir).parent / split_name / label_file.name
                shutil.copy2(label_file, dst_label)
                copied_labels += 1
            else:
                # Etiket yoksa boş dosya oluştur (negative örnek)
                dst_label = Path(labels_dir).parent / split_name / label_file.name
                dst_label.touch()
                missing_labels += 1
    
    print(f"\n✅ Bölme tamamlandı!")
    print(f"   📸 Kopyalanan görüntü: {copied_images}")
    print(f"   📝 Kopyalanan etiket: {copied_labels}")
    if missing_labels > 0:
        print(f"   ⚠️  Eksik etiket (boş dosya oluşturuldu): {missing_labels}")
    
    # Klasör yapısını göster
    print(f"\n📂 Oluşturulan klasör yapısı:")
    print(f"   {Path(images_dir).parent}/")
    print(f"   ├── train/")
    print(f"   ├── val/")
    print(f"   └── test/")
    print(f"   {Path(labels_dir).parent}/")
    print(f"   ├── train/")
    print(f"   ├── val/")
    print(f"   └── test/")

if __name__ == "__main__":
    # ═══════════════════════════════════════════════════════════
    # AYARLAR - Burayı ihtiyacınıza göre düzenleyin
    # ═══════════════════════════════════════════════════════════
    
    print("📊 Veri Seti Bölme Scripti")
    print("=" * 50)
    
    split_dataset(
        images_dir="images/all",
        labels_dir="labels/all",
        train_ratio=0.7,    # %70 train
        val_ratio=0.2,      # %20 validation
        test_ratio=0.1,     # %10 test
        seed=42             # Tekrarlanabilirlik için
    )
    
    print("\n" + "=" * 50)
    print("✅ İşlem tamamlandı!")
    print("\n📌 Sonraki adım: data.yaml dosyasını güncelleyin")

