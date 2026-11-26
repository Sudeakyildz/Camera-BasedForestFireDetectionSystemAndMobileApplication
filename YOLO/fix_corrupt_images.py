"""
Bozuk görüntüleri tespit edip düzeltir
"""

from pathlib import Path
from PIL import Image
import os

def check_and_fix_corrupt_images(images_dir):
    """Bozuk görüntüleri bulur ve düzeltir"""
    
    print("=" * 60)
    print("BOZUK GORUNTU KONTROLU")
    print("=" * 60)
    
    images_path = Path(images_dir)
    corrupt_images = []
    
    # Tüm görüntüleri kontrol et
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    all_images = []
    for ext in image_extensions:
        all_images.extend(list(images_path.glob(f"*{ext}")))
        all_images.extend(list(images_path.glob(f"*{ext.upper()}")))
    
    print(f"\n[*] Toplam goruntu: {len(all_images)}")
    print(f"[*] Kontrol ediliyor...")
    
    for img_file in all_images:
        try:
            # Görüntüyü açmayı dene
            with Image.open(img_file) as img:
                img.verify()  # Görüntüyü doğrula
        except Exception as e:
            corrupt_images.append((img_file, str(e)))
            print(f"  [!] Bozuk: {img_file.name} - {e}")
    
    if corrupt_images:
        print(f"\n[!] Bulunan bozuk goruntu: {len(corrupt_images)}")
        print("\nBozuk goruntuler:")
        for img_file, error in corrupt_images:
            print(f"  - {img_file.name}: {error}")
        
        # Etiket dosyalarını da kontrol et
        labels_dir = Path(images_dir.replace('images', 'labels'))
        for img_file, _ in corrupt_images:
            label_file = labels_dir / f"{img_file.stem}.txt"
            if label_file.exists():
                print(f"  [*] Etiket dosyasi bulundu: {label_file.name}")
        
        return corrupt_images
    else:
        print("\n[OK] Bozuk goruntu bulunamadi!")
        return []

if __name__ == "__main__":
    # Tüm klasörleri kontrol et
    for split in ['train', 'val', 'test']:
        print(f"\n{'='*60}")
        print(f"{split.upper()} KLASORU")
        print('='*60)
        corrupt = check_and_fix_corrupt_images(f'images/{split}')
        
        if corrupt:
            print(f"\n[UYARI] {split} klasorunde {len(corrupt)} bozuk goruntu var!")
            print("[ONERI] Bu goruntuleri kaldirip etiketlerini de silin")

