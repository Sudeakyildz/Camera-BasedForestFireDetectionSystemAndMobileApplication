"""
Eğitim Öncesi Kontrol Scripti
Tüm hazırlıkların tamam olup olmadığını kontrol eder
"""

from pathlib import Path
import yaml

def check_before_training():
    """Eğitim öncesi tüm kontrolleri yapar"""
    
    print("=" * 60)
    print("EGITIM ONCESI KONTROL LISTESI")
    print("=" * 60)
    
    errors = []
    warnings = []
    
    # 1. data.yaml kontrolü
    print("\n[1] data.yaml dosyasi kontrolu...")
    if Path('data.yaml').exists():
        try:
            with open('data.yaml', 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            
            print("  [OK] data.yaml dosyasi mevcut")
            
            # İçerik kontrolü
            required_keys = ['path', 'train', 'val', 'names']
            for key in required_keys:
                if key not in data:
                    errors.append(f"data.yaml'da '{key}' eksik!")
                else:
                    print(f"  [OK] {key}: {data[key]}")
        except Exception as e:
            errors.append(f"data.yaml okunamadi: {e}")
    else:
        errors.append("data.yaml dosyasi bulunamadi!")
    
    # 2. Görüntü klasörleri kontrolü
    print("\n[2] Goruntu klasorleri kontrolu...")
    image_dirs = {
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test'
    }
    
    image_counts = {}
    for split, dir_path in image_dirs.items():
        path = Path(dir_path)
        if path.exists():
            count = len(list(path.glob('*.*')))
            image_counts[split] = count
            if count > 0:
                print(f"  [OK] {split}: {count} goruntu")
            else:
                warnings.append(f"{split} klasorunde goruntu yok!")
        else:
            errors.append(f"{dir_path} klasoru bulunamadi!")
    
    # 3. Etiket klasörleri kontrolü
    print("\n[3] Etiket klasorleri kontrolu...")
    label_dirs = {
        'train': 'labels/train',
        'val': 'labels/val',
        'test': 'labels/test'
    }
    
    label_counts = {}
    for split, dir_path in label_dirs.items():
        path = Path(dir_path)
        if path.exists():
            count = len(list(path.glob('*.txt')))
            label_counts[split] = count
            if count > 0:
                print(f"  [OK] {split}: {count} etiket")
            else:
                warnings.append(f"{split} klasorunde etiket yok!")
        else:
            errors.append(f"{dir_path} klasoru bulunamadi!")
    
    # 4. Görüntü-Etiket eşleşmesi kontrolü
    print("\n[4] Goruntu-Etiket eslesmesi kontrolu...")
    for split in ['train', 'val', 'test']:
        img_dir = Path(f'images/{split}')
        label_dir = Path(f'labels/{split}')
        
        if img_dir.exists() and label_dir.exists():
            # Görüntü dosyalarını bul
            img_files = {f.stem for f in img_dir.glob('*.*')}
            label_files = {f.stem for f in label_dir.glob('*.txt')}
            
            # Eşleşmeyen dosyalar
            missing_labels = img_files - label_files
            missing_images = label_files - img_files
            
            if missing_labels:
                warnings.append(f"{split}: {len(missing_labels)} goruntu icin etiket yok")
            if missing_images:
                warnings.append(f"{split}: {len(missing_images)} etiket icin goruntu yok")
            
            if not missing_labels and not missing_images:
                print(f"  [OK] {split}: Tum goruntuler ve etiketler eslesiyor")
    
    # 5. Ultralytics kurulumu kontrolü
    print("\n[5] Ultralytics kurulumu kontrolu...")
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"  [OK] Ultralytics kurulu (versiyon: {ultralytics.__version__})")
    except ImportError:
        errors.append("Ultralytics kurulu degil! 'pip install ultralytics' calistirin")
    
    # 6. PyTorch kontrolü
    print("\n[6] PyTorch kontrolu...")
    try:
        import torch
        print(f"  [OK] PyTorch kurulu (versiyon: {torch.__version__})")
        if torch.cuda.is_available():
            print(f"  [OK] CUDA kullanilabilir (GPU var)")
        else:
            warnings.append("CUDA kullanilamiyor (CPU modunda calisacak, yavas olabilir)")
    except ImportError:
        errors.append("PyTorch kurulu degil!")
    
    # 7. Veri seti boyutu kontrolü
    print("\n[7] Veri seti boyutu kontrolu...")
    total_images = sum(image_counts.values())
    total_labels = sum(label_counts.values())
    
    print(f"  [-] Toplam goruntu: {total_images}")
    print(f"  [-] Toplam etiket: {total_labels}")
    
    if total_images < 100:
        warnings.append(f"Veri seti cok kucuk ({total_images} goruntu). Egitim icin en az 500-1000 goruntu onerilir")
    elif total_images < 500:
        warnings.append(f"Veri seti kucuk ({total_images} goruntu). Daha iyi sonuc icin daha fazla veri ekleyin")
    else:
        print(f"  [OK] Veri seti boyutu yeterli ({total_images} goruntu)")
    
    # 8. Train/Val oranı kontrolü
    print("\n[8] Train/Val orani kontrolu...")
    if 'train' in image_counts and 'val' in image_counts:
        if image_counts['val'] > 0:
            ratio = image_counts['train'] / image_counts['val']
            print(f"  [-] Train/Val orani: {ratio:.2f}:1")
            if ratio < 3:
                warnings.append("Val seti cok buyuk (Train/Val orani 3:1'den az)")
            elif ratio > 10:
                warnings.append("Val seti cok kucuk (Train/Val orani 10:1'den fazla)")
            else:
                print(f"  [OK] Train/Val orani uygun")
        else:
            warnings.append("Validation seti bos!")
    
    # Özet
    print("\n" + "=" * 60)
    print("KONTROL SONUCLARI")
    print("=" * 60)
    
    if errors:
        print(f"\n[!] HATALAR ({len(errors)} adet):")
        for i, error in enumerate(errors, 1):
            print(f"  {i}. {error}")
        print("\n[!] LUTFEN HATALARI DUZELTIN VE TEKRAR KONTROL EDIN!")
        return False
    
    if warnings:
        print(f"\n[!] UYARILAR ({len(warnings)} adet):")
        for i, warning in enumerate(warnings, 1):
            print(f"  {i}. {warning}")
        print("\n[!] Uyarilar egitimi engellemez ama dikkate alinmasi onerilir")
    
    if not errors:
        print("\n[OK] TUM KONTROLLER BASARILI!")
        print("[OK] EGITIME BASLAYABILIRSINIZ!")
        print("\nEgitim komutu:")
        print("  python train_yolo.py")
        print("  veya")
        print("  yolo detect train model=yolov8m.pt data=data.yaml epochs=100")
        return True
    
    return False


if __name__ == "__main__":
    check_before_training()



