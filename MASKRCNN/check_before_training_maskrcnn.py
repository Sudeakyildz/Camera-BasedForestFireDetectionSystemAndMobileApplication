"""
Eğitim Öncesi Kontrol Scripti - Mask R-CNN
YOLO check_before_training.py ile aynı mantık: tüm hazırlıkların tamam olup olmadığını kontrol eder.
"""

from pathlib import Path
import yaml
import os


def check_before_training():
    """Eğitim öncesi tüm kontrolleri yapar"""

    print("=" * 60)
    print("MASK R-CNN EGITIM ONCESI KONTROL LISTESI")
    print("=" * 60)

    errors = []
    warnings = []

    # 1. data_maskrcnn.yaml kontrolü (YOLO'daki data.yaml karşılığı)
    print("\n[1] data_maskrcnn.yaml dosyasi kontrolu...")
    data_yaml = "data_maskrcnn.yaml"
    if Path(data_yaml).exists():
        try:
            with open(data_yaml, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            print("  [OK] data_maskrcnn.yaml mevcut")
            for key in ["path", "via_json", "roboflow_json", "via_images_dir", "roboflow_images_dir", "val_split", "names", "nc"]:
                if key in data:
                    print(f"  [OK] {key}: {data[key]}")
                else:
                    warnings.append(f"data_maskrcnn.yaml'da '{key}' eksik olabilir")
        except Exception as e:
            errors.append(f"data_maskrcnn.yaml okunamadi: {e}")
    else:
        errors.append("data_maskrcnn.yaml dosyasi bulunamadi!")

    # 2. JSON ve görsel klasörleri kontrolü (YOLO'daki images/labels kontrolüne karşılık)
    print("\n[2] Veri dosyalari ve klasorleri kontrolu...")
    if Path(data_yaml).exists():
        try:
            with open(data_yaml, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            path = cfg.get("path", ".")
            via_json = cfg.get("via_json", "MaskRcnn_coco.json")
            roboflow_json = cfg.get("roboflow_json", "Roboflow_coco.json")
            via_dir = cfg.get("via_images_dir", "FIRE/Train")
            robo_dir = cfg.get("roboflow_images_dir", "FIRE/trainn")
            test_dir = cfg.get("test_images_dir", "FIRE/Test")
            if path and path != ".":
                via_json = os.path.join(path, via_json)
                roboflow_json = os.path.join(path, roboflow_json)
                via_dir = os.path.join(path, via_dir)
                robo_dir = os.path.join(path, robo_dir)
                test_dir = os.path.join(path, test_dir)
            for label, filepath in [
                ("VIA JSON", via_json),
                ("Roboflow JSON", roboflow_json),
            ]:
                if Path(filepath).exists():
                    print(f"  [OK] {label}: {filepath}")
                else:
                    errors.append(f"{label} bulunamadi: {filepath}")
            for label, dirpath in [
                ("VIA goruntuleri", via_dir),
                ("Roboflow goruntuleri", robo_dir),
                ("Test goruntuleri", test_dir),
            ]:
                p = Path(dirpath)
                if p.exists():
                    count = len(list(p.glob("*.*")))
                    if count > 0:
                        print(f"  [OK] {label}: {count} dosya")
                    else:
                        warnings.append(f"{dirpath} klasorunde dosya yok")
                else:
                    errors.append(f"{label} klasoru bulunamadi: {dirpath}")
        except Exception as e:
            errors.append(f"Yaml sonrasi kontrol hatasi: {e}")

    # 3. fire_dataset ve collate_fn kontrolü
    print("\n[3] fire_dataset modulu kontrolu...")
    try:
        from fire_dataset import FireDataset, collate_fn
        print("  [OK] FireDataset ve collate_fn import edildi")
    except ImportError as e:
        errors.append(f"fire_dataset import edilemedi: {e}")

    # 4. PyTorch / torchvision kontrolü (YOLO'daki PyTorch/Ultralytics kontrolüne karşılık)
    print("\n[4] PyTorch / torchvision kontrolu...")
    try:
        import torch
        import torchvision
        print(f"  [OK] PyTorch {torch.__version__}")
        print(f"  [OK] torchvision {torchvision.__version__}")
        if torch.cuda.is_available():
            print("  [OK] CUDA kullanilabilir (GPU var)")
        else:
            warnings.append("CUDA yok (CPU modunda calisacak, yavas olabilir)")
    except ImportError as e:
        errors.append(f"PyTorch/torchvision: {e}")

    # 5. Özet
    print("\n" + "=" * 60)
    print("KONTROL SONUCLARI")
    print("=" * 60)

    if errors:
        print(f"\n[!] HATALAR ({len(errors)} adet):")
        for i, err in enumerate(errors, 1):
            print(f"  {i}. {err}")
        print("\n[!] LUTFEN HATALARI DUZELTIN VE TEKRAR KONTROL EDIN!")
        return False

    if warnings:
        print(f"\n[!] UYARILAR ({len(warnings)} adet):")
        for i, w in enumerate(warnings, 1):
            print(f"  {i}. {w}")
        print("\n[!] Uyarilar egitimi engellemez ama dikkate alinmasi onerilir")

    if not errors:
        print("\n[OK] TUM KONTROLLER BASARILI!")
        print("[OK] EGITIME BASLAYABILIRSINIZ!")
        print("\nEgitim komutu:")
        print("  python train_maskrcnn.py")
        return True

    return False


if __name__ == "__main__":
    check_before_training()
