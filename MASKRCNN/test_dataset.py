"""
Dataset Test Scripti
VIA ve Roboflow verilerinin doğru yüklendiğini test eder.
"""

from fire_dataset import FireDataset
import torch
from torch.utils.data import DataLoader
from fire_dataset import collate_fn


def test_dataset():
    """Dataset'i test et"""
    print("[TEST] Dataset Test Ediliyor...\n")
    
    # Train dataset
    print("=" * 60)
    print("[TRAIN] TRAIN DATASET")
    print("=" * 60)
    train_dataset = FireDataset(mode="train", val_split=0.2)
    
    print(f"\n[OK] Train dataset boyutu: {len(train_dataset)}")
    
    if len(train_dataset) > 0:
        # İlk örneği test et
        print("\n[TEST] İlk örnek test ediliyor...")
        try:
            image, target = train_dataset[0]
            print(f"  [OK] Görsel shape: {image.shape}")
            print(f"  [OK] Boxes shape: {target['boxes'].shape}")
            print(f"  [OK] Labels shape: {target['labels'].shape}")
            print(f"  [OK] Masks shape: {target['masks'].shape}")
            print(f"  [OK] Image ID: {target['image_id'].item()}")
            
            if target['boxes'].shape[0] > 0:
                print(f"  [OK] İlk box: {target['boxes'][0]}")
                print(f"  [OK] İlk label: {target['labels'][0].item()}")
        except Exception as e:
            print(f"  [ERROR] Hata: {e}")
    
    # Val dataset
    print("\n" + "=" * 60)
    print("[VAL] VALIDATION DATASET")
    print("=" * 60)
    val_dataset = FireDataset(mode="val", val_split=0.2)
    
    print(f"\n[OK] Val dataset boyutu: {len(val_dataset)}")
    
    if len(val_dataset) > 0:
        # İlk örneği test et
        print("\n[TEST] İlk örnek test ediliyor...")
        try:
            image, target = val_dataset[0]
            print(f"  [OK] Görsel shape: {image.shape}")
            print(f"  [OK] Boxes shape: {target['boxes'].shape}")
            print(f"  [OK] Labels shape: {target['labels'].shape}")
            print(f"  [OK] Masks shape: {target['masks'].shape}")
        except Exception as e:
            print(f"  [ERROR] Hata: {e}")
    
    # DataLoader test
    print("\n" + "=" * 60)
    print("[DATALOADER] DATALOADER TEST")
    print("=" * 60)
    
    try:
        train_loader = DataLoader(
            train_dataset,
            batch_size=2,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_fn
        )
        
        print(f"[OK] DataLoader oluşturuldu")
        print(f"[OK] Batch sayısı: {len(train_loader)}")
        
        # Bir batch test et
        if len(train_loader) > 0:
            images, targets = next(iter(train_loader))
            print(f"  [OK] Batch görsel sayısı: {len(images)}")
            print(f"  [OK] İlk görsel shape: {images[0].shape}")
            print(f"  [OK] İlk target boxes: {targets[0]['boxes'].shape}")
            
    except Exception as e:
        print(f"  [ERROR] DataLoader hatası: {e}")
    
    # Test dataset (FIRE/Test klasöründeki görseller)
    print("\n" + "=" * 60)
    print("[TEST] TEST DATASET (FIRE/Test klasörü)")
    print("=" * 60)
    
    test_dataset = FireDataset(mode="test")
    
    print(f"\n[OK] Test dataset boyutu: {len(test_dataset)}")
    
    if len(test_dataset) > 0:
        # İlk örneği test et
        print("\n[TEST] İlk örnek test ediliyor...")
        try:
            image, target = test_dataset[0]
            print(f"  [OK] Görsel shape: {image.shape}")
            print(f"  [OK] Boxes shape: {target['boxes'].shape} (test için annotation yok)")
            print(f"  [OK] Labels shape: {target['labels'].shape}")
            print(f"  [OK] Masks shape: {target['masks'].shape}")
            print(f"  [OK] Image ID: {target['image_id'].item()}")
            print(f"  [INFO] Not: Test görsellerinde annotation yok, sadece görseller var")
        except Exception as e:
            print(f"  [ERROR] Hata: {e}")
    
    print("\n" + "=" * 60)
    print("[OK] TEST TAMAMLANDI")
    print("=" * 60)


if __name__ == "__main__":
    test_dataset()

