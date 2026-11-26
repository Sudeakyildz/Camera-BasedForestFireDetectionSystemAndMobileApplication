"""
YOLOv8 Orman Yangını Tespit Modeli Eğitim Scripti

NOT: YOLO-World eğitim gerektirmez (zero-shot model).
YOLO-World + YOLOv8 hibrit sistem kullanımı için:
- Bu script ile YOLOv8'i eğitin
- Sonra yolo_world_integration.py ile hibrit sistemi kullanın
"""

from ultralytics import YOLO
from pathlib import Path
import torch
import os

# OpenMP hatası için
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

def train_model(
    model_size='m',  # n, s, m, l, x
    epochs=100,
    imgsz=640,
    batch=16,
    data_yaml='data.yaml',
    project_name='forest_fire_detection'
):
    """
    YOLOv8 modelini eğitir
    
    Args:
        model_size: Model boyutu ('n', 's', 'm', 'l', 'x')
        epochs: Eğitim epoch sayısı
        imgsz: Görüntü boyutu
        batch: Batch size
        data_yaml: data.yaml dosyası yolu
        project_name: Proje adı
    """
    
    print("=" * 60)
    print("YOLOV8 ORMAN YANGINI TESBIT MODELI EGITIMI")
    print("=" * 60)
    
    # GPU kontrolü
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n[*] Cihaz: {device.upper()}")
    
    if device == 'cpu':
        print("[!] UYARI: GPU bulunamadi, CPU ile egitim yapilacak (yavas olabilir)")
        print("[!] Onerilen: Batch size'i kucultun (batch=8 veya 4)")
    
    # Model yolu
    model_path = f'yolov8{model_size}.pt'
    print(f"\n[*] Model: {model_path}")
    print(f"[*] Veri seti: {data_yaml}")
    print(f"[*] Epochs: {epochs}")
    print(f"[*] Görüntü boyutu: {imgsz}")
    print(f"[*] Batch size: {batch}")
    
    # data.yaml kontrolü
    if not Path(data_yaml).exists():
        print(f"\n[!] HATA: {data_yaml} dosyasi bulunamadi!")
        return
    
    # Model yükle
    print(f"\n[*] Model yukleniyor...")
    try:
        model = YOLO(model_path)
        print(f"[OK] Model yuklendi: {model_path}")
    except Exception as e:
        print(f"[!] HATA: Model yuklenemedi: {e}")
        return
    
    # Eğitim parametreleri
    train_params = {
        'data': data_yaml,
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch,
        'name': project_name,
        'project': 'runs/detect',
        'device': device,
        'save': True,
        'save_period': 10,  # Her 10 epoch'ta bir kaydet
        'val': True,  # Validation yap
        'plots': True,  # Grafikler oluştur
        'verbose': True,  # Detaylı çıktı
    }
    
    # CPU için batch size'ı küçült
    if device == 'cpu' and batch > 8:
        print(f"\n[!] CPU modunda batch size {batch}'dan 8'e dusuruldu")
        train_params['batch'] = 8
    
    print(f"\n[*] Egitim basliyor...")
    print("-" * 60)
    
    try:
        # Eğitim
        results = model.train(**train_params)
        
        print("\n" + "=" * 60)
        print("[OK] EGITIM TAMAMLANDI!")
        print("=" * 60)
        
        # Sonuçları göster
        print(f"\n[*] Egitilmis model:")
        print(f"    Best model: runs/detect/{project_name}/weights/best.pt")
        print(f"    Last model: runs/detect/{project_name}/weights/last.pt")
        
        print(f"\n[*] Grafikler ve sonuclar:")
        print(f"    runs/detect/{project_name}/")
        
        # Metrikleri göster (eğer varsa)
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
            print(f"\n[*] Final metrikler:")
            if 'metrics/mAP50(B)' in metrics:
                print(f"    mAP50: {metrics['metrics/mAP50(B)']:.4f}")
            if 'metrics/mAP50-95(B)' in metrics:
                print(f"    mAP50-95: {metrics['metrics/mAP50-95(B)']:.4f}")
        
        return results
        
    except Exception as e:
        print(f"\n[!] HATA: Egitim sirasinda hata olustu: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # ═══════════════════════════════════════════════════════════
    # AYARLAR - Burayı ihtiyacınıza göre düzenleyin
    # ═══════════════════════════════════════════════════════════
    
    # Model boyutu: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
    MODEL_SIZE = 'm'  # Önerilen: 'm' (orta, dengeli)
    
    # Eğitim parametreleri
    EPOCHS = 100      # Epoch sayısı
    IMGSZ = 640       # Görüntü boyutu (416, 512, 640, 1280)
    BATCH = 16        # Batch size (GPU belleğine göre: 8, 16, 32, 64)
    
    # Dosya yolları
    DATA_YAML = 'data.yaml'  # data.yaml dosyası yolu
    PROJECT_NAME = 'forest_fire_detection'  # Proje adı
    
    # Eğitimi başlat
    train_model(
        model_size=MODEL_SIZE,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        data_yaml=DATA_YAML,
        project_name=PROJECT_NAME
    )
    
    print("\n[*] Egitim scripti tamamlandi.")
    print("[*] Egitilmis modeli kullanmak icin:")
    print("    from ultralytics import YOLO")
    print(f"    model = YOLO('runs/detect/{PROJECT_NAME}/weights/best.pt')")
    print("    results = model.predict('test_image.jpg')")

