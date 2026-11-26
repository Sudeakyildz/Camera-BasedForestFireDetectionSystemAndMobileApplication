# 🔥 Mask R-CNN Yangın Tespiti

Bu proje, VIA (VGG Image Annotator) ve Roboflow'dan gelen iki farklı veri kaynağını birleştirerek Mask R-CNN modeli eğitir.

## 📋 İçindekiler

- [Özellikler](#özellikler)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Dosya Yapısı](#dosya-yapısı)
- [Nasıl Çalışır?](#nasıl-çalışır)

## ✨ Özellikler

- ✅ **İki Kaynak Birleştirme**: VIA ve Roboflow verilerini aynı anda kullanır
- ✅ **Otomatik Format Dönüşümü**: Farklı JSON formatlarını otomatik çevirir
- ✅ **Polygon → Maske**: Polygon koordinatlarını binary maskelere çevirir
- ✅ **Train/Val/Test Ayrımı**: Otomatik train-validation split + Test seti desteği
- ✅ **Test Modu**: FIRE/Test klasöründeki görselleri test için kullanır
- ✅ **Mask R-CNN Uyumlu**: PyTorch Mask R-CNN ile direkt kullanılabilir

## 🚀 Kurulum

### Gereksinimler

```bash
pip install torch torchvision
pip install pycocotools
pip install pillow numpy
```

### Dosya Yapısı

Projenizin şu yapıda olması gerekir:

```
MASKRCNN/
├── MaskRcnn_coco.json          # VIA'dan gelen JSON
├── Roboflow_coco.json          # Roboflow'dan gelen JSON
├── FIRE/
│   ├── Train/                  # VIA görselleri (PNG)
│   ├── trainn/                 # Roboflow görselleri (JPG)
│   └── Test/                   # Test görselleri (JPG/PNG)
├── fire_dataset.py              # Dataset sınıfı
├── train_maskrcnn.py           # Eğitim scripti
├── test_dataset.py              # Dataset test scripti
└── test_inference.py           # Test görselleri üzerinde inference
```

## 📖 Kullanım

### 1. Dataset'i Test Et

Önce dataset'in doğru yüklendiğini kontrol edin:

```bash
python test_dataset.py
```

Bu script:
- VIA ve Roboflow verilerini yükler
- Train/Val ayrımını gösterir
- Test görsellerini yükler (FIRE/Test)
- İlk örnekleri test eder
- DataLoader'ı test eder

### 2. Model Eğitimi

```bash
python train_maskrcnn.py
```

Bu script:
- Her iki kaynaktan verileri yükler
- Mask R-CNN modelini oluşturur
- Modeli eğitir
- Her 5 epoch'ta bir modeli kaydeder

### 3. Test Görselleri Üzerinde Inference

Model eğitildikten sonra, test görselleri üzerinde tahmin yapın:

```bash
python test_inference.py
```

Bu script:
- Eğitilmiş modeli yükler
- FIRE/Test klasöründeki görselleri test eder
- Yangın tespiti sonuçlarını görselleştirir
- Sonuçları `test_results/` klasörüne kaydeder

### 4. Dataset'i Kendi Kodunuzda Kullanın

```python
from fire_dataset import FireDataset, collate_fn
from torch.utils.data import DataLoader

# Train dataset
train_dataset = FireDataset(
    via_json_path="MaskRcnn_coco.json",
    roboflow_json_path="Roboflow_coco.json",
    via_images_dir="FIRE/Train",
    roboflow_images_dir="FIRE/trainn",
    mode="train",
    val_split=0.2
)

# Validation dataset
val_dataset = FireDataset(mode="val", val_split=0.2)

# Test dataset (FIRE/Test klasöründeki görseller)
test_dataset = FireDataset(mode="test")

# DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=collate_fn
)

# Kullanım
for images, targets in train_loader:
    # images: List[Tensor] - Her görsel bir tensor
    # targets: List[Dict] - Her görsel için boxes, labels, masks
    pass
```

## 🧠 Nasıl Çalışır?

### 1️⃣ Veri Yükleme

`FireDataset` sınıfı iki farklı kaynaktan veri yükler:

- **VIA JSON**: `MaskRcnn_coco.json` dosyasını okur
- **Roboflow JSON**: `Roboflow_coco.json` dosyasını okur

Her iki kaynak da COCO formatında ama farklı yapılarda olabilir.

### 2️⃣ Format Dönüşümü

Her iki kaynak da aynı ortak formata çevrilir:

```python
{
    'source': 'via' veya 'roboflow',
    'file_name': 'görsel_adı.png',
    'image_id': 123,
    'width': 800,
    'height': 600,
    'annotations': [...],
    'image_path': 'FIRE/Train/görsel_adı.png'
}
```

### 3️⃣ Polygon → Maske Dönüşümü

Polygon koordinatları binary maskelere çevrilir:

```python
# Polygon: [x1, y1, x2, y2, x3, y3, ...]
# ↓
# Binary Mask: numpy array (height x width)
```

### 4️⃣ Train/Val/Test Ayrımı

Veriler otomatik olarak train ve validation setlerine ayrılır:

- **Train**: %80 (eğitim için)
- **Val**: %20 (doğrulama için)
- **Test**: FIRE/Test klasöründeki görseller (inference için)

### 5️⃣ Mask R-CNN Formatı

Dataset, Mask R-CNN'in beklediği formatta veri döndürür:

```python
image, target = dataset[0]

# image: Tensor (3, H, W) - RGB görsel
# target: Dict {
#     'boxes': Tensor (N, 4) - Bounding boxes
#     'labels': Tensor (N,) - Sınıf etiketleri
#     'masks': Tensor (N, H, W) - Binary maskeler
#     'image_id': Tensor (1,) - Görsel ID
# }

# Test modu için (annotation yok):
test_dataset = FireDataset(mode="test")
image, target = test_dataset[0]
# target['boxes'] = Tensor (0, 4) - Boş (annotation yok)
# target['labels'] = Tensor (0,) - Boş
# target['masks'] = Tensor (0, H, W) - Boş
```

## 🔑 Önemli Noktalar

### ❌ JSON'ları Birleştirmedik

İki JSON dosyasını tek bir dosyaya birleştirmedik çünkü:
- Formatlar farklı olabilir
- Riskli ve gereksiz
- Dataset sınıfı zaten her ikisini de okuyor

### ✅ Ortak "Çevirici" Kullandık

`FireDataset` sınıfı bir "çevirici" gibi çalışır:
- Hangi kaynaktan gelirse gelsin
- Hepsi Mask R-CNN'in anlayacağı hale çevrilir

### ✅ Maskeler Önemli

Mask R-CNN JSON formatını değil, **maskeleri** önemser:
- Polygon → Maske çevirimi yapılır
- Model sadece maskelere bakar
- JSON formatı artık önemsiz

## 📊 Veri İstatistikleri

Script çalıştırıldığında şu bilgileri gösterir:

```
📂 VIA verileri yükleniyor: MaskRcnn_coco.json
✅ VIA: 864 görsel yüklendi
📂 Roboflow verileri yükleniyor: Roboflow_coco.json
✅ Roboflow: 13473 görsel yüklendi
🎯 Train seti: 11469 görsel
🎯 Validation seti: 2868 görsel
📊 Toplam: 14337 görsel (Train: 11469, Val: 2868)

📂 Test görselleri yükleniyor: FIRE/Test
✅ Test seti: 891 görsel yüklendi
```

## 🐛 Sorun Giderme

### Görsel Bulunamıyor

Eğer görsel yolu hatalıysa, `fire_dataset.py` dosyasındaki `image_path` mantığını kontrol edin.

### Annotation Yok

Eğer bazı görsellerde annotation yoksa, o görseller dataset'e eklenmez (sadece annotation'ı olanlar eklenir).

### Memory Hatası

Batch size'ı küçültün:
```python
batch_size=1  # 2 yerine 1
```

## 📝 Lisans

Bu proje eğitim amaçlıdır.

## 🙏 Teşekkürler

- VIA (VGG Image Annotator) - Annotation aracı
- Roboflow - Veri seti kaynağı
- PyTorch - Deep learning framework

