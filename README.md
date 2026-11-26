# Kamera Tabanlı Yangın Tespit Sistemi ve Mobil Uygulama
*(Camera‑Based Forest Fire Detection System & Mobile Application)*

---

## 📖 Proje Özeti

Bu proje, **gerçek zamanlı yangın algılaması** yapmak üzere iki farklı bilgisayar görüsü modeli (YOLOv8 ve Mask R‑CNN) kullanır.
- **Masaüstü arayüzü**: OpenCV penceresinde kamera görüntüsü, algılanan yangın kutuları, FPS ve alarm bilgileri gösterilir.
- **Mobil uygulama (Expo / React‑Native)**: Aynı Flask API’sine bağlanarak canlı yayın (MJPEG) izlenir, push‑notification (FCM/Expo) ile yangın tespiti bildirimi alır.

Her iki istemci de **aynı API** (`/status`, `/frame`, `/stream`, `/live`, `/ack`, `/register_push_token`) üzerinden çalışır, bu sayede model (YOLO / Mask R‑CNN) değiştirilmesi sadece farklı bir port üzerinden yapılabilir.

---

## 🚀 Özellikler

- **YOLOv8** – yüksek FPS, düşük gecikmeli nesne algılama.
- **Mask R‑CNN** – yangın **segmentasyonu** ve daha hassas tespit.
- **Masaüstü UI** – kamera akışı, kutu çizimi, sesli alarm.
- **Mobil Expo uygulaması** – canlı akış (WebView), push‑notification, cihaz‑bağımsız (iOS/Android/Web).
- **Flask API** – aynı uç noktalar her iki model için de geçerli.
- **Firebase / Expo push‑notification** – algılandığında cihazınıza anlık bildirim.

---

## 📂 Klasör Yapısı

```
Root/
├─ YOLO/                     # YOLOv8 model, eğitim / inference scriptleri
│   ├─ forest_fire_detection/
│   │   └─ weights/best.pt   # YOLO model ağırlığı (eğitim sonrası üretilir)
│   ├─ local_inference.py    # Flask API + MJPEG stream
│   ├─ requirements.txt
│   └─ … (dataset scriptleri)
│
├─ MASKRCNN/                 # Mask R‑CNN model, mobil Flask API, masaüstü UI
│   ├─ epoch/
│   │   └─ maskrcnn_maskrcnn_fire_detection_best.pth
│   ├─ server_mobile.py      # Flask API (YOLO ile aynı uç noktalar)
│   ├─ fire_detection_app.py# Masaüstü OpenCV UI
│   ├─ requirements.txt
│   └─ … (eğitim scriptleri)
│
├─ mobile/                   # Expo / React‑Native mobil istemci
│   ├─ App.js                # Ana UI, sunucu ayarları, push‑notification
│   ├─ package.json
│   ├─ google-services.json # Android için Firebase config
│   └─ … (assets, config)
│
├─ BitirmeEkranGörüntüleri/  # Eğitim & demo görselleri (fotoğraflar, ekran görüntüleri)
│
├─ proje_parcalari/          # Proje raporları, özgeçmiş vb.
│
└─ docs/                     # GitHub’da yayınlanacak PDF/DOCX raporları
```

---

## 🛠️ Gereksinimler

| Kategori | Gereksinim | Nasıl Kurulur |
|----------|------------|---------------|
| **Python 3.9+** | `venv`, `pip` | Windows’da `python -m venv venv` |
| **YOLO bağımlılıkları** | `ultralytics`, `torch`, `opencv-python`, `flask`, `firebase-admin` | `pip install -r YOLO/requirements.txt` |
| **Mask R‑CNN bağımlılıkları** | `torch`, `torchvision`, `flask`, `pycocotools`, `opencv-python` | `pip install -r MASKRCNN/requirements.txt` |
| **Node / npm** | `npm` (v8.x önerilir) | Windows Installer veya `nvm-windows` |
| **Expo CLI** | `expo` (global) | `npm install -g expo-cli` |
| **Firebase** | Firebase projesi, Service Account JSON, `google-services.json` | Firebase Console’dan oluşturun (aşağıya bakın) |
| **Git LFS** *(opsiyonel)* | Büyük JSON/COCO dosyaları | `git lfs install` → `git lfs track "*.json"` |

---

## 📦 Kurulum (Windows)

### 1️⃣ Python ortamı & bağımlılıklar

```bat
:: Proje kök dizinine gidin
cd "C:\Users\MONSTER\Desktop\KmeraTablıYangınTespitSistemiVeMobilUygulama"

:: Sanal ortam oluştur ve aktif et
python -m venv venv
venv\Scripts\activate

:: YOLO bağımlılıkları
cd YOLO
pip install -r requirements.txt
cd ..

:: Mask R‑CNN bağımlılıkları
cd MASKRCNN
pip install -r requirements.txt
cd ..
```

### 2️⃣ Node (mobil) ortamı

```bat
cd mobile
npm install   :: EPERM hatası alırsanız aynı komutu bir kez daha çalıştırın (sandbox iki kez deneyecek)
cd ..
```

### 3️⃣ Model ağırlıkları (en kritik adım)

- **YOLO**: `YOLO/forest_fire_detection/weights/best.pt` (eğitim sonrası üretilir)  
- **Mask R‑CNN**: `MASKRCNN/epoch/maskrcnn_maskrcnn_fire_detection_best.pth` (eğitim sonrası)  

**İki seçenek:**
1. **Kendi veri setinizle eğitin** (aşağıdaki “Model Eğitimi” bölümüne bakın).  
2. **Ön‑eğitilmiş dosyaları indirin**: 
   - YOLO‑model: <https://github.com/ultralytics/ultralytics/releases> (`yolov8m.pt` vb.) → `YOLO/forest_fire_detection/weights/best.pt` olarak yeniden adlandırın.  
   - Mask R‑CNN‑model: <https://github.com/matterport/Mask_RCNN/releases> (uygun `.pth` dosyasını `MASKRCNN/epoch/` içine koyun).  
> **Not:** `.gitignore` sayesinde bu büyük dosyalar repo’da bulunmaz.

### 4️⃣ Firebase (push‑notification)

1. **Firebase Console** → “Add project” → proje oluşturun.  
2. **Project Settings → Service Accounts → Generate new private key** → `firebase-service-account.json` dosyasını indirin.  
3. Dosyayı iki yere kopyalayın:  
   - `YOLO/firebase-service-account.json`  
   - `MASKRCNN/firebase-service-account.json`  
4. **Android için** `google-services.json` dosyasını indirin ve `mobile/google-services.json` içine koyun.

### 5️⃣ Sunucuları başlat

#### YOLO Flask API (port 8000)
```bat
cd YOLO
python local_inference.py --server --port 8000
```

#### Mask R‑CNN Flask API (port 8001 – opsiyonel)
```bat
cd ..\MASKRCNN
python server_mobile.py --port 8001
```

#### Masaüstü UI (YOLO API’ye bağlanır)
```bat
cd ..\MASKRCNN
python fire_detection_app.py
```
- **Parametre** `--port <port>` ile farklı bir API’ye bağlanabilirsiniz (`python fire_detection_app.py --port 8001`).

#### Mobil uygulama (Expo)
```bat
cd ..\mobile
npx expo start
```
- **QR kodunu** telefonunuzdaki **Expo Go** uygulamasıyla tarayın.  
- Uygulama içinde **Ayarlar** → **Sunucu IP** (örnek: `192.168.1.23`) ve **Port** (`8000` ya da `8001`) girin.  
- **Live Feed** sekmesinde MJPEG akışını görebilir, **Push Notification** ayarlarını test edebilirsiniz.

### 6️⃣ Push‑Notification Testi
- Kamera önüne bir alev (gerçek ateş ya da yanan bir karton) gösterin.  
- Sunucu yangın tespit ettiğinde:  
  1. `/ack` endpoint’i push‑notification tetikler.  
  2. Telefonunuzda **Firebase** ya da **Expo** üzerinden anlık bildirim ve ses duyulur.

---

## 📚 Model Eğitimi (Opsiyonel)

### YOLOv8
```bat
cd YOLO
python train_yolo.py --data data.yaml --epochs 50 --batch 16 --img 640
```
- Eğitim sonunda `YOLO/forest_fire_detection/weights/best.pt` oluşur.

### Mask R‑CNN
```bat
cd ..\MASKRCNN
python train_maskrcnn.py --config data_maskrcnn.yaml --epochs 30 --batch-size 4
```
- Eğitim sonunda `MASKRCNN/epoch/maskrcnn_maskrcnn_fire_detection_best.pth` oluşur.
> Eğitim için **GPU** önerilir; CUDA yoksa CPU otomatik seçilir (daha yavaş).

---

## 🔌 API Referansı (Flask)

| Endpoint | Metod | Açıklama | Örnek |
|----------|-------|----------|-------|
| `/status` | **GET** | Son olay (`fire_detected`, `ack`, `fire_cleared`) JSON olarak döner. | `curl http://localhost:8000/status` |
| `/frame`  | **GET** | En yeni JPEG kare (`image/jpeg`). | `curl http://localhost:8000/frame -o frame.jpg` |
| `/stream` | **GET** | **MJPEG** akışı (multipart). Tarayıcıda `http://localhost:8000/stream` açabilirsiniz. |
| `/live`   | **GET** | Tek sayfalık HTML içinde MJPEG akışı; hızlı test için uygundur. |
| `/ack`    | **POST** | Mobil/desktop istemciden gelen **alarm onayı**. Sunucu `ack` event’i ekler. |
| `/register_push_token` | **POST** | `{ "token": "<expo_token>", "fcm_token": "<fcm_token>" }` – cihaz push token’ını kaydeder. |

*(Her iki sunucu (YOLO ve Mask R‑CNN) aynı endpoint setine sahiptir.)*

---

## 🧰 Yardımcı Scriptler (Veri Hazırlığı)

- `YOLO/organize_dataset.py` – Görselleri `images/` ve etiketleri `labels/` klasörlerine bölüştürür. 
- `YOLO/split_dataset.py` – Eğitim / doğrulama / test oranlarını (`train:val:test = 80:10:10` vb.) ayarlar. 
- `YOLO/coco_to_yolo.py` – COCO JSON → YOLO txt formatı çevirir. 
- `YOLO/convert_roboflow.py` – Roboflow’dan gelen veri setini YOLO formatına dönüştürür. 
- `MASKRCNN/train_maskrcnn.py` – Mask R‑CNN eğitimi. 
- `MASKRCNN/test_inference.py` – Modeli test edip bir örnek görsel üretir.

---

## 📂 .gitignore (önceden eklenmiş)
```
# Python / YOLO artefacts
*.pt
*.pth
__pycache__/
*.pyc

# Node / npm
node_modules/

# Android / Expo artefacts
*.apk
*.gradle
*.keystore

# OS artefacts
.DS_Store
Thumbs.db
```
---

## 🤝 Katkıda Bulunma
1. **Fork** → **Branch** (`feature/…`) → **Commit** → **Pull Request**. 
2. PR açıklamasında ne eklediğinizi, hangi sorunu çözdüğünüzü ve test adımlarını belirtin. 
3. Büyük dosyalar (`*.json`, `*.pt`, `*.pth`) için **Git LFS** kullanılmalıdır (`git lfs track "*.json"`).

---

## 📄 Lisans
Bu proje **MIT Lisansı** altında lisanslanmıştır. Ayrıntılar için `LICENSE` dosyasına bakın.

---

## 📞 İletişim
- **Yazar**: Sude Nur Akyıldız  
- **E‑mail**: sude.akyildiz@example.com (örnek)  
- **GitHub**: <https://github.com/Sudeakyildz/Camera-BasedForestFireDetectionSystemAndMobileApplication>

---

*Bu README, projenin kurulumunu, kullanımını ve katkı süreçlerini adım‑adım açıklamak için hazırlanmıştır. Herhangi bir sorunla karşılaşırsanız **Issues** sekmesinden bize bildirebilirsiniz.*
- `YOLO/organize_dataset.py` – Görselleri `images/` ve etiketleri `labels/` klasörlerine bölüştürür. 
- `YOLO/split_dataset.py` – Eğitim / doğrulama / test oranlarını (`train:val:test = 80:10:10` vb.) ayarlar. 
- `YOLO/coco_to_yolo.py` – COCO JSON → YOLO txt formatı çevirir. 
- `YOLO/convert_roboflow.py` – Roboflow’dan gelen veri setini YOLO formatına dönüştürür. 
- `MASKRCNN/train_maskrcnn.py` – Mask R‑CNN eğitimi. 
- `MASKRCNN/test_inference.py` – Modeli test edip bir örnek görsel üretir.

---

## 📂 .gitignore (önceden eklenmiş)
```
# Python / YOLO artefacts
*.pt
*.pth
__pycache__/
*.pyc

# Node / npm
node_modules/

# Android / Expo artefacts
*.apk
*.gradle
*.keystore

# OS artefacts
.DS_Store
Thumbs.db
```
---

## 🤝 Katkıda Bulunma
1. **Fork** → **Branch** (`feature/…`) → **Commit** → **Pull Request**. 
2. PR açıklamasında ne eklediğinizi, hangi sorunu çözdüğünüzü ve test adımlarını belirtin. 
3. Büyük dosyalar (`*.json`, `*.pt`, `*.pth`) için **Git LFS** kullanılmalıdır (`git lfs track "*.json"`).

---

## 📄 Lisans
Bu proje **MIT Lisansı** altında lisanslanmıştır. Ayrıntılar için `LICENSE` dosyasına bakın.

---

## 📞 İletişim
- **Yazar**: Sude Nur Akyıldız  
- **E‑mail**: sude.akyildiz@example.com (örnek)  
- **GitHub**: <https://github.com/Sudeakyildz/Camera-BasedForestFireDetectionSystemAndMobileApplication>

---

*Bu README, projenin kurulumunu, kullanımını ve katkı süreçlerini adım‑adım açıklamak için hazırlanmıştır. Herhangi bir sorunla karşılaşırsanız **Issues** sekmesinden bize bildirebilirsiniz.*


---

## 🔒 Güvenlik Notları

- `firebase-service-account.json` ve `google-services.json` **asla** repoya eklenmemelidir (`.gitignore` kapsar).
- `/config` uç noktasını korumak için sunucuyu başlatmadan önce `CONFIG_TOKEN` ortam değişkenini ayarlayın; POST isteklerinde `X-Config-Token` başlığı gerekir.
- `GET /health` sunucu durumunu (kare var mı, kayıtlı cihaz sayısı) döndürür.
- Ses alarmı yalnızca Windows'ta çalışır; diğer platformlarda sessizce atlanır.


---

## 📊 Model Karşılaştırması

`compare_models.py` dört yapılandırmayı **aynı etiketli görseller** üzerinde ölçer:
YOLOv8, YOLO-World (sıfır atış), Hybrid (YOLOv8 + YOLO-World) ve Mask R-CNN.

```bat
python compare_models.py
```

- Test seti: `YOLO/images/val` (171 görsel). Bu görseller hem YOLO eğitiminde görülmedi hem de Mask R-CNN'in validation bölümünde yer alıyor. `FIRE/Test` klasörü etiketsiz olduğu için sayısal ölçümde kullanılmaz.
- Çıktı: `comparison_results/results.md`, `results.json`, `comparison.png`.

**Son ölçüm (RTX 3060, IoU ≥ 0.5):**

| Model | Precision | Recall | F1 | Görselde buldu | ms/görsel |
|---|---|---|---|---|---|
| YOLOv8 | 0.837 | 0.724 | 0.777 | 0.865 | 27 |
| YOLO-World (s / x) | 0.000 / 0.762 | 0.000 / 0.083 | 0.000 / 0.150 | 0.000 / 0.123 | 26 / 62 |
| Hybrid (varsayılan) | 0.908 | 0.562 | 0.695 | 0.673 | 53 |
| Mask R-CNN | 0.134 | 0.448 | 0.206 | 0.865 | 244 |
| Mask R-CNN (parçalar birleştirilmiş) | 0.750 | 0.641 | 0.691 | 0.930 | 244 |

Notlar:
- Etiketler görsel başına tek büyük kutu; Mask R-CNN yangını birçok küçük parçaya böldüğü için ham kutu eşleştirmesinde precision düşük çıkar. Birleştirilmiş satır bunu dengeler.
- YOLO-World bu veride neredeyse hiç güven skoru üretmiyor (s: 0 tespit, x: en çok ~0.12). Hybrid'de `world_conf=0.3` olduğundan World hiç onay vermez; hybrid fiilen "YOLO ≥ 0.7 güven" filtresi gibi çalışır.
- Üç modeli tek webcam'de aynı anda çalıştırmak güvenilir değildir; sunucuları tek tek açın (YOLO: 8000, Mask R-CNN: 8001, Hybrid: 8002 → `python local_inference.py --server --mode hybrid --port 8002`).

## 📱 Mobil Uygulama

Ayarlar ekranında üç model seçilebilir (YOLO, YOLO + World, Mask R-CNN), her birinin sunucu adresi ayrı kaydedilir. Ana ekran sunucuya ulaşılamazsa "Bağlantı yok" gösterir; "Modelleri Karşılaştır" ekranı üç sunucunun anlık durumunu listeler. Varsayılan IP `192.168.1.74`, kendi bilgisayar IP'nizi Ayarlar'dan girin.

## ⚙️ Yanlış Alarm Ayarı

YOLO sunucusunun varsayılan güven eşiği **0.7** ve alarm için **6 ardışık kare** gerekir. 0.5 eşiğinde kahverengi ahşap yüzeyler yangın sanılabiliyordu (val setinde yanlış pozitif 27 → 11, precision 0.84 → 0.91; bedeli recall 0.72 → 0.56). Daha hassas çalışmak için: `python local_inference.py --server --conf 0.5`.
