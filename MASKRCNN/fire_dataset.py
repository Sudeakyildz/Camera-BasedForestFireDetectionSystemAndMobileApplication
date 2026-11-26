"""
Yangın Tespiti için Mask R-CNN Dataset Sınıfı

Bu sınıf iki farklı kaynaktan gelen verileri birleştirir:
1. VIA (VGG Image Annotator) - MaskRcnn_coco.json
2. Roboflow - Roboflow_coco.json

Her iki kaynak da COCO formatında ama farklı yapılarda olabilir.
Bu sınıf hepsini Mask R-CNN'in anlayacağı ortak formata çevirir.
"""

import json
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from pycocotools import mask as mask_utils
from torchvision import transforms


class FireDataset(Dataset):
    """
    Yangın tespiti için birleşik dataset sınıfı.
    
    VIA ve Roboflow verilerini aynı anda okuyup,
    Mask R-CNN için uygun formata çevirir.
    """
    
    def __init__(self, 
                 via_json_path="MaskRcnn_coco.json",
                 roboflow_json_path="Roboflow_coco.json",
                 via_images_dir="FIRE/Train",
                 roboflow_images_dir="FIRE/trainn",
                 test_images_dir="FIRE/Test",
                 mode="train",
                 val_split=0.2):
        """
        Args:
            via_json_path: VIA'dan gelen JSON dosyası yolu
            roboflow_json_path: Roboflow'dan gelen JSON dosyası yolu
            via_images_dir: VIA görsellerinin bulunduğu klasör
            roboflow_images_dir: Roboflow görsellerinin bulunduğu klasör
            test_images_dir: Test görsellerinin bulunduğu klasör
            mode: "train", "val" veya "test"
            val_split: Validation için ayrılacak veri oranı (0.2 = %20)
        """
        self.mode = mode
        self.via_images_dir = via_images_dir
        self.roboflow_images_dir = roboflow_images_dir
        self.test_images_dir = test_images_dir
        
        # Test modu: Sadece FIRE/Test klasöründeki görselleri yükle
        if mode == "test":
            print(f"[TEST] Test görselleri yükleniyor: {test_images_dir}")
            self.data = self._load_test_images()
            print(f"[OK] Test seti: {len(self.data)} görsel yüklendi")
            return
        
        # Train/Val modu: VIA ve Roboflow verilerini yükle
        self.all_data = []
        
        # 1. VIA verilerini yükle
        print(f"[VIA] VIA verileri yükleniyor: {via_json_path}")
        via_data = self._load_via_json(via_json_path)
        self.all_data.extend(via_data)
        print(f"[OK] VIA: {len(via_data)} görsel yüklendi")
        
        # 2. Roboflow verilerini yükle
        print(f"[ROBOFLOW] Roboflow verileri yükleniyor: {roboflow_json_path}")
        roboflow_data = self._load_roboflow_json(roboflow_json_path)
        self.all_data.extend(roboflow_data)
        print(f"[OK] Roboflow: {len(roboflow_data)} görsel yüklendi")
        
        # 3. Train/Val ayrımı yap
        total = len(self.all_data)
        val_size = int(total * val_split)
        
        if mode == "train":
            self.data = self.all_data[val_size:]
            print(f"[TRAIN] Train seti: {len(self.data)} görsel")
        else:
            self.data = self.all_data[:val_size]
            print(f"[VAL] Validation seti: {len(self.data)} görsel")
        
        print(f"[INFO] Toplam: {total} görsel (Train: {total-val_size}, Val: {val_size})")
    
    def _load_via_json(self, json_path):
        """VIA JSON dosyasını yükle ve parse et"""
        if not os.path.exists(json_path):
            print(f"[WARNING] VIA JSON bulunamadı: {json_path}")
            return []
        
        with open(json_path, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
        
        data_list = []
        
        # Görselleri işle
        for img_info in coco_data.get('images', []):
            file_name = img_info['file_name']
            image_id = img_info['id']
            width = img_info['width']
            height = img_info['height']
            
            # Bu görsele ait annotation'ları bul
            annotations = []
            for ann in coco_data.get('annotations', []):
                if ann['image_id'] == image_id:
                    annotations.append(ann)
            
            # Eğer annotation varsa ekle
            if annotations:
                data_list.append({
                    'source': 'via',
                    'file_name': file_name,
                    'image_id': image_id,
                    'width': width,
                    'height': height,
                    'annotations': annotations,
                    'image_path': os.path.join(self.via_images_dir, file_name)
                })
        
        return data_list
    
    def _load_roboflow_json(self, json_path):
        """Roboflow JSON dosyasını yükle ve parse et"""
        if not os.path.exists(json_path):
            print(f"[WARNING] Roboflow JSON bulunamadi: {json_path}")
            return []
        
        with open(json_path, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
        
        data_list = []
        
        # Image ID'den annotation mapping oluştur
        image_annotations = {}
        for ann in coco_data.get('annotations', []):
            img_id = ann['image_id']
            if img_id not in image_annotations:
                image_annotations[img_id] = []
            image_annotations[img_id].append(ann)
        
        # Görselleri işle
        for img_info in coco_data.get('images', []):
            file_name = img_info['file_name']
            image_id = img_info['id']
            width = img_info['width']
            height = img_info['height']
            
            # Bu görsele ait annotation'ları al
            annotations = image_annotations.get(image_id, [])
            
            # Eğer annotation varsa ekle
            if annotations:
                data_list.append({
                    'source': 'roboflow',
                    'file_name': file_name,
                    'image_id': image_id,
                    'width': width,
                    'height': height,
                    'annotations': annotations,
                    'image_path': os.path.join(self.roboflow_images_dir, file_name)
                })
        
        return data_list
    
    def _polygon_to_mask(self, polygon, width, height):
        """
        Polygon koordinatlarını binary maskeye çevir.
        
        Args:
            polygon: [x1, y1, x2, y2, ...] formatında koordinat listesi
            width: Görsel genişliği
            height: Görsel yüksekliği
        
        Returns:
            Binary mask (numpy array)
        """
        try:
            # Polygon'u (x, y) çiftlerine çevir
            points = np.array(polygon, dtype=np.float32).reshape(-1, 2)
            
            # Koordinatları integer'a çevir ve sınırları kontrol et
            points = points.astype(np.int32)
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)
            
            # Boş maske oluştur
            from PIL import Image, ImageDraw
            img = Image.new('L', (width, height), 0)
            
            # Polygon'u maskeye çiz (tuple listesi olarak)
            polygon_tuples = [(int(x), int(y)) for x, y in points]
            if len(polygon_tuples) >= 3:  # En az 3 nokta gerekli
                ImageDraw.Draw(img).polygon(polygon_tuples, outline=1, fill=1)
            
            mask = np.array(img)
            return mask
        except Exception as e:
            print(f"[WARNING] Polygon to mask hatası: {e}")
            # Boş maske döndür
            return np.zeros((height, width), dtype=np.uint8)
    
    def _rle_to_mask(self, rle, width, height):
        """RLE (Run Length Encoding) formatındaki maskeyi binary maskeye çevir"""
        if isinstance(rle, dict):
            # COCO RLE formatı
            mask = mask_utils.decode(rle)
        else:
            # Basit RLE formatı
            mask = mask_utils.decode({'size': [height, width], 'counts': rle})
        return mask
    
    def _load_test_images(self):
        """
        Test klasöründeki tüm görselleri yükle.
        Test için annotation yok, sadece görseller var.
        """
        data_list = []
        
        if not os.path.exists(self.test_images_dir):
            print(f"[WARNING] Test klasörü bulunamadı: {self.test_images_dir}")
            return data_list
        
        # Test klasöründeki tüm görselleri bul
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        test_images = []
        
        for file_name in os.listdir(self.test_images_dir):
            if any(file_name.endswith(ext) for ext in image_extensions):
                test_images.append(file_name)
        
        # Her görsel için data oluştur
        for idx, file_name in enumerate(test_images):
            image_path = os.path.join(self.test_images_dir, file_name)
            
            try:
                # Görsel boyutlarını al
                with Image.open(image_path) as img:
                    width, height = img.size
            except Exception as e:
                print(f"[WARNING] Görsel okunamadı: {image_path}, Hata: {e}")
                continue
            
            data_list.append({
                'source': 'test',
                'file_name': file_name,
                'image_id': idx,
                'width': width,
                'height': height,
                'annotations': [],  # Test için annotation yok
                'image_path': image_path
            })
        
        return data_list
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        Bir görsel ve maskelerini döndür.
        Mask R-CNN için gerekli format:
        - image: PIL Image veya Tensor
        - target: dict with 'boxes', 'labels', 'masks'
        """
        item = self.data[idx]
        
        # 1️⃣ Görseli yükle
        image_path = item['image_path']
        if not os.path.exists(image_path):
            # Dosya yoksa, alternatif yolları dene
            if item['source'] == 'via':
                image_path = os.path.join(self.via_images_dir, item['file_name'])
            else:
                image_path = os.path.join(self.roboflow_images_dir, item['file_name'])
        
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"[WARNING] Görsel yüklenemedi: {image_path}, Hata: {e}")
            # Boş görsel döndür
            image = Image.new('RGB', (416, 416), (0, 0, 0))
        
        width, height = image.size
        
        # 2️⃣ Annotation'ları işle
        boxes = []
        labels = []
        masks = []
        
        for ann in item['annotations']:
            # Bounding box
            if 'bbox' in ann:
                bbox = ann['bbox']  # [x, y, width, height]
                x, y, w, h = bbox
                boxes.append([x, y, x + w, y + h])  # [x1, y1, x2, y2]
            elif 'segmentation' in ann:
                # Segmentation'dan bbox hesapla
                seg = ann['segmentation']
                if isinstance(seg, list) and len(seg) > 0:
                    if isinstance(seg[0], list):
                        # Polygon formatı
                        points = np.array(seg[0]).reshape(-1, 2)
                        x_min, y_min = points.min(axis=0)
                        x_max, y_max = points.max(axis=0)
                        boxes.append([x_min, y_min, x_max, y_max])
            
            # Label (sınıf)
            category_id = ann.get('category_id', 1)  # Varsayılan: 1 (fire)
            labels.append(category_id)
            
            # Maske
            if 'segmentation' in ann:
                seg = ann['segmentation']
                
                if isinstance(seg, dict):
                    # RLE formatı
                    mask = self._rle_to_mask(seg, width, height)
                elif isinstance(seg, list) and len(seg) > 0:
                    if isinstance(seg[0], list):
                        # Polygon formatı
                        polygon = seg[0]
                        mask = self._polygon_to_mask(polygon, width, height)
                    else:
                        # RLE listesi
                        mask = self._rle_to_mask(seg, width, height)
                else:
                    # Boş maske
                    mask = np.zeros((height, width), dtype=np.uint8)
                
                masks.append(mask)
        
        # Eğer hiç annotation yoksa (test modu veya annotation olmayan görsel), boş target döndür
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, height, width), dtype=torch.uint8)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
            masks = torch.tensor(np.array(masks), dtype=torch.uint8)
        
        # Target dictionary
        target = {
            'boxes': boxes,
            'labels': labels,
            'masks': masks,
            'image_id': torch.tensor([item['image_id']])
        }
        
        # Görseli tensor'a çevir
        transform = transforms.ToTensor()
        image_tensor = transform(image)
        
        return image_tensor, target


def collate_fn(batch):
    """
    Batch için özel collate fonksiyonu.
    Mask R-CNN için farklı boyutlardaki görselleri handle eder.
    """
    images = []
    targets = []
    
    for image, target in batch:
        images.append(image)
        targets.append(target)
    
    return images, targets


# Kullanım örneği
if __name__ == "__main__":
    # Train dataset
    train_dataset = FireDataset(mode="train", val_split=0.2)
    
    # Validation dataset
    val_dataset = FireDataset(mode="val", val_split=0.2)
    
    # Test dataset (FIRE/Test klasöründeki görseller)
    test_dataset = FireDataset(mode="test")
    
    # Test
    print("\n[TEST] Test ediliyor...")
    if len(train_dataset) > 0:
        image, target = train_dataset[0]
        print(f"[OK] Train - Gorsel shape: {image.shape}")
        print(f"[OK] Train - Boxes: {target['boxes'].shape}")
        print(f"[OK] Train - Labels: {target['labels'].shape}")
        print(f"[OK] Train - Masks: {target['masks'].shape}")
    
    if len(val_dataset) > 0:
        image, target = val_dataset[0]
        print(f"[OK] Val - Gorsel shape: {image.shape}")
        print(f"[OK] Val - Boxes: {target['boxes'].shape}")
    
    if len(test_dataset) > 0:
        image, target = test_dataset[0]
        print(f"[OK] Test - Gorsel shape: {image.shape}")
        print(f"[OK] Test - Boxes: {target['boxes'].shape} (test icin annotation yok)")

