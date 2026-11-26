"""
YOLO-World + YOLOv8 Hibrit Sistem
YOLO-World ile ön tespit, YOLOv8 ile kesin doğrulama
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

class FireDetectionHybrid:
    """
    YOLO-World (zero-shot) + YOLOv8 (fine-tuned) hibrit yangın tespit sistemi
    """
    
    def __init__(self, yolo8_model_path, confidence_threshold=0.25):
        """
        Args:
            yolo8_model_path: Eğitilmiş YOLOv8 model yolu
            confidence_threshold: Tespit için minimum confidence
        """
        # YOLO-World modeli (zero-shot, eğitim gerektirmez)
        print("[*] YOLO-World modeli yukleniyor...")
        self.yolo_world = YOLO('yolov8x-world.pt')  # veya yolov8s-world.pt, yolov8m-world.pt
        
        # Eğitilmiş YOLOv8 modeli (fine-tuned)
        print(f"[*] YOLOv8 modeli yukleniyor: {yolo8_model_path}")
        self.yolo8 = YOLO(yolo8_model_path)
        
        self.conf_threshold = confidence_threshold
        
        # YOLO-World için sınıf isimleri (text prompts)
        self.class_names = ["fire", "smoke", "flame", "burning", "forest fire"]
        self.yolo_world.set_classes(self.class_names)
        
        print("[OK] Modeller hazir!")
    
    def detect_with_yolo_world(self, image_path):
        """
        YOLO-World ile ön tespit yapar (zero-shot)
        
        Args:
            image_path: Görüntü yolu
            
        Returns:
            results: YOLO-World tespit sonuçları
        """
        results = self.yolo_world.predict(
            source=image_path,
            conf=0.2,  # Düşük threshold (daha fazla aday)
            verbose=False
        )
        return results[0]
    
    def detect_with_yolo8(self, image_path):
        """
        YOLOv8 ile kesin tespit yapar (fine-tuned)
        
        Args:
            image_path: Görüntü yolu
            
        Returns:
            results: YOLOv8 tespit sonuçları
        """
        results = self.yolo8.predict(
            source=image_path,
            conf=self.conf_threshold,
            verbose=False
        )
        return results[0]
    
    def hybrid_detect(self, image_path, use_world_filter=True):
        """
        Hibrit tespit: YOLO-World ön filtreleme + YOLOv8 doğrulama
        
        Args:
            image_path: Görüntü yolu
            use_world_filter: True ise YOLO-World ile önce filtreleme yap
            
        Returns:
            dict: Tespit sonuçları ve istatistikler
        """
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        
        if use_world_filter:
            # ADIM 1: YOLO-World ile ön tespit
            world_results = self.detect_with_yolo_world(image_path)
            world_boxes = world_results.boxes
            
            if len(world_boxes) == 0:
                # YOLO-World bir şey bulamadı, YOLOv8'e geçme
                return {
                    'world_detections': 0,
                    'yolo8_detections': 0,
                    'final_detections': 0,
                    'world_filtered': True,
                    'message': 'YOLO-World bir tespit yapmadi, YOLOv8 atlandi'
                }
            
            print(f"[*] YOLO-World: {len(world_boxes)} aday tespit edildi")
            
            # ADIM 2: YOLOv8 ile doğrulama
            yolo8_results = self.detect_with_yolo8(image_path)
            yolo8_boxes = yolo8_results.boxes
            
            print(f"[*] YOLOv8: {len(yolo8_boxes)} dogrulanmis tespit")
            
            return {
                'world_detections': len(world_boxes),
                'yolo8_detections': len(yolo8_boxes),
                'final_detections': len(yolo8_boxes),
                'world_filtered': True,
                'world_results': world_results,
                'yolo8_results': yolo8_results
            }
        else:
            # Sadece YOLOv8 kullan (YOLO-World olmadan)
            yolo8_results = self.detect_with_yolo8(image_path)
            yolo8_boxes = yolo8_results.boxes
            
            return {
                'world_detections': 0,
                'yolo8_detections': len(yolo8_boxes),
                'final_detections': len(yolo8_boxes),
                'world_filtered': False,
                'yolo8_results': yolo8_results
            }
    
    def visualize_results(self, image_path, results, save_path=None):
        """
        Tespit sonuçlarını görselleştirir
        
        Args:
            image_path: Orijinal görüntü yolu
            results: hybrid_detect() sonuçları
            save_path: Kayıt yolu (None ise göstermez)
        """
        image = cv2.imread(str(image_path))
        
        if results['world_filtered'] and 'world_results' in results:
            # YOLO-World sonuçlarını çiz (mavi)
            world_boxes = results['world_results'].boxes
            for box in world_boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Mavi
                cv2.putText(image, f"World {conf:.2f}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # YOLOv8 sonuçlarını çiz (yeşil)
        if 'yolo8_results' in results:
            yolo8_boxes = results['yolo8_results'].boxes
            for box in yolo8_boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)  # Yeşil
                cv2.putText(image, f"Fire {conf:.2f}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        if save_path:
            cv2.imwrite(str(save_path), image)
            print(f"[OK] Gorsellestirme kaydedildi: {save_path}")
        else:
            cv2.imshow('Detection Results', image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    def _iou(self, a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def visualize_results_with_summary(self, image_path, results, save_path=None):
        image = cv2.imread(str(image_path))
        wb = []
        if results.get('world_filtered') and 'world_results' in results:
            wres = results['world_results']
            for box in wres.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                wb.append((x1, y1, x2, y2))
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(image, f"World {conf:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        yb = []
        yconfs = []
        if 'yolo8_results' in results:
            yres = results['yolo8_results']
            for box in yres.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                yb.append((x1, y1, x2, y2))
                yconfs.append(conf)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(image, f"Fire {conf:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        avg_conf = sum(yconfs) / len(yconfs) if yconfs else 0.0
        agree = 0
        for ya in yb:
            for wa in wb:
                if self._iou(ya, wa) >= 0.5:
                    agree += 1
                    break
        agree_ratio = (agree / len(yb)) if yb else 0.0
        cv2.putText(image, f"YOLOv8 count: {len(yb)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(image, f"YOLOv8 avg conf: {avg_conf:.2f}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(image, f"Hybrid agreement: {agree_ratio:.2f}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if save_path:
            cv2.imwrite(str(save_path), image)
            print(f"[OK] Gorsellestirme kaydedildi: {save_path}")
        else:
            cv2.imshow('Detection Results', image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def example_usage():
    """Kullanım örneği"""
    
    # Eğitilmiş YOLOv8 model yolu (eğitim sonrası oluşur)
    yolo8_model = 'runs/detect/train/weights/best.pt'
    
    # Model oluştur
    detector = FireDetectionHybrid(
        yolo8_model_path=yolo8_model,
        confidence_threshold=0.25
    )
    
    # Test görüntüsü
    test_image = 'images/test/1fire.png'
    
    # Hibrit tespit
    print("\n[*] Hibrit tespit basliyor...")
    results = detector.hybrid_detect(test_image, use_world_filter=True)
    
    print(f"\n[SONUÇLAR]")
    print(f"  YOLO-World tespitleri: {results['world_detections']}")
    print(f"  YOLOv8 tespitleri: {results['yolo8_detections']}")
    print(f"  Final tespitler: {results['final_detections']}")
    
    # Görselleştir
    detector.visualize_results(test_image, results, save_path='hybrid_result.jpg')


if __name__ == "__main__":
    print("=" * 60)
    print("YOLO-World + YOLOv8 HIBRIT SISTEM")
    print("=" * 60)
    print("\nNOT: YOLOv8 modelinin once egitilmesi gerekir!")
    print("Egitim: yolo detect train model=yolov8m.pt data=data.yaml epochs=100")
    print("\nKullanimi gormek icin example_usage() fonksiyonunu calistirin.")
    print("=" * 60)

