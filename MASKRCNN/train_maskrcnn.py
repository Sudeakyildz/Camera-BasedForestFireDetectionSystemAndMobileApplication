"""
Mask R-CNN Orman Yangını Tespit Modeli Eğitim Scripti

YOLO (train_yolo.py) ile aynı eğitim adımları:
- data_maskrcnn.yaml ile veri yapılandırması
- AYARLAR bloğu (epochs, batch, project_name, save_period)
- runs/maskrcnn/{project_name}/weights/ çıktı yapısı (best.pth, last.pth, epoch*.pth)
- Her 10 epoch'ta checkpoint, validation, en iyi model kaydı
"""

import torch
import torchvision
from torch.utils.data import DataLoader
from fire_dataset import FireDataset, collate_fn
import os
import yaml
from pathlib import Path


def load_data_config(data_yaml):
    """data_maskrcnn.yaml dosyasını yükle."""
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def train_model(
    epochs=100,
    batch=8,
    data_yaml="data_maskrcnn.yaml",
    project_name="forest_fire_detection",
    save_period=10,
    imgsz=640,
):
    """
    Mask R-CNN modelini eğitir (YOLO train_yolo.py ile aynı parametre mantığı).

    Args:
        epochs: Eğitim epoch sayısı
        batch: Batch size (GPU belleğine göre 2, 4, 8)
        data_yaml: Veri yapılandırma dosyası
        project_name: Proje adı (çıktı klasörü)
        save_period: Her kaç epoch'ta bir checkpoint kaydedilecek
        imgsz: (Mask R-CNN'de kullanılmıyor; YOLO uyumluluğu için bırakıldı)
    """
    print("=" * 60)
    print("MASK R-CNN ORMAN YANGINI TESBIT MODELI EGITIMI")
    print("=" * 60)

    # GPU kontrolü (YOLO ile aynı)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[*] Cihaz: {device}".upper())

    if device.type == "cpu":
        print("[!] UYARI: GPU bulunamadi, CPU ile egitim yapilacak (yavas olabilir)")
        print("[!] Onerilen: Batch size'i kucultun (batch=4 veya 2)")

    # data.yaml kontrolü (YOLO ile aynı)
    if not Path(data_yaml).exists():
        print(f"\n[!] HATA: {data_yaml} dosyasi bulunamadi!")
        return None

    # Veri yapılandırmasını yükle
    data_cfg = load_data_config(data_yaml)
    path = data_cfg.get("path", ".")
    via_json = data_cfg.get("via_json", "MaskRcnn_coco.json")
    roboflow_json = data_cfg.get("roboflow_json", "Roboflow_coco.json")
    via_images_dir = data_cfg.get("via_images_dir", "FIRE/Train")
    roboflow_images_dir = data_cfg.get("roboflow_images_dir", "FIRE/trainn")
    test_images_dir = data_cfg.get("test_images_dir", "FIRE/Test")
    val_split = data_cfg.get("val_split", 0.2)

    # path'e göre yolları birleştir
    if path and path != ".":
        via_json = os.path.join(path, via_json) if not os.path.isabs(via_json) else via_json
        roboflow_json = os.path.join(path, roboflow_json) if not os.path.isabs(roboflow_json) else roboflow_json
        via_images_dir = os.path.join(path, via_images_dir) if not os.path.isabs(via_images_dir) else via_images_dir
        roboflow_images_dir = os.path.join(path, roboflow_images_dir) if not os.path.isabs(roboflow_images_dir) else roboflow_images_dir
        test_images_dir = os.path.join(path, test_images_dir) if not os.path.isabs(test_images_dir) else test_images_dir

    print(f"\n[*] Veri seti: {data_yaml}")
    print(f"[*] Epochs: {epochs}")
    print(f"[*] Batch size: {batch}")
    print(f"[*] Save period: {save_period}")

    # Çıktı klasörü (YOLO ile aynı mantık: runs/detect -> runs/maskrcnn)
    project_dir = Path("runs") / "maskrcnn" / project_name
    weights_dir = project_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Cikti: {project_dir}")

    # 1. Dataset'leri oluştur (YOLO'daki train/val aynı mantık)
    print("\n" + "=" * 60)
    print("[DATASET] DATASET YUKLENIYOR")
    print("=" * 60)

    train_dataset = FireDataset(
        via_json_path=via_json,
        roboflow_json_path=roboflow_json,
        via_images_dir=via_images_dir,
        roboflow_images_dir=roboflow_images_dir,
        test_images_dir=test_images_dir,
        mode="train",
        val_split=val_split,
    )

    val_dataset = FireDataset(
        via_json_path=via_json,
        roboflow_json_path=roboflow_json,
        via_images_dir=via_images_dir,
        roboflow_images_dir=roboflow_images_dir,
        test_images_dir=test_images_dir,
        mode="val",
        val_split=val_split,
    )

    # CPU için batch küçült (YOLO ile aynı)
    if device.type == "cpu" and batch > 4:
        print(f"\n[!] CPU modunda batch size {batch}'dan 4'e dusuruldu")
        batch = 4

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    # 2. Model (YOLO'daki model yükleme adımına karşılık)
    print("\n" + "=" * 60)
    print("[MODEL] MODEL OLUSTURULUYOR")
    print("=" * 60)

    try:
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1,
            progress=True,
        )
    except (ImportError, AttributeError):
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            pretrained=True,
            progress=True,
        )

    num_classes = 2  # background (0) + fire (1)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = torchvision.models.detection.mask_rcnn.MaskRCNNPredictor(
        in_features_mask, 256, num_classes
    )

    model.to(device)
    print(f"[OK] Model {device} uzerinde calisiyor")

    # 3. Optimizer ve Scheduler (YOLO'da otomatik; burada açık)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=3,
        gamma=0.1,
    )

    # 4. Eğitim döngüsü (YOLO: model.train(...) -> burada manuel döngü + best/last kayıt)
    print("\n" + "=" * 60)
    print("[TRAIN] EGITIM BASLIYOR")
    print("-" * 60)

    best_val_loss = float("inf")
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        num_batches = 0
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            train_loss += losses.item()
            num_batches += 1
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(train_loader)}, Loss: {losses.item():.4f}")

        avg_train = train_loss / num_batches if num_batches else 0
        train_losses.append(avg_train)

        # Validation (YOLO'da val=True ile otomatik)
        model.eval()
        val_loss = 0.0
        num_val = 0
        with torch.no_grad():
            for images, targets in val_loader:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                val_loss += losses.item()
                num_val += 1
        avg_val = val_loss / num_val if num_val else 0
        val_losses.append(avg_val)

        lr_scheduler.step()

        print(f"[EPOCH {epoch + 1}/{epochs}] Train Loss: {avg_train:.4f}, Val Loss: {avg_val:.4f}")

        # En iyi model kaydet (YOLO'daki best.pt karşılığı)
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_path = weights_dir / "best.pth"
            torch.save(model.state_dict(), best_path)
            print(f"[SAVE] Best model (val_loss={best_val_loss:.4f}): {best_path}")

        # Periyodik checkpoint (YOLO save_period=10 ile aynı)
        if (epoch + 1) % save_period == 0:
            epoch_path = weights_dir / f"epoch{epoch + 1}.pth"
            torch.save(model.state_dict(), epoch_path)
            print(f"[SAVE] Checkpoint: {epoch_path}")

    # Last model (YOLO'daki last.pt karşılığı)
    last_path = weights_dir / "last.pth"
    torch.save(model.state_dict(), last_path)
    print(f"\n[SAVE] Last model: {last_path}")

    # Eğitim özeti (YOLO sonuç çıktısına benzer)
    print("\n" + "=" * 60)
    print("[OK] EGITIM TAMAMLANDI!")
    print("=" * 60)
    print(f"\n[*] Egitilmis modeller:")
    print(f"    Best model: {weights_dir / 'best.pth'}")
    print(f"    Last model: {weights_dir / 'last.pth'}")
    print(f"\n[*] Grafikler ve sonuclar: {project_dir}")

    # Loss grafiği (YOLO plots=True karşılığı)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.plot(train_losses, label="Train Loss")
        ax.plot(val_losses, label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.set_title("Mask R-CNN Training & Validation Loss")
        plot_path = project_dir / "results.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[*] Loss grafigi: {plot_path}")
    except Exception as e:
        print(f"[!] Grafik olusturulamadi: {e}")

    return {
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "weights_dir": str(weights_dir),
    }


if __name__ == "__main__":
    # ═══════════════════════════════════════════════════════════
    # AYARLAR - YOLO train_yolo.py ile aynı yapı
    # ═══════════════════════════════════════════════════════════

    EPOCHS = 100
    BATCH = 8
    IMGSZ = 640
    DATA_YAML = "data_maskrcnn.yaml"
    PROJECT_NAME = "forest_fire_detection"
    SAVE_PERIOD = 10

    train_model(
        epochs=EPOCHS,
        batch=BATCH,
        data_yaml=DATA_YAML,
        project_name=PROJECT_NAME,
        save_period=SAVE_PERIOD,
        imgsz=IMGSZ,
    )

    print("\n[*] Egitim scripti tamamlandi.")
    print("[*] Egitilmis modeli kullanmak icin:")
    print("    from test_inference import load_model")
    print("    import torch")
    print("    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')")
    print(f"    model = load_model('runs/maskrcnn/{PROJECT_NAME}/weights/best.pth', device)")
