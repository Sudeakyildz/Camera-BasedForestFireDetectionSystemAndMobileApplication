"""
Bozuk görüntüyü kaldırır
"""

from pathlib import Path

# Bozuk görüntü
corrupt_image = Path('images/val/547Fire.png')
corrupt_label = Path('labels/val/547Fire.txt')

if corrupt_image.exists():
    print(f"[*] Bozuk goruntu bulundu: {corrupt_image}")
    corrupt_image.unlink()
    print(f"[OK] Goruntu silindi: {corrupt_image.name}")
else:
    print(f"[!] Goruntu bulunamadi: {corrupt_image}")

if corrupt_label.exists():
    print(f"[*] Etiket dosyasi bulundu: {corrupt_label}")
    corrupt_label.unlink()
    print(f"[OK] Etiket silindi: {corrupt_label.name}")
else:
    print(f"[!] Etiket bulunamadi: {corrupt_label}")

print("\n[OK] Islem tamamlandi!")
print("[*] Egitime devam edebilirsiniz.")

