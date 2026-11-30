import sys
from pathlib import Path
from tkinter import Tk, filedialog

import cv2
import matplotlib.pyplot as plt
import numpy as np

def analyze_crop_fields(img_bgr, pixel_size_meters=0.5, min_area_pixels=3500, h_lower=43, h_upper=106):

    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = img_hsv[:, :, 0], img_hsv[:, :, 1], img_hsv[:, :, 2]
    base_mask = (((h < h_lower) | (h > h_upper)) & (v > 75) & (s > 25)).astype(np.uint8) * 255

    clean_base = cv2.morphologyEx(base_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
    img_smooth = cv2.bilateralFilter(cv2.cvtColor(img_lab, cv2.COLOR_Lab2BGR),d=9,sigmaColor=75,sigmaSpace=75,)

    foreground = cv2.erode(clean_base, kernel=np.ones((3, 3), np.uint8), iterations=1)
    dilated = cv2.dilate(clean_base, kernel=np.ones((13, 13), np.uint8), iterations=3)
    background = cv2.bitwise_not(dilated)
    unknown = cv2.subtract(dilated, foreground)

    _, markers = cv2.connectedComponents(foreground)
    markers = markers + 1
    markers[background == 255] = 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(img_smooth, markers)
    raw_fields = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    raw_fields[markers > 1] = 255

    merge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 7))
    raw_fields = cv2.morphologyEx(raw_fields, cv2.MORPH_CLOSE, merge_kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(raw_fields, connectivity=8)

    pixel_area_m2 = pixel_size_meters**2
    clean_mask = np.zeros_like(raw_fields)
    parcel_data = []
    total_area_m2 = 0.0

    parcel_id = 1
    for i in range(1, num_labels):
        area_px = stats[i, cv2.CC_STAT_AREA]
        if area_px >= min_area_pixels:
            clean_mask[labels == i] = 255
            area_m2 = area_px * pixel_area_m2
            total_area_m2 += area_m2
            parcel_data.append(
                {
                    "id": parcel_id,
                    "area_px": area_px,
                    "area_m2": area_m2,
                    "area_ha": area_m2 / 10000.0,
                    "centroid": (int(centroids[i][0]), int(centroids[i][1])),
                }
            )
            parcel_id += 1

    summary = {
        "total_area_m2": total_area_m2,
        "total_area_ha": total_area_m2 / 10000.0,
        "parcel_count": len(parcel_data),
        "parcels": parcel_data,
    }

    return clean_mask, summary

BASE_DIR = Path.cwd()
OUTPUT_DIR = BASE_DIR / "wykresy"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "segmentacja_i_pole_powierzchni.png"

root = Tk()
root.withdraw()
root.attributes("-topmost", True)

print("Wybierz plik ze zdjęciem ortofotomapy...")
file_path = filedialog.askopenfilename(
    title="Wybierz zdjęcie do analizy pól",
    filetypes=[("Obrazy", "*.png *.jpg *.jpeg *.tif *.bmp")],
)
root.destroy()

if not file_path:
    print("Nie wybrano pliku. Zamykanie programu...")
    sys.exit()

img_bgr = cv2.imread(file_path)
if img_bgr is None:
    raise FileNotFoundError(f"Nie można wczytać obrazu: {file_path}")

PIXEL_SCALE_METERS = 0.5
MIN_PARCEL_AREA = 3000

mask, stats_summary = analyze_crop_fields(img_bgr, pixel_size_meters=PIXEL_SCALE_METERS, min_area_pixels=MIN_PARCEL_AREA)

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

overlay = img_rgb.copy()
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for p in stats_summary["parcels"]:
    cx, cy = p["centroid"]
    cv2.putText(overlay,f"#{p['id']} ({p['area_ha']:.2f} ha)",(cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA,)

cv2.drawContours(overlay, contours, -1, (255, 0, 0), 5)
blended = cv2.addWeighted(img_rgb, 0.7, overlay, 0.3, 0)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(img_rgb)
axes[0].set_title("1. Obraz wejściowy (RGB)", fontsize=13)
axes[0].axis("off")

axes[1].imshow(mask, cmap="gray")
axes[1].set_title(f"2. Maska pól (Watershed)\nWykryto: {stats_summary['parcel_count']} działek",fontsize=13,
)
axes[1].axis("off")

axes[2].imshow(blended)
axes[2].set_title(f"3. Wizualizacja i estymacja\nŁącznie: {stats_summary['total_area_ha']:.2f} ha ({stats_summary['total_area_m2']:.0f} m²)",fontsize=13)
axes[2].axis("off")

plt.tight_layout()

plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
print(f" -> Wykres został pomyślnie zapisany do: {OUTPUT_PATH}")

plt.show()

print("\n" + "=" * 50)
print(f"RAPORT POWIERZCHNI (GSD = {PIXEL_SCALE_METERS} m/px):")
print("=" * 50)
for p in stats_summary["parcels"]:
    print(f" Działka #{p['id']:02d} | Pole: {p['area_ha']:6.3f} ha | {p['area_m2']:8.1f} m² | {p['area_px']} px")
print("-" * 50)
print(f" ŁĄCZNA POWIERZCHNIA: {stats_summary['total_area_ha']:.3f} ha ({stats_summary['total_area_m2']:.1f} m²)")
print("=" * 50)

input("\nNaciśnij klawisz ENTER, aby zamknąć program...")