import numpy as np
import cv2
from PIL import Image
from scipy.fftpack import dct, idct
import matplotlib.pyplot as plt
import hashlib

# =========================
# Utilidades
# =========================

def dct2(a):
    return dct(dct(a.T, norm='ortho').T, norm='ortho')

def idct2(a):
    return idct(idct(a.T, norm='ortho').T, norm='ortho')

def text_to_bits(text):
    return ''.join(format(ord(c), '08b') for c in text)

def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def mse(a, b):
    return np.mean((a - b) ** 2)

def psnr(a, b):
    m = mse(a, b)
    if m == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(m))

def jpeg_compress_rgb(image_array, output_path="temp_rgb.jpg", quality=50):
    img_uint8 = np.clip(image_array, 0, 255).astype(np.uint8)
    Image.fromarray(img_uint8).save(output_path, quality=quality)
    compressed = np.array(Image.open(output_path).convert("RGB"), dtype=np.float64)
    return compressed

# =========================
# CLAHE sobre RGB usando LAB
# =========================

def apply_clahe_rgb(img_rgb):
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(img_lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)

    img_lab_clahe = cv2.merge((l_clahe, a, b))
    img_rgb_clahe = cv2.cvtColor(img_lab_clahe, cv2.COLOR_LAB2RGB)

    return img_rgb_clahe

# =========================
# Inserción por canal
# =========================

def embed_watermark_channel(channel, bits, seed=42, alpha=8,
                            start_row=20, end_row=80, start_col=20, end_col=80):
    channel_f = channel.astype(np.float64)

    dct_img = dct2(channel_f)
    dct_mod = dct_img.copy()

    rows, cols = dct_mod.shape
    end_row = min(end_row, rows)
    end_col = min(end_col, cols)

    coords = []
    for i in range(start_row, end_row):
        for j in range(start_col, end_col):
            coords.append((i, j))

    if len(bits) > len(coords):
        raise ValueError(
            f"El mensaje es demasiado largo. Bits requeridos: {len(bits)}, capacidad disponible: {len(coords)}"
        )

    np.random.seed(seed)
    modified_coords = []

    for k, bit in enumerate(bits):
        i, j = coords[k]
        pn = np.random.choice([-1, 1])

        if bit == '1':
            dct_mod[i, j] += alpha * pn
        else:
            dct_mod[i, j] -= alpha * pn

        modified_coords.append((i, j))

    watermarked_channel = idct2(dct_mod)
    watermarked_channel = np.clip(watermarked_channel, 0, 255)

    return {
        "original_channel": channel_f,
        "dct_original": dct_img,
        "dct_modified": dct_mod,
        "watermarked_channel": watermarked_channel,
        "watermarked_uint8": watermarked_channel.astype(np.uint8),
        "modified_coords": modified_coords,
        "capacity": len(coords)
    }

# =========================
# Watermark RGB completo
# =========================

def embed_watermark_rgb(original_img_rgb, mensaje, seed=42, alpha=8,
                        start_row=20, end_row=80, start_col=20, end_col=80):
    if original_img_rgb.ndim != 3 or original_img_rgb.shape[2] != 3:
        raise ValueError("La imagen debe ser RGB con forma (alto, ancho, 3).")

    img_clahe_rgb = apply_clahe_rgb(original_img_rgb)
    img_clahe_f = img_clahe_rgb.astype(np.float64)

    bits = text_to_bits(mensaje)
    watermark_hash = sha256_text(mensaje)

    r = img_clahe_rgb[:, :, 0]
    g = img_clahe_rgb[:, :, 1]
    b = img_clahe_rgb[:, :, 2]

    res_r = embed_watermark_channel(
        r, bits, seed=seed, alpha=alpha,
        start_row=start_row, end_row=end_row,
        start_col=start_col, end_col=end_col
    )

    res_g = embed_watermark_channel(
        g, bits, seed=seed + 1, alpha=alpha,
        start_row=start_row, end_row=end_row,
        start_col=start_col, end_col=end_col
    )

    res_b = embed_watermark_channel(
        b, bits, seed=seed + 2, alpha=alpha,
        start_row=start_row, end_row=end_row,
        start_col=start_col, end_col=end_col
    )

    watermarked_rgb = np.stack([
        res_r["watermarked_uint8"],
        res_g["watermarked_uint8"],
        res_b["watermarked_uint8"]
    ], axis=2)

    return {
        "original": original_img_rgb.astype(np.float64),
        "clahe_rgb": img_clahe_f,
        "watermarked": watermarked_rgb.astype(np.float64),
        "watermarked_uint8": watermarked_rgb,
        "bits": bits,
        "num_bits": len(bits),
        "hash_sha256": watermark_hash,
        "capacity_per_channel": res_r["capacity"],
        "total_capacity": 3 * res_r["capacity"],
        "channels": {
            "R": res_r,
            "G": res_g,
            "B": res_b
        }
    }

# =========================
# Parámetros principales
# =========================

image_path = "imagen3.jpg"
mensaje = "Proyecto de Esteganografia"
seed = 42
alpha = 8

start_row = 20
end_row = 80
start_col = 20
end_col = 80

# =========================
# 1. Cargar imagen
# =========================

img = np.array(Image.open(image_path).convert("RGB"))

# =========================
# 2. Ejecutar algoritmo
# =========================

result = embed_watermark_rgb(
    original_img_rgb=img,
    mensaje=mensaje,
    seed=seed,
    alpha=alpha,
    start_row=start_row,
    end_row=end_row,
    start_col=start_col,
    end_col=end_col
)

original = result["original"]
clahe_rgb = result["clahe_rgb"]
watermarked = result["watermarked"]
watermarked_uint8 = result["watermarked_uint8"]

# =========================
# 3. Guardar imagen final
# =========================

output_path = "imagen_watermarked_rgb.png"
Image.fromarray(watermarked_uint8).save(output_path)

# =========================
# 4. Métricas separadas
# =========================

# A) Impacto de CLAHE
mse_clahe = mse(original, clahe_rgb)
psnr_clahe = psnr(original, clahe_rgb)

# B) Impacto solo del watermark
mse_wm_only = mse(clahe_rgb, watermarked)
psnr_wm_only = psnr(clahe_rgb, watermarked)

# C) Impacto total
mse_total = mse(original, watermarked)
psnr_total = psnr(original, watermarked)

# =========================
# 5. Diferencias visuales
# =========================

difference_total = np.abs(original - watermarked).astype(np.uint8)
difference_clahe = np.abs(original - clahe_rgb).astype(np.uint8)
difference_wm_only = np.abs(clahe_rgb - watermarked).astype(np.uint8)

# =========================
# 6. Mapas DCT
# =========================

modified_maps = {}
coef_diffs = {}

for ch_name in ["R", "G", "B"]:
    dct_orig = result["channels"][ch_name]["dct_original"]
    dct_mod = result["channels"][ch_name]["dct_modified"]
    modified_coords = result["channels"][ch_name]["modified_coords"]

    modified_map = np.zeros_like(dct_orig)
    for i, j in modified_coords:
        modified_map[i, j] = 1

    coef_diff = np.abs(dct_mod - dct_orig)

    modified_maps[ch_name] = modified_map
    coef_diffs[ch_name] = coef_diff

# =========================
# 7. Robustez con JPEG
# =========================

jpeg_quality = 50
jpeg_path = "imagen_watermarked_rgb_q50.jpg"
watermarked_jpeg = jpeg_compress_rgb(watermarked, output_path=jpeg_path, quality=jpeg_quality)

mse_jpeg_vs_original = mse(original, watermarked_jpeg)
psnr_jpeg_vs_original = psnr(original, watermarked_jpeg)

mse_jpeg_vs_watermarked = mse(watermarked, watermarked_jpeg)
psnr_jpeg_vs_watermarked = psnr(watermarked, watermarked_jpeg)

# =========================
# 8. Análisis de alpha
# =========================

alpha_values = [2, 5, 8, 12, 20]
alpha_results_total = []
alpha_results_wm_only = []

for a in alpha_values:
    r = embed_watermark_rgb(
        original_img_rgb=img,
        mensaje=mensaje,
        seed=seed,
        alpha=a,
        start_row=start_row,
        end_row=end_row,
        start_col=start_col,
        end_col=end_col
    )

    original_a = r["original"]
    clahe_a = r["clahe_rgb"]
    watermarked_a = r["watermarked"]

    alpha_results_total.append((a, mse(original_a, watermarked_a), psnr(original_a, watermarked_a)))
    alpha_results_wm_only.append((a, mse(clahe_a, watermarked_a), psnr(clahe_a, watermarked_a)))

# =========================
# 9. Resultados en consola
# =========================

print("\nRESULTADOS PRINCIPALES RGB")
print("--------------------------")
print("Imagen original:", image_path)
print("Imagen guardada en:", output_path)
print("SHA-256 del mensaje:", result["hash_sha256"])
print("Mensaje:", mensaje)
print("Bits insertados:", result["num_bits"])
print("Capacidad por canal:", result["capacity_per_channel"])
print("Capacidad total:", result["total_capacity"])
print("Porcentaje de capacidad usada por canal: {:.2f}%".format(
    (result["num_bits"] / result["capacity_per_channel"]) * 100
))

print("\nIMPACTO DE CLAHE")
print("----------------")
print("MSE original vs CLAHE:", mse_clahe)
print("PSNR original vs CLAHE:", psnr_clahe)

print("\nIMPACTO SOLO DEL WATERMARK")
print("--------------------------")
print("MSE CLAHE vs Watermarked:", mse_wm_only)
print("PSNR CLAHE vs Watermarked:", psnr_wm_only)

print("\nIMPACTO TOTAL")
print("-------------")
print("MSE original vs Watermarked:", mse_total)
print("PSNR original vs Watermarked:", psnr_total)

print("\nROBUSTEZ SIMPLE CON JPEG")
print("------------------------")
print("JPEG quality:", jpeg_quality)
print("Imagen JPEG guardada en:", jpeg_path)
print("MSE original vs JPEG:", mse_jpeg_vs_original)
print("PSNR original vs JPEG:", psnr_jpeg_vs_original)
print("MSE watermarked vs JPEG:", mse_jpeg_vs_watermarked)
print("PSNR watermarked vs JPEG:", psnr_jpeg_vs_watermarked)

print("\nANÁLISIS DE ALPHA - IMPACTO TOTAL")
print("---------------------------------")
for a, m, p in alpha_results_total:
    print(f"alpha={a:>2} -> MSE={m:.4f}, PSNR={p:.4f}")

print("\nANÁLISIS DE ALPHA - SOLO WATERMARK")
print("----------------------------------")
for a, m, p in alpha_results_wm_only:
    print(f"alpha={a:>2} -> MSE={m:.4f}, PSNR={p:.4f}")

# =========================
# 10. Visualización principal
# =========================

plt.figure(figsize=(16, 10))

plt.subplot(2, 3, 1)
plt.title("Original RGB")
plt.imshow(original.astype(np.uint8))
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("CLAHE RGB")
plt.imshow(clahe_rgb.astype(np.uint8))
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("Watermarked RGB")
plt.imshow(watermarked.astype(np.uint8))
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title("Diff: Original vs CLAHE")
plt.imshow(difference_clahe)
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title("Diff: CLAHE vs Watermarked")
plt.imshow(difference_wm_only)
plt.axis("off")

plt.subplot(2, 3, 6)
plt.title("Diff: Original vs Watermarked")
plt.imshow(difference_total)
plt.axis("off")

plt.tight_layout()
plt.show()

# =========================
# 11. DCT Spectrum y mapa de modificación
# =========================

plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.title("DCT Spectrum (Canal R)")
plt.imshow(np.log(np.abs(result["channels"]["R"]["dct_original"]) + 1), cmap="gray")
plt.colorbar(fraction=0.046, pad=0.04)
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("DCT Spectrum (Canal G)")
plt.imshow(np.log(np.abs(result["channels"]["G"]["dct_original"]) + 1), cmap="gray")
plt.colorbar(fraction=0.046, pad=0.04)
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("DCT Spectrum (Canal B)")
plt.imshow(np.log(np.abs(result["channels"]["B"]["dct_original"]) + 1), cmap="gray")
plt.colorbar(fraction=0.046, pad=0.04)
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title("Modified DCT - R")
plt.imshow(modified_maps["R"], cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title("Modified DCT - G")
plt.imshow(modified_maps["G"], cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.title("Modified DCT - B")
plt.imshow(modified_maps["B"], cmap="hot")
plt.axis("off")

plt.tight_layout()
plt.show()

# =========================
# 12. Diferencia real de coeficientes
# =========================

plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.title("Coef Diff - R")
plt.imshow(np.log(coef_diffs["R"] + 1), cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("Coef Diff - G")
plt.imshow(np.log(coef_diffs["G"] + 1), cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("Coef Diff - B")
plt.imshow(np.log(coef_diffs["B"] + 1), cmap="hot")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title("Watermarked RGB")
plt.imshow(watermarked.astype(np.uint8))
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title(f"JPEG Q={jpeg_quality}")
plt.imshow(watermarked_jpeg.astype(np.uint8))
plt.axis("off")

plt.subplot(2, 3, 6)
plt.title("Diff: Watermarked vs JPEG")
plt.imshow(np.abs(watermarked - watermarked_jpeg).astype(np.uint8))
plt.axis("off")

plt.tight_layout()
plt.show()

# =========================
# 13. Gráficas de alpha
# =========================

alphas_total = [x[0] for x in alpha_results_total]
mse_total_plot = [x[1] for x in alpha_results_total]
psnr_total_plot = [x[2] for x in alpha_results_total]

alphas_wm = [x[0] for x in alpha_results_wm_only]
mse_wm_plot = [x[1] for x in alpha_results_wm_only]
psnr_wm_plot = [x[2] for x in alpha_results_wm_only]

plt.figure(figsize=(10, 4))
plt.plot(alphas_total, mse_total_plot, marker='o')
plt.title("Alpha vs MSE (Impacto Total)")
plt.xlabel("Alpha")
plt.ylabel("MSE")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(alphas_total, psnr_total_plot, marker='o')
plt.title("Alpha vs PSNR (Impacto Total)")
plt.xlabel("Alpha")
plt.ylabel("PSNR (dB)")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(alphas_wm, mse_wm_plot, marker='o')
plt.title("Alpha vs MSE (Solo Watermark)")
plt.xlabel("Alpha")
plt.ylabel("MSE")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(alphas_wm, psnr_wm_plot, marker='o')
plt.title("Alpha vs PSNR (Solo Watermark)")
plt.xlabel("Alpha")
plt.ylabel("PSNR (dB)")
plt.grid(True)
plt.show()