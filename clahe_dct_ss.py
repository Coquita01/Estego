import numpy as np
import cv2
from PIL import Image
from scipy.fftpack import dct, idct
import matplotlib.pyplot as plt

# =========================
# Utilidades
# =========================

def dct2(a):
    """Aplica DCT 2D a una matriz"""
    return dct(dct(a.T, norm='ortho').T, norm='ortho')

def idct2(a):
    """Aplica IDCT 2D a una matriz"""
    return idct(idct(a.T, norm='ortho').T, norm='ortho')

def text_to_bits(text):
    """Convierte texto a una cadena de bits ASCII"""
    return ''.join(format(ord(c), '08b') for c in text)

def mse(a, b):
    """Error cuadrático medio"""
    return np.mean((a - b) ** 2)

def psnr(a, b):
    """PSNR"""
    m = mse(a, b)
    if m == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(m))

def jpeg_compress(image_array, output_path="temp.jpg", quality=50):
    """
    Guarda una imagen como JPEG y la vuelve a cargar
    para simular compresión.
    """
    img_uint8 = np.clip(image_array, 0, 255).astype(np.uint8)
    Image.fromarray(img_uint8).save(output_path, quality=quality)
    compressed = cv2.imread(output_path, cv2.IMREAD_GRAYSCALE)
    return compressed.astype(np.float64)

def embed_watermark(original_img, mensaje, seed=42, alpha=8,
                    start_row=20, end_row=80, start_col=20, end_col=80):
    """
    Inserta watermark usando:
    1) CLAHE
    2) DCT
    3) Spread Spectrum básico
    Regresa un diccionario con resultados.
    """

    # ----- CLAHE -----
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(original_img.astype(np.uint8))
    img_clahe_f = img_clahe.astype(np.float64)

    # ----- Mensaje a bits -----
    bits = text_to_bits(mensaje)
    num_bits = len(bits)

    # ----- DCT -----
    dct_img = dct2(img_clahe_f)
    dct_mod = dct_img.copy()

    # ----- Selección de frecuencias medias -----
    rows, cols = dct_mod.shape
    end_row = min(end_row, rows)
    end_col = min(end_col, cols)

    coords = []
    for i in range(start_row, end_row):
        for j in range(start_col, end_col):
            coords.append((i, j))

    if num_bits > len(coords):
        raise ValueError(
            f"El mensaje es demasiado largo. Bits requeridos: {num_bits}, "
            f"capacidad disponible: {len(coords)}"
        )

    # ----- Spread Spectrum -----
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

    # ----- IDCT -----
    watermarked = idct2(dct_mod)
    watermarked = np.clip(watermarked, 0, 255)
    watermarked_uint8 = watermarked.astype(np.uint8)

    # ----- Métricas -----
    original_f = original_img.astype(np.float64)
    mse_value = mse(original_f, watermarked)
    psnr_value = psnr(original_f, watermarked)

    return {
        "original": original_f,
        "clahe": img_clahe_f,
        "watermarked": watermarked,
        "watermarked_uint8": watermarked_uint8,
        "dct_original": dct_img,
        "dct_modified": dct_mod,
        "bits": bits,
        "num_bits": num_bits,
        "coords": coords,
        "modified_coords": modified_coords,
        "capacity": len(coords),
        "mse": mse_value,
        "psnr": psnr_value
    }

# =========================
# Parámetros principales
# =========================

image_path = "imagen.jpg"   # cambia por tu imagen
mensaje = "Proyecto de Esteganografia"
seed = 42
alpha = 8

# =========================
# 1. Cargar imagen
# =========================

img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(f"No se pudo abrir la imagen: {image_path}")

original = img.astype(np.float64)

# =========================
# 2. Ejecutar algoritmo principal
# =========================

result = embed_watermark(
    original_img=img,
    mensaje=mensaje,
    seed=seed,
    alpha=alpha,
    start_row=20,
    end_row=80,
    start_col=20,
    end_col=80
)

original = result["original"]
img_clahe = result["clahe"]
watermarked = result["watermarked"]
watermarked_uint8 = result["watermarked_uint8"]
dct_img = result["dct_original"]
dct_mod = result["dct_modified"]
num_bits = result["num_bits"]
capacity = result["capacity"]
mse_value = result["mse"]
psnr_value = result["psnr"]
modified_coords = result["modified_coords"]

# =========================
# 3. Guardar imagen final
# =========================

output_path = "imagen_watermarked.png"
Image.fromarray(watermarked_uint8).save(output_path)

# =========================
# 4. Análisis adicional
# =========================

difference = np.abs(original - watermarked)

# Mapa de coeficientes modificados
modified_map = np.zeros_like(dct_img)
for i, j in modified_coords:
    modified_map[i, j] = 1

# Diferencia real entre coeficientes antes y después de insertar el watermark
coef_diff = np.abs(dct_mod - dct_img)

# Zoom a la región de interés
zoom_r0, zoom_r1 = 0, 120
zoom_c0, zoom_c1 = 0, 120

modified_zoom = modified_map[zoom_r0:zoom_r1, zoom_c0:zoom_c1]
coef_diff_zoom = coef_diff[zoom_r0:zoom_r1, zoom_c0:zoom_c1]

# Estadísticas de coeficientes
num_modified = np.count_nonzero(modified_map)
mean_coef_change = np.mean(coef_diff[coef_diff > 0]) if np.any(coef_diff > 0) else 0
max_coef_change = np.max(coef_diff)

# Robustez simple: compresión JPEG
jpeg_quality = 50
jpeg_path = "imagen_watermarked_q50.jpg"
watermarked_jpeg = jpeg_compress(watermarked, output_path=jpeg_path, quality=jpeg_quality)
mse_jpeg = mse(original, watermarked_jpeg)
psnr_jpeg = psnr(original, watermarked_jpeg)

# Análisis de alpha
alpha_values = [2, 5, 8, 12, 20]
alpha_results = []

for a in alpha_values:
    r = embed_watermark(
        original_img=img,
        mensaje=mensaje,
        seed=seed,
        alpha=a,
        start_row=20,
        end_row=80,
        start_col=20,
        end_col=80
    )
    alpha_results.append((a, r["mse"], r["psnr"]))

# =========================
# 5. Resultados en consola
# =========================

print("\nRESULTADOS PRINCIPALES")
print("----------------------")
print("Imagen guardada en:", output_path)
print("Bits insertados:", num_bits)
print("Capacidad disponible en la región:", capacity)
print("Porcentaje de capacidad usada: {:.2f}%".format((num_bits / capacity) * 100))
print("MSE:", mse_value)
print("PSNR:", psnr_value)

print("\nANÁLISIS DE COEFICIENTES DCT")
print("----------------------------")
print("Coeficientes modificados:", num_modified)
print("Cambio promedio en coeficientes modificados:", mean_coef_change)
print("Cambio máximo en coeficientes:", max_coef_change)

print("\nROBUSTEZ SIMPLE CON JPEG")
print("------------------------")
print("JPEG quality:", jpeg_quality)
print("Imagen JPEG guardada en:", jpeg_path)
print("MSE después de JPEG:", mse_jpeg)
print("PSNR después de JPEG:", psnr_jpeg)

print("\nANÁLISIS DE ALPHA")
print("-----------------")
for a, m, p in alpha_results:
    print(f"alpha={a:>2} -> MSE={m:.4f}, PSNR={p:.4f}")

# =========================
# 6. Visualización principal
# =========================

plt.figure(figsize=(16, 8))

plt.subplot(2, 3, 1)
plt.title("Original")
plt.imshow(original, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("CLAHE")
plt.imshow(img_clahe, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("Watermarked")
plt.imshow(watermarked, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title("Difference")
plt.imshow(difference, cmap="viridis")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title("DCT Spectrum")
plt.imshow(np.log(np.abs(dct_img) + 1), cmap="gray")
plt.colorbar(fraction=0.046, pad=0.04)
plt.axis("off")

plt.subplot(2, 3, 6)
plt.title("Modified DCT Coefficients")
plt.imshow(modified_map, cmap="hot")
plt.axis("off")

plt.tight_layout()
plt.show()

# =========================
# 7. Visualización extra de coeficientes DCT
# =========================

plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.title("Modified DCT Coefficients (Zoom)")
plt.imshow(modified_zoom, cmap="hot")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("DCT Coefficient Difference")
plt.imshow(np.log(coef_diff + 1), cmap="hot")
plt.colorbar(fraction=0.046, pad=0.04)
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("DCT Coefficient Difference (Zoom)")
plt.imshow(np.log(coef_diff_zoom + 1), cmap="hot")
plt.colorbar(fraction=0.046, pad=0.04)
plt.axis("off")

plt.tight_layout()
plt.show()

# =========================
# 8. Comparación con JPEG
# =========================

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Watermarked")
plt.imshow(watermarked, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title(f"JPEG Q={jpeg_quality}")
plt.imshow(watermarked_jpeg, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Difference vs Original")
plt.imshow(np.abs(original - watermarked_jpeg), cmap="viridis")
plt.axis("off")

plt.tight_layout()
plt.show()

# =========================
# 9. Gráfica de alpha vs MSE / PSNR
# =========================

alphas_plot = [x[0] for x in alpha_results]
mse_plot = [x[1] for x in alpha_results]
psnr_plot = [x[2] for x in alpha_results]

plt.figure(figsize=(10, 4))
plt.plot(alphas_plot, mse_plot, marker='o')
plt.title("Alpha vs MSE")
plt.xlabel("Alpha")
plt.ylabel("MSE")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(alphas_plot, psnr_plot, marker='o')
plt.title("Alpha vs PSNR")
plt.xlabel("Alpha")
plt.ylabel("PSNR (dB)")
plt.grid(True)
plt.show()

# =========================
# 10. Histogramas de coeficientes DCT
# =========================

plt.figure(figsize=(10, 4))
plt.hist(dct_img.flatten(), bins=100)
plt.title("Distribución de coeficientes DCT")
plt.xlabel("Valor del coeficiente")
plt.ylabel("Frecuencia")
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.hist(coef_diff.flatten(), bins=100)
plt.title("Distribución de cambios en coeficientes DCT")
plt.xlabel("Magnitud del cambio")
plt.ylabel("Frecuencia")
plt.grid(True)
plt.show()