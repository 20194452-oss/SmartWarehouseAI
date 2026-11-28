"""
Generador de fotos sinteticas de productos sobre fondo limpio.

Sirve para entrenar y probar el sistema sin tener aun fotos reales.
Cada categoria tiene una forma y una paleta de colores tipica, con
variaciones aleatorias de tamano, posicion, tono, iluminacion y ruido.
Devuelve tambien la mascara real (verdad de terreno) para evaluar la
segmentacion.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CATEGORIAS = ["Bebidas", "Lacteos", "Limpieza", "Snacks", "Abarrotes"]

PALETAS = {
    "Bebidas":   [(200, 30, 40), (30, 70, 180), (20, 140, 60)],
    "Lacteos":   [(240, 240, 235), (250, 245, 200)],
    "Limpieza":  [(60, 190, 210), (240, 210, 40), (150, 80, 190)],
    "Snacks":    [(245, 130, 20), (230, 60, 30), (250, 190, 30)],
    "Abarrotes": [(170, 120, 70), (200, 160, 100), (140, 90, 50)],
}


def _variar(color, rng, amp=18):
    return tuple(int(np.clip(c + rng.integers(-amp, amp + 1), 0, 255)) for c in color)


def generar_foto(categoria, rng, lado=256, escala=None):
    """Dibuja un producto de la categoria y devuelve (imagen, mascara_real)."""
    fondo = tuple(int(v) for v in rng.integers(196, 212, size=3))  # fondo gris claro uniforme
    img = Image.new("RGB", (lado, lado), fondo)
    msk = Image.new("L", (lado, lado), 0)
    d, m = ImageDraw.Draw(img), ImageDraw.Draw(msk)
    col = _variar(PALETAS[categoria][rng.integers(len(PALETAS[categoria]))], rng)
    s = escala if escala is not None else rng.uniform(0.8, 1.15)
    cx = lado / 2 + rng.integers(-25, 26)
    cy = lado / 2 + rng.integers(-15, 16)

    def poli(puntos, color, en_mascara=True):
        d.polygon(puntos, fill=color)
        if en_mascara:
            m.polygon(puntos, fill=255)

    def rect(x0, y0, x1, y1, color, radio=0, en_mascara=True):
        d.rounded_rectangle([x0, y0, x1, y1], radius=radio, fill=color)
        if en_mascara:
            m.rounded_rectangle([x0, y0, x1, y1], radius=radio, fill=255)

    if categoria == "Bebidas":        # botella alta y delgada
        w, h = 34 * s, 150 * s
        rect(cx - w, cy - h / 2 + 35 * s, cx + w, cy + h / 2, col, radio=int(12 * s))
        rect(cx - 12 * s, cy - h / 2, cx + 12 * s, cy - h / 2 + 40 * s, col, radio=4)
        rect(cx - w, cy, cx + w, cy + 30 * s, (245, 245, 245), en_mascara=False)
    elif categoria == "Lacteos":      # caja de leche (carton con techo)
        w, h = 48 * s, 120 * s
        rect(cx - w, cy - h / 2 + 25 * s, cx + w, cy + h / 2, col)
        poli([(cx - w, cy - h / 2 + 25 * s), (cx, cy - h / 2 - 5 * s),
              (cx + w, cy - h / 2 + 25 * s)], _variar(col, rng, 10))
        rect(cx - w, cy, cx + w, cy + 25 * s, (40, 90, 200), en_mascara=False)
    elif categoria == "Limpieza":     # galonera con asa
        w, h = 52 * s, 125 * s
        rect(cx - w, cy - h / 2 + 30 * s, cx + w, cy + h / 2, col, radio=int(16 * s))
        rect(cx - 15 * s, cy - h / 2, cx + 15 * s, cy - h / 2 + 35 * s, (240, 240, 240))
        rect(cx + 10 * s, cy - h / 2 + 10 * s, cx + w, cy - h / 2 + 38 * s, col, radio=8)
    elif categoria == "Snacks":       # bolsa ancha con bordes dentados
        w, h = 85 * s, 70 * s
        rect(cx - w, cy - h, cx + w, cy + h, col, radio=int(20 * s))
        for x in np.linspace(cx - w, cx + w, 9)[:-1]:
            poli([(x, cy - h), (x + w / 8, cy - h - 10 * s), (x + w / 4, cy - h)], col)
        d.ellipse([cx - 30 * s, cy - 25 * s, cx + 30 * s, cy + 25 * s], fill=(250, 230, 80))
    else:                             # Abarrotes: saco ancho y bajo
        w, h = 90 * s, 55 * s
        rect(cx - w, cy - h, cx + w, cy + h, col, radio=int(30 * s))
        rect(cx - 40 * s, cy - 15 * s, cx + 40 * s, cy + 15 * s, (240, 230, 210), en_mascara=False)

    # Iluminacion y ruido de camara
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    arr = np.asarray(img).astype(float)
    arr *= rng.uniform(0.9, 1.08)
    arr += rng.normal(0, 4, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr, np.asarray(msk) > 0


def generar_dataset(n_por_categoria=20, semilla=0, lado=256):
    """Lista de (imagen, categoria, mascara_real)."""
    rng = np.random.default_rng(semilla)
    datos = []
    for cat in CATEGORIAS:
        for _ in range(n_por_categoria):
            img, msk = generar_foto(cat, rng, lado)
            datos.append((img, cat, msk))
    return datos


def guardar_dataset(carpeta, n_por_categoria=20, semilla=0):
    """Guarda las fotos en carpeta/<categoria>/img_XX.png (formato de entrenamiento)."""
    import os
    for i, (img, cat, _) in enumerate(generar_dataset(n_por_categoria, semilla)):
        os.makedirs(f"{carpeta}/{cat}", exist_ok=True)
        Image.fromarray(img).save(f"{carpeta}/{cat}/img_{i:03d}.png")
