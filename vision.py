"""
Modulo de vision artificial de SmartWarehouse AI.

1. segmentar(): separa el producto del fondo limpio.
2. descriptores(): calcula un vector de caracteristicas visuales (color + forma).
3. ClasificadorKNN: clasifica el producto con el algoritmo de los k vecinos
   mas cercanos (KNN) a partir de esos descriptores.
"""
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def cargar_imagen(ruta_o_archivo, lado=256):
    """Abre una imagen, la pasa a RGB y la redimensiona a lado x lado."""
    img = Image.open(ruta_o_archivo).convert("RGB").resize((lado, lado))
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Segmentacion por diferencia con el fondo
# ---------------------------------------------------------------------------
def segmentar(img, umbral=45):
    """Devuelve una mascara booleana (True = producto).

    Como las fotos se toman sobre un fondo limpio, el color del fondo se
    estima con la mediana de los pixeles del borde. Todo pixel que se aleje
    de ese color mas que 'umbral' se considera parte del objeto.
    Luego se limpia la mascara (apertura, relleno de huecos) y se conserva
    solo el componente conectado mas grande.
    """
    img = img.astype(float)
    borde = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    fondo = np.median(borde, axis=0)
    distancia = np.sqrt(((img - fondo) ** 2).sum(axis=2))
    mascara = distancia > umbral
    mascara = ndimage.binary_opening(mascara, iterations=2)       # quita ruido
    etiquetas, n = ndimage.label(mascara)
    if n == 0:
        return mascara
    tamanos = ndimage.sum(mascara, etiquetas, range(1, n + 1))
    # Se conservan las partes grandes (una etiqueta clara puede partir el
    # producto en dos) y se unen con un cierre morfologico
    grandes = [i + 1 for i, t in enumerate(tamanos) if t >= 0.1 * tamanos.max()]
    mascara = np.isin(etiquetas, grandes)
    mascara = np.pad(mascara, 12)
    mascara = ndimage.binary_closing(mascara, structure=np.ones((3, 3)), iterations=10)
    mascara = ndimage.binary_fill_holes(mascara)[12:-12, 12:-12]
    return mascara


def recortar(img, mascara, color_fondo=255):
    """Imagen del producto sobre fondo blanco (para mostrar en el panel)."""
    salida = np.full_like(img, color_fondo)
    salida[mascara] = img[mascara]
    return salida


# ---------------------------------------------------------------------------
# Descriptores visuales
# ---------------------------------------------------------------------------
def _rgb_a_hsv(pixeles):
    rgb = pixeles / 255.0
    mx, mn = rgb.max(axis=1), rgb.min(axis=1)
    delta = mx - mn + 1e-9
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    h = np.where(mx == r, ((g - b) / delta) % 6,
                 np.where(mx == g, (b - r) / delta + 2, (r - g) / delta + 4)) / 6.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return np.column_stack([h, s, mx])


NOMBRES_DESCRIPTORES = (
    [f"tono_{i}" for i in range(8)] + [f"satur_{i}" for i in range(4)]
    + [f"brillo_{i}" for i in range(4)]
    + ["area_relativa", "relacion_aspecto", "extension", "solidez_vertical"]
)


def descriptores(img, mascara=None):
    """Vector de 20 numeros que describe al producto.

    - Color (16): histogramas de tono (8), saturacion (4) y brillo (4)
      calculados solo sobre los pixeles del producto.
    - Forma (4): area relativa, relacion alto/ancho, extension
      (area / caja envolvente) y como se reparte el area de arriba a abajo.
    """
    if mascara is None:
        mascara = segmentar(img)
    pix = img[mascara].astype(float)
    if len(pix) == 0:
        return np.zeros(len(NOMBRES_DESCRIPTORES))
    hsv = _rgb_a_hsv(pix)
    # El tono solo cuenta en pixeles con color (saturacion > 0.15)
    con_color = hsv[:, 1] > 0.15
    h_tono = np.histogram(hsv[con_color, 0], bins=8, range=(0, 1))[0]
    h_tono = h_tono / max(len(pix), 1)
    h_sat = np.histogram(hsv[:, 1], bins=4, range=(0, 1))[0] / len(pix)
    h_val = np.histogram(hsv[:, 2], bins=4, range=(0, 1))[0] / len(pix)

    filas, cols = np.where(mascara)
    alto = filas.max() - filas.min() + 1
    ancho = cols.max() - cols.min() + 1
    area = mascara.sum()
    mitad = filas.min() + alto // 2
    solidez_vertical = (filas < mitad).sum() / area  # >0.5: mas masa arriba
    forma = [area / mascara.size, alto / ancho, area / (alto * ancho), solidez_vertical]
    return np.concatenate([h_tono, h_sat, h_val, forma])


def tamano_producto(mascara):
    """Clasifica el tamano segun el area que ocupa en la foto
    (las fotos se toman a la misma distancia)."""
    frac = mascara.sum() / mascara.size
    if frac < 0.12:
        return "pequeno"
    if frac < 0.25:
        return "mediano"
    return "grande"


# ---------------------------------------------------------------------------
# Clasificador KNN
# ---------------------------------------------------------------------------
class ClasificadorKNN:
    """KNN sobre descriptores estandarizados (distancia euclidiana)."""

    def __init__(self, k=3):
        self.k = k
        self.modelo = make_pipeline(StandardScaler(),
                                    KNeighborsClassifier(n_neighbors=k, weights="distance"))
        self.entrenado = False

    def entrenar(self, X, y):
        self.modelo.fit(np.asarray(X), np.asarray(y))
        self.clases_ = list(self.modelo.classes_)
        self.entrenado = True
        return self

    def predecir(self, x):
        """Devuelve (categoria, confianza) para un solo vector."""
        proba = self.modelo.predict_proba(np.asarray(x).reshape(1, -1))[0]
        i = int(np.argmax(proba))
        return self.clases_[i], float(proba[i])

    def predecir_lote(self, X):
        return self.modelo.predict(np.asarray(X))
