"""
Flujo completo de SmartWarehouse AI (lo usan el servidor, la prueba y los tests).

    fotos etiquetadas -> entrenar KNN
    fotos nuevas -> segmentar -> descriptores -> categoria + tamano
    productos + demanda + huecos libres -> asignacion de costo minimo
    -> graficas y exportacion (CSV, Excel, JSON)
"""
import io
import os
import json
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix

try:  # proyecto organizado en la carpeta smartwarehouse/
    from .vision import segmentar, descriptores, tamano_producto, recortar, ClasificadorKNN
    from .datos_sinteticos import generar_dataset, generar_foto, CATEGORIAS
    from .optimizador import Producto, crear_estanteria, comparar, a_dict, FACTOR_NIVEL
except ImportError:  # todos los archivos en una sola carpeta
    from vision import segmentar, descriptores, tamano_producto, recortar, ClasificadorKNN
    from datos_sinteticos import generar_dataset, generar_foto, CATEGORIAS
    from optimizador import Producto, crear_estanteria, comparar, a_dict, FACTOR_NIVEL

ZONAS = ["Bebidas", "Snacks", "Lacteos", "Limpieza", "Abarrotes", ""]


def img_a_base64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def fig_a_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


class SmartWarehouse:
    def __init__(self, k=3):
        self.clf = ClasificadorKNN(k=k)
        self.metricas = {}
        self.productos = []      # productos procesados (dicts)
        self.huecos = crear_estanteria(zonas=ZONAS)
        self.resultado = None

    # ------------------------------------------------------------------ IA
    def entrenar(self, imagenes, etiquetas):
        X = np.array([descriptores(img) for img in imagenes])
        y = np.array(etiquetas)
        # Validacion cruzada de 5 particiones para medir la exactitud
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        y_cv = cross_val_predict(ClasificadorKNN(self.clf.k).modelo, X, y, cv=cv)
        self.clf.entrenar(X, y)
        self.metricas = {
            "n_imagenes": int(len(y)),
            "categorias": sorted(set(y)),
            "exactitud_cv": round(float(accuracy_score(y, y_cv)), 4),
            "matriz_confusion": confusion_matrix(y, y_cv, labels=sorted(set(y))).tolist(),
        }
        return self.metricas

    def entrenar_sintetico(self, n_por_categoria=20, semilla=0):
        datos = generar_dataset(n_por_categoria, semilla)
        return self.entrenar([d[0] for d in datos], [d[1] for d in datos])

    def procesar_imagen(self, img, demanda=1.0, id_producto=None, nombre=""):
        mascara = segmentar(img)
        x = descriptores(img, mascara)
        categoria, confianza = self.clf.predecir(x)
        prod = {
            "id": id_producto or f"PR{len(self.productos) + 1:02d}",
            "nombre": nombre,
            "categoria": categoria,
            "confianza": round(confianza, 3),
            "tamano": tamano_producto(mascara),
            "demanda": float(demanda),
            "area_px": int(mascara.sum()),
        }
        self.productos.append(prod)
        vistas = {
            "original": img_a_base64(img),
            "mascara": img_a_base64(mascara.astype(np.uint8) * 255),
            "segmentado": img_a_base64(recortar(img, mascara)),
        }
        return prod, vistas

    # ------------------------------------------------------- Optimizacion
    def optimizar(self, ocupados=("M1-N2", "M2-N1", "M3-N2", "M4-N3", "M5-N2", "M6-N1")):
        for h in self.huecos:
            h.disponible = h.id not in ocupados
        prods = [Producto(id=p["id"], categoria=p["categoria"], tamano=p["tamano"],
                          demanda=p["demanda"], nombre=p.get("nombre", ""))
                 for p in self.productos]
        self.resultado = comparar(prods, self.huecos)
        return self.resultado

    # ---------------------------------------------------------- Reportes
    def tabla(self):
        if not self.productos:
            return pd.DataFrame()
        df = pd.DataFrame(self.productos)
        if self.resultado:
            idx = {h.id: h for h in self.huecos}
            for col, clave in (("hueco_inicial", "asignacion_inicial"),
                               ("hueco_sugerido", "asignacion_optima")):
                df[col] = df["id"].map(self.resultado[clave])
            df["distancia_m"] = df["hueco_sugerido"].map(lambda h: idx[h].distancia)
            df["nivel"] = df["hueco_sugerido"].map(lambda h: idx[h].nivel)
        return df

    def exportar(self, carpeta):
        os.makedirs(carpeta, exist_ok=True)
        df = self.tabla()
        df.to_csv(f"{carpeta}/ubicaciones.csv", index=False, encoding="utf-8-sig")
        with pd.ExcelWriter(f"{carpeta}/ubicaciones.xlsx") as xw:
            df.to_excel(xw, sheet_name="Ubicaciones", index=False)
            pd.DataFrame(a_dict(self.huecos)).to_excel(xw, sheet_name="Estanteria", index=False)
            if self.resultado:
                pd.DataFrame([{k: v for k, v in self.resultado.items()
                               if not k.startswith("asignacion")}]).to_excel(
                    xw, sheet_name="Resumen", index=False)
        with open(f"{carpeta}/resultado.json", "w", encoding="utf-8") as f:
            json.dump({"metricas": self.metricas, "productos": self.productos,
                       "resultado": self.resultado}, f, ensure_ascii=False, indent=2)
        return [f"{carpeta}/ubicaciones.csv", f"{carpeta}/ubicaciones.xlsx",
                f"{carpeta}/resultado.json"]

    # ----------------------------------------------------------- Graficas
    def grafica_confusion(self):
        cats = self.metricas["categorias"]
        M = np.array(self.metricas["matriz_confusion"])
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        ax.imshow(M, cmap="Blues")
        ax.set_xticks(range(len(cats)), cats, rotation=35, ha="right")
        ax.set_yticks(range(len(cats)), cats)
        for i in range(len(cats)):
            for j in range(len(cats)):
                ax.text(j, i, M[i, j], ha="center", va="center",
                        color="white" if M[i, j] > M.max() / 2 else "black")
        ax.set(xlabel="Predicho", ylabel="Real",
               title=f"Matriz de confusion KNN (exactitud CV = {self.metricas['exactitud_cv']:.0%})")
        return fig

    def grafica_costos(self):
        r = self.resultado
        fig, ax = plt.subplots(figsize=(5.2, 4))
        barras = ax.bar(["Ubicacion por llegada\n(sin sistema)", "SmartWarehouse AI\n(costo minimo)"],
                        [r["costo_inicial"], r["costo_optimo"]], color=["#9aa3ad", "#1f8a5b"])
        for b in barras:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.01,
                    f"{b.get_height():.0f}", ha="center", fontsize=11)
        ax.set(ylabel="Costo (unidades relativas)",
               title=f"Costo de recorrido: mejora de {r['mejora_pct']:.2f} %")
        return fig

    def grafica_estanteria(self, clave):
        idx_p = {p["id"]: p for p in self.productos}
        asign = {v: k for k, v in self.resultado[clave].items()}
        colores = {"Bebidas": "#d9534f", "Lacteos": "#5bc0de", "Limpieza": "#9b59b6",
                   "Snacks": "#f0ad4e", "Abarrotes": "#a0522d"}
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        for h in self.huecos:
            x, y = h.modulo - 1, h.nivel - 1
            if not h.disponible:
                fc, txt = "#555", "ocupado"
            elif h.id in asign:
                p = idx_p[asign[h.id]]
                fc, txt = colores.get(p["categoria"], "#ccc"), f"{p['id']}\n{p['categoria']}\nd={p['demanda']:.0f}"
            else:
                fc, txt = "#f4f4f4", "libre"
            ax.add_patch(plt.Rectangle((x, y), 0.95, 0.9, fc=fc, ec="black"))
            ax.text(x + 0.47, y + 0.45, txt, ha="center", va="center", fontsize=7,
                    color="white" if fc == "#555" else "black")
        for m, z in enumerate(ZONAS):
            ax.text(m + 0.47, 3.05, z or "(libre)", ha="center", fontsize=7, style="italic")
        ax.set_xlim(-0.1, 6); ax.set_ylim(-0.1, 3.3)
        ax.set_xticks([i + 0.47 for i in range(6)], [f"Modulo {i+1}\n{self.huecos[i*3].distancia} m" for i in range(6)], fontsize=7)
        ax.set_yticks([0.45, 1.45, 2.45], ["Nivel 1", "Nivel 2", "Nivel 3"])
        ax.annotate("▲ DESPACHO (punto de salida)", xy=(-0.05, -0.95), xycoords="data", fontsize=8, weight="bold", color="#1f8a5b",
                    annotation_clip=False)
        titulo = "Antes: ubicacion por orden de llegada" if clave == "asignacion_inicial" \
            else "Despues: asignacion de costo minimo (SmartWarehouse AI)"
        ax.set_title(titulo)
        for s in ax.spines.values():
            s.set_visible(False)
        return fig

    def graficas(self):
        g = {}
        if self.metricas:
            g["confusion"] = fig_a_base64(self.grafica_confusion())
        if self.resultado:
            g["costos"] = fig_a_base64(self.grafica_costos())
            g["antes"] = fig_a_base64(self.grafica_estanteria("asignacion_inicial"))
            g["despues"] = fig_a_base64(self.grafica_estanteria("asignacion_optima"))
        return g


# ---------------------------------------------------------------------------
# Prueba sintetica con 8 objetos (la misma que se reporta en el informe)
# ---------------------------------------------------------------------------
OBJETOS_PRUEBA = [  # (categoria real, nombre, demanda semanal) en orden de llegada
    ("Abarrotes", "Arroz 5 kg", 6),
    ("Limpieza", "Lejia 4 L", 9),
    ("Lacteos", "Leche 1 L", 30),
    ("Snacks", "Papas fritas", 18),
    ("Bebidas", "Gaseosa 1.5 L", 35),
    ("Abarrotes", "Azucar 5 kg", 12),
    ("Bebidas", "Agua 2.5 L", 22),
    ("Limpieza", "Detergente 2 L", 5),
]


def prueba_sintetica(semilla_entrenamiento=0, semilla_prueba=123):
    sw = SmartWarehouse(k=3)
    sw.entrenar_sintetico(20, semilla_entrenamiento)
    rng = np.random.default_rng(semilla_prueba)
    vistas, reales = [], []
    for i, (cat, nombre, demanda) in enumerate(OBJETOS_PRUEBA, 1):
        img, _ = generar_foto(cat, rng)
        prod, v = sw.procesar_imagen(img, demanda, f"PR{i:02d}", nombre)
        vistas.append(v)
        reales.append(cat)
    sw.optimizar()
    aciertos = sum(p["categoria"] == r for p, r in zip(sw.productos, reales))
    return sw, vistas, reales, aciertos
