"""
Prueba sintetica completa con 8 objetos.  Ejecutar:  python prueba_sintetica.py

Guarda en la carpeta "resultados/":
  - fig1_dataset.png          ejemplos del dataset de entrenamiento
  - fig2_segmentacion.png     foto -> mascara -> objeto sin fondo (8 objetos)
  - fig3_confusion.png        matriz de confusion del KNN
  - fig4_antes.png / fig5_despues.png   estanteria antes y despues
  - fig6_costos.png           comparacion de costos
  - ubicaciones.csv / .xlsx / resultado.json
Tambien guarda las 8 fotos en "fotos_prueba/" para subirlas desde el panel.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

try:  # proyecto organizado en la carpeta smartwarehouse/
    from smartwarehouse.sistema import prueba_sintetica, OBJETOS_PRUEBA
    from smartwarehouse.datos_sinteticos import generar_dataset, generar_foto, CATEGORIAS
    from smartwarehouse.vision import segmentar, recortar
except ImportError:  # todos los archivos en una sola carpeta
    from sistema import prueba_sintetica, OBJETOS_PRUEBA
    from datos_sinteticos import generar_dataset, generar_foto, CATEGORIAS
    from vision import segmentar, recortar

OUT = "resultados"
os.makedirs(OUT, exist_ok=True)
os.makedirs("fotos_prueba", exist_ok=True)

sw, vistas, reales, aciertos = prueba_sintetica()

# Fotos de prueba (las mismas, misma semilla) para usarlas en el panel
rng = np.random.default_rng(123)
fotos = []
for i, (cat, nombre, dem) in enumerate(OBJETOS_PRUEBA, 1):
    img, _ = generar_foto(cat, rng)
    fotos.append(img)
    Image.fromarray(img).save(f"fotos_prueba/PR{i:02d}_{nombre.replace(' ', '_')}.png")

# Figura 1: muestra del dataset de entrenamiento
datos = generar_dataset(20, 0)
fig, axs = plt.subplots(len(CATEGORIAS), 5, figsize=(9, 9.5))
for f, cat in enumerate(CATEGORIAS):
    ej = [d for d in datos if d[1] == cat][:5]
    for c in range(5):
        axs[f, c].imshow(ej[c][0]); axs[f, c].axis("off")
    axs[f, 0].set_title(cat, loc="left", fontsize=10)
fig.suptitle("Dataset de entrenamiento (100 fotos etiquetadas, 20 por categoria)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_dataset.png", dpi=130); plt.close()

# Figura 2: segmentacion de los 8 objetos
fig, axs = plt.subplots(3, 8, figsize=(15, 6.2))
for i, img in enumerate(fotos):
    m = segmentar(img)
    p = sw.productos[i]
    axs[0, i].imshow(img); axs[0, i].set_title(f"{p['id']} {OBJETOS_PRUEBA[i][1]}", fontsize=8)
    axs[1, i].imshow(m, cmap="gray")
    axs[2, i].imshow(recortar(img, m))
    axs[2, i].set_title(f"{p['categoria']} ({p['confianza']:.0%})\n{p['tamano']}", fontsize=8,
                        color="green" if p["categoria"] == reales[i] else "red")
    for f in range(3):
        axs[f, i].axis("off")
axs[0, 0].text(-40, 128, "Foto", rotation=90, va="center")
axs[1, 0].text(-40, 128, "Mascara", rotation=90, va="center")
axs[2, 0].text(-40, 128, "Sin fondo", rotation=90, va="center")
fig.suptitle(f"Segmentacion y clasificacion KNN de los 8 objetos de prueba ({aciertos}/8 correctos)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_segmentacion.png", dpi=130); plt.close()

for nombre, fig in (("fig3_confusion", sw.grafica_confusion()),
                    ("fig4_antes", sw.grafica_estanteria("asignacion_inicial")),
                    ("fig5_despues", sw.grafica_estanteria("asignacion_optima")),
                    ("fig6_costos", sw.grafica_costos())):
    fig.savefig(f"{OUT}/{nombre}.png", dpi=150, bbox_inches="tight"); plt.close(fig)

sw.exportar(OUT)

r = sw.resultado
print("=== SmartWarehouse AI - prueba sintetica (8 objetos) ===")
print(f"Exactitud KNN (validacion cruzada, 100 fotos): {sw.metricas['exactitud_cv']:.1%}")
print(f"Objetos de prueba clasificados correctamente: {aciertos}/8")
print(sw.tabla()[["id", "nombre", "categoria", "confianza", "tamano", "demanda",
                  "hueco_inicial", "hueco_sugerido"]].to_string(index=False))
print(f"Costo inicial (por orden de llegada): {r['costo_inicial']:.2f}")
print(f"Costo con asignacion optima:          {r['costo_optimo']:.2f}")
print(f"Mejora:                               {r['mejora_pct']:.2f} %")
