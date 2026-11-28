"""Pruebas automaticas de SmartWarehouse AI.  Ejecutar:  pytest -v"""
import os
import sys
import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))  # carpeta del proyecto
sys.path.insert(0, AQUI)                   # por si todo esta en una sola carpeta

try:  # proyecto organizado en la carpeta smartwarehouse/
    from smartwarehouse.datos_sinteticos import generar_foto, generar_dataset, CATEGORIAS
    from smartwarehouse.vision import segmentar, descriptores, ClasificadorKNN, NOMBRES_DESCRIPTORES
    from smartwarehouse.optimizador import (Producto, crear_estanteria, asignacion_optima,
                                            asignacion_por_llegada, costo_total, cabe)
    from smartwarehouse.sistema import SmartWarehouse, prueba_sintetica
except ImportError:  # todos los archivos en una sola carpeta
    from datos_sinteticos import generar_foto, generar_dataset, CATEGORIAS
    from vision import segmentar, descriptores, ClasificadorKNN, NOMBRES_DESCRIPTORES
    from optimizador import (Producto, crear_estanteria, asignacion_optima,
                             asignacion_por_llegada, costo_total, cabe)
    from sistema import SmartWarehouse, prueba_sintetica


def test_1_segmentacion_separa_objeto_del_fondo():
    rng = np.random.default_rng(1)
    for cat in CATEGORIAS:
        img, real = generar_foto(cat, rng)
        pred = segmentar(img)
        iou = (pred & real).sum() / (pred | real).sum()
        assert iou > 0.85, f"IoU bajo en {cat}: {iou:.2f}"


def test_2_descriptores_tamano_fijo_y_sin_nan():
    rng = np.random.default_rng(2)
    img, _ = generar_foto("Snacks", rng)
    x = descriptores(img)
    assert x.shape == (len(NOMBRES_DESCRIPTORES),)
    assert np.all(np.isfinite(x))


def test_3_knn_clasifica_imagenes_nuevas():
    entreno = generar_dataset(15, semilla=0)
    prueba = generar_dataset(6, semilla=99)
    clf = ClasificadorKNN(k=3).entrenar([descriptores(d[0]) for d in entreno],
                                        [d[1] for d in entreno])
    pred = clf.predecir_lote([descriptores(d[0]) for d in prueba])
    exactitud = np.mean(pred == np.array([d[1] for d in prueba]))
    assert exactitud >= 0.9, f"Exactitud {exactitud:.2f}"


def _caso_pequeno():
    huecos = crear_estanteria(n_modulos=3)
    prods = [Producto("A", "Bebidas", "grande", 20), Producto("B", "Snacks", "mediano", 5),
             Producto("C", "Lacteos", "pequeno", 40), Producto("D", "Limpieza", "mediano", 1)]
    return prods, huecos


def test_4_optimizador_respeta_tamano_y_no_repite_huecos():
    prods, huecos = _caso_pequeno()
    asign = asignacion_optima(prods, huecos)
    idx = {h.id: h for h in huecos}
    assert len(set(asign.values())) == len(prods)
    assert all(cabe(p, idx[asign[p.id]]) for p in prods)


def test_5_asignacion_optima_no_es_peor_que_otras():
    prods, huecos = _caso_pequeno()
    c_opt = costo_total(asignacion_optima(prods, huecos), prods, huecos)
    c_base = costo_total(asignacion_por_llegada(prods, huecos), prods, huecos)
    assert c_opt <= c_base
    # Comparacion con 300 asignaciones aleatorias validas
    rng = np.random.default_rng(5)
    for _ in range(300):
        perm = rng.permutation(len(huecos))[:len(prods)]
        a = {p.id: huecos[j].id for p, j in zip(prods, perm)}
        if all(cabe(p, huecos[j]) for p, j in zip(prods, perm)):
            assert c_opt <= costo_total(a, prods, huecos) + 1e-9


def test_6_exportacion_genera_archivos(tmp_path):
    sw, _, _, _ = prueba_sintetica()
    archivos = sw.exportar(str(tmp_path))
    assert all(os.path.exists(a) for a in archivos)
    df = pd.read_csv(archivos[0])
    assert {"id", "categoria", "hueco_sugerido"} <= set(df.columns)
    assert len(df) == 8


def test_7_api_demo_responde_y_mejora_el_costo():
    from fastapi.testclient import TestClient
    from app import app
    cliente = TestClient(app)
    assert cliente.get("/").status_code == 200
    r = cliente.post("/api/demo")
    assert r.status_code == 200
    datos = r.json()
    assert datos["resultado"]["costo_optimo"] < datos["resultado"]["costo_inicial"]
    assert cliente.get("/api/exportar/xlsx").status_code == 200
