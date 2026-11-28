"""
Servidor web de SmartWarehouse AI (FastAPI).

Ejecutar:
    uvicorn app:app --reload
y abrir http://127.0.0.1:8000 en el navegador.
"""
import io
import os
import zipfile
import tempfile
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

try:  # proyecto organizado en la carpeta smartwarehouse/
    from smartwarehouse.sistema import SmartWarehouse, prueba_sintetica
    from smartwarehouse.vision import cargar_imagen
    from smartwarehouse.optimizador import a_dict
except ImportError:  # todos los archivos en una sola carpeta
    from sistema import SmartWarehouse, prueba_sintetica
    from vision import cargar_imagen
    from optimizador import a_dict

app = FastAPI(title="SmartWarehouse AI", version="1.0")
BASE = os.path.dirname(os.path.abspath(__file__))
estado = {"sw": SmartWarehouse()}


@app.get("/", response_class=HTMLResponse)
def panel():
    ruta = os.path.join(BASE, "static", "index.html")
    if not os.path.exists(ruta):
        ruta = os.path.join(BASE, "index.html")
    with open(ruta, encoding="utf-8") as f:
        return f.read()


@app.get("/api/estado")
def ver_estado():
    sw = estado["sw"]
    return {"entrenado": sw.clf.entrenado, "metricas": sw.metricas,
            "productos": sw.productos, "huecos": a_dict(sw.huecos),
            "resultado": sw.resultado}


@app.post("/api/entrenar/sintetico")
def entrenar_sintetico(n_por_categoria: int = 20):
    sw = SmartWarehouse()
    estado["sw"] = sw
    met = sw.entrenar_sintetico(n_por_categoria)
    return {"metricas": met, "graficas": sw.graficas()}


@app.post("/api/entrenar/zip")
async def entrenar_zip(archivo: UploadFile = File(...)):
    """ZIP con carpetas por categoria: Bebidas/foto1.jpg, Lacteos/foto2.jpg..."""
    imgs, etiquetas = [], []
    with zipfile.ZipFile(io.BytesIO(await archivo.read())) as z:
        for nombre in z.namelist():
            partes = nombre.strip("/").split("/")
            if len(partes) >= 2 and nombre.lower().endswith((".png", ".jpg", ".jpeg")):
                imgs.append(cargar_imagen(io.BytesIO(z.read(nombre))))
                etiquetas.append(partes[-2])
    if len(set(etiquetas)) < 2:
        raise HTTPException(400, "El ZIP debe tener al menos 2 carpetas (categorias) con fotos")
    sw = SmartWarehouse()
    estado["sw"] = sw
    return {"metricas": sw.entrenar(imgs, etiquetas), "graficas": sw.graficas()}


@app.post("/api/clasificar")
async def clasificar(archivo: UploadFile = File(...), demanda: float = Form(1.0),
                     nombre: str = Form("")):
    sw = estado["sw"]
    if not sw.clf.entrenado:
        raise HTTPException(400, "Primero entrena el modelo")
    img = cargar_imagen(io.BytesIO(await archivo.read()))
    prod, vistas = sw.procesar_imagen(img, demanda, nombre=nombre)
    return {"producto": prod, "vistas": vistas}


class CambioDemanda(BaseModel):
    id: str
    demanda: float


@app.post("/api/demanda")
def cambiar_demanda(c: CambioDemanda):
    for p in estado["sw"].productos:
        if p["id"] == c.id:
            p["demanda"] = c.demanda
            return p
    raise HTTPException(404, "Producto no encontrado")


@app.post("/api/optimizar")
def optimizar():
    sw = estado["sw"]
    if not sw.productos:
        raise HTTPException(400, "No hay productos clasificados")
    res = sw.optimizar()
    return {"resultado": res, "tabla": sw.tabla().to_dict(orient="records"),
            "graficas": sw.graficas()}


@app.post("/api/demo")
def demo():
    """Prueba sintetica completa con 8 objetos."""
    sw, vistas, reales, aciertos = prueba_sintetica()
    estado["sw"] = sw
    return {"metricas": sw.metricas, "aciertos": aciertos, "total": len(reales),
            "productos": sw.productos, "vistas": vistas, "resultado": sw.resultado,
            "tabla": sw.tabla().to_dict(orient="records"), "graficas": sw.graficas()}


@app.post("/api/reiniciar")
def reiniciar():
    estado["sw"] = SmartWarehouse()
    return {"ok": True}


@app.get("/api/exportar/{formato}")
def exportar(formato: str):
    sw = estado["sw"]
    if not sw.productos:
        raise HTTPException(400, "No hay datos para exportar")
    carpeta = tempfile.mkdtemp()
    archivos = {os.path.splitext(a)[1][1:]: a for a in sw.exportar(carpeta)}
    if formato not in archivos:
        raise HTTPException(400, "Formato no valido: usa csv, xlsx o json")
    return FileResponse(archivos[formato], filename=f"smartwarehouse_ubicaciones.{formato}")
