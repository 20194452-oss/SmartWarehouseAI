# SmartWarehouse AI

Algoritmo inteligente para optimizar la ubicación de productos en almacenes comerciales.
Curso: Inteligencia Artificial Aplicada, Universidad de Lima (2026-2).

La herramienta identifica cada producto a partir de una foto: lo separa del fondo, calcula
descriptores visuales y lo clasifica con KNN. Después sugiere en qué hueco libre de la estantería
debe ir, buscando la asignación de costo mínimo (algoritmo húngaro) según la demanda y la distancia
al punto de despacho.

## Requisitos
- Python 3.10 o superior

```bash
pip install -r requirements.txt
```

## Cómo ejecutarlo

### 1. Panel web
```bash
uvicorn app:app --reload
```
Abre http://127.0.0.1:8000 en el navegador. Luego:
1. **Entrenar**: usa el dataset sintético o sube un ZIP con una carpeta por categoría (`Bebidas/foto1.jpg`, `Lacteos/foto2.jpg`, ...).
2. **Identificar**: sube una foto (hay 8 de ejemplo: `PR01_...png` a `PR08_...png`), escribe la demanda semanal y pulsa *Clasificar*.
3. **Optimizar**: pulsa *Optimizar ubicaciones* para ver la estantería antes y después.
4. **Exportar**: descarga el resultado en CSV, Excel o JSON.

El botón **Ejecutar prueba sintética (8 objetos)** hace todo el flujo de una vez.
La documentación automática de la API está en http://127.0.0.1:8000/docs.

### 2. Prueba sintética por consola
```bash
python prueba_sintetica.py
```
Guarda las gráficas y las tablas en la carpeta `resultados/`.

### 3. Tests automáticos (7)
```bash
pytest -v
```

## Archivos
| Archivo | Qué hace |
|---|---|
| `vision.py` | Segmentación del fondo, descriptores de color y forma, clasificador KNN |
| `datos_sinteticos.py` | Genera fotos sintéticas de 5 categorías sobre fondo limpio |
| `optimizador.py` | Estantería, matriz de costos, asignación húngara y línea base |
| `sistema.py` | Une todo: entrenamiento, procesamiento, gráficas y exportación |
| `app.py` | Servidor FastAPI (API + panel) |
| `index.html` | Panel de usuario |
| `prueba_sintetica.py` | Prueba completa con 8 objetos |
| `test_smartwarehouse.py` | 7 pruebas automáticas |
| `PR01...PR08 *.png` | Fotos de prueba para subir desde el panel |
| `fig*.png`, `0*_*.png` | Figuras y capturas de los resultados |

El código funciona tanto con todos los archivos en una sola carpeta como organizado en subcarpetas (`smartwarehouse/`, `static/`, `tests/`).

## Modelo de costo
```
costo(producto i, hueco j) = demanda_i × distancia_j × factor_nivel_j
                             + 30 si el módulo es de otra categoría
                             + ∞ si el producto no cabe en el hueco
factor_nivel: nivel 1 = 1.3 · nivel 2 = 1.0 (zona de oro) · nivel 3 = 1.5
```
La línea base es la ubicación por orden de llegada: cada producto va al primer hueco libre donde cabe.

## Endpoints principales
| Método | Ruta | Descripción |
|---|---|---|
| GET | `/` | Panel de usuario |
| POST | `/api/entrenar/sintetico` | Entrena el KNN con el dataset sintético |
| POST | `/api/entrenar/zip` | Entrena con un ZIP de fotos propias |
| POST | `/api/clasificar` | Segmenta y clasifica una foto |
| POST | `/api/optimizar` | Calcula la asignación de costo mínimo |
| POST | `/api/demo` | Ejecuta la prueba de 8 objetos |
| GET | `/api/exportar/{csv,xlsx,json}` | Descarga los resultados |
