"""
Optimizador de ubicaciones de SmartWarehouse AI.

Plantea la ubicacion de productos como un problema de asignacion:
cada producto va a un hueco libre de la estanteria y se busca la
asignacion de costo total minimo (algoritmo hungaro, scipy
linear_sum_assignment).

Costo de poner el producto i en el hueco j:
    costo(i, j) = demanda_i x distancia_j x factor_nivel_j
                  + penalizacion por zona (si el hueco no es de su categoria)
                  + infinito si el producto no cabe en el hueco
"""
from dataclasses import dataclass, field, asdict
import numpy as np
from scipy.optimize import linear_sum_assignment

ORDEN_TAMANO = {"pequeno": 1, "mediano": 2, "grande": 3}
# Nivel 2 = altura de la cintura/pecho (zona de oro, mas comodo y rapido)
FACTOR_NIVEL = {1: 1.3, 2: 1.0, 3: 1.5}
PENALIZACION_ZONA = 30.0  # costo extra por dejar un producto fuera de la zona de su categoria
INCOMPATIBLE = 1e6


@dataclass
class Producto:
    id: str
    categoria: str
    tamano: str
    demanda: float           # pedidos por semana
    nombre: str = ""


@dataclass
class Hueco:
    id: str
    modulo: int              # columna de la estanteria (1 = junto al despacho)
    nivel: int               # 1 abajo, 2 medio, 3 arriba
    capacidad: str           # tamano maximo que admite
    zona: str = ""           # categoria sugerida para ese modulo ("" = libre)
    disponible: bool = True
    distancia: float = field(default=0.0)


def crear_estanteria(n_modulos=6, zonas=None, ancho_modulo=1.2, distancia_inicial=2.0):
    """Estanteria de n_modulos x 3 niveles. Los niveles de abajo admiten
    productos grandes; el de arriba solo pequenos y medianos."""
    capacidad = {1: "grande", 2: "mediano", 3: "mediano"}
    huecos = []
    for mod in range(1, n_modulos + 1):
        for niv in (1, 2, 3):
            huecos.append(Hueco(
                id=f"M{mod}-N{niv}", modulo=mod, nivel=niv,
                capacidad=capacidad[niv],
                zona=(zonas[mod - 1] if zonas else ""),
                distancia=round(distancia_inicial + (mod - 1) * ancho_modulo, 2)))
    return huecos


def cabe(producto, hueco):
    return ORDEN_TAMANO[producto.tamano] <= ORDEN_TAMANO[hueco.capacidad]


def costo_unitario(producto, hueco):
    if not cabe(producto, hueco):
        return INCOMPATIBLE
    c = producto.demanda * hueco.distancia * FACTOR_NIVEL[hueco.nivel]
    if hueco.zona and hueco.zona != producto.categoria:
        c += PENALIZACION_ZONA
    return c


def matriz_costos(productos, huecos):
    return np.array([[costo_unitario(p, h) for h in huecos] for p in productos])


def asignacion_optima(productos, huecos):
    """Asignacion de costo minimo con el algoritmo hungaro."""
    libres = [h for h in huecos if h.disponible]
    if len(libres) < len(productos):
        raise ValueError("No hay suficientes huecos disponibles")
    C = matriz_costos(productos, libres)
    filas, cols = linear_sum_assignment(C)
    return {productos[i].id: libres[j].id for i, j in zip(filas, cols)}


def asignacion_por_llegada(productos, huecos):
    """Linea base: el operario coloca cada producto, en el orden en que
    llega, en el primer hueco libre donde cabe (como se hace sin sistema)."""
    libres = [h for h in huecos if h.disponible]
    usados, asign = set(), {}
    for p in productos:
        for h in libres:
            if h.id not in usados and cabe(p, h):
                asign[p.id] = h.id
                usados.add(h.id)
                break
    return asign


def costo_total(asignacion, productos, huecos):
    idx_h = {h.id: h for h in huecos}
    return float(sum(costo_unitario(p, idx_h[asignacion[p.id]]) for p in productos))


def comparar(productos, huecos):
    base = asignacion_por_llegada(productos, huecos)
    opt = asignacion_optima(productos, huecos)
    c_base, c_opt = costo_total(base, productos, huecos), costo_total(opt, productos, huecos)
    return {
        "asignacion_inicial": base,
        "asignacion_optima": opt,
        "costo_inicial": round(c_base, 2),
        "costo_optimo": round(c_opt, 2),
        "mejora_pct": round((c_base - c_opt) / c_base * 100, 2) if c_base else 0.0,
    }


def a_dict(objs):
    return [asdict(o) for o in objs]
