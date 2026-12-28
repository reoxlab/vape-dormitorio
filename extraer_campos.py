#!/usr/bin/env python3
"""Extrae campos OpenFOAM del dormitorio a rejillas para el render.

Lee los centros de celda (campo C escrito con writeCellCentres) y los
campos s y U de cada instante guardado (cada 2 s, 0 a 120 s) de los
casos cerrado/ventilado, los pasa a una rejilla regular de 0.025 m
(180 x 104) y guarda campos.npz + numeros.json con las cifras
medidas: % de aerosol que queda en el cuarto, concentración media en
la zona de la almohada de al lado (x=1.55-2.15, y=0.60-1.10) y bajo
el techo (y=2.20-2.60), todo relativo a la bocanada inicial (s=1).
"""
import json
import re
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
DX = 0.025
NX, NY = 180, 104          # 4.5 x 2.6 m


def lee_campo(ruta, componentes):
    """Lee el internalField no uniforme de un campo OpenFOAM ASCII.

    Parámetros: ruta y número de componentes (1 escalar, 3 vector).
    Devuelve array (n, componentes) float64.
    """
    texto = Path(ruta).read_text()
    m = re.search(r"internalField\s+nonuniform\s+List<[^>]+>\s+(\d+)\s*\((.*?)\)\s*;",
                  texto, re.S)
    if not m:
        m2 = re.search(r"internalField\s+uniform\s+(\S+);", texto)
        return np.full((1, componentes), float(m2.group(1)))
    n = int(m.group(1))
    cuerpo = m.group(2).replace("(", " ").replace(")", " ")
    valores = np.fromstring(cuerpo, sep=" ")
    return valores.reshape(n, componentes)


def a_rejilla(centros, valores):
    """Pasa valores por celda a la rejilla regular NY x NX.

    Parámetros: centros (n,3) en metros y valores (n,). Devuelve
    array float32 con NaN en sólidos (cama/armario).
    """
    ix = np.clip((centros[:, 0] / DX).astype(int), 0, NX - 1)
    iy = np.clip((centros[:, 1] / DX).astype(int), 0, NY - 1)
    rejilla = np.full(NY * NX, np.nan, dtype=np.float64)
    rejilla[iy * NX + ix] = valores
    return rejilla.reshape(NY, NX).astype(np.float32)


def rellena(rejilla):
    """Rellena NaN con el vecino válido más cercano en horizontal.

    Parámetro: rejilla NYxNX. Devuelve copia sin NaN; el render dibuja
    cama y armario encima, el relleno solo evita bordes duros.
    """
    salida = rejilla.copy()
    filas_ok = np.where(~np.all(np.isnan(salida), axis=1))[0]
    for fila in range(NY):
        if np.all(np.isnan(salida[fila])):
            cerca = filas_ok[np.argmin(np.abs(filas_ok - fila))]
            salida[fila] = salida[cerca]
    for fila in range(NY):
        validos = np.where(~np.isnan(salida[fila]))[0]
        huecos = np.where(np.isnan(salida[fila]))[0]
        if len(validos) and len(huecos):
            cerca = validos[np.argmin(np.abs(huecos[:, None] - validos[None, :]), axis=1)]
            salida[fila, huecos] = salida[fila, cerca]
    return salida


def extrae_caso(nombre):
    """Extrae un caso completo y calcula sus cifras medidas.

    Parámetro: nombre del caso (cerrado/ventilado). Devuelve
    (dict de arrays apilados, dict de cifras).
    """
    caso = BASE / "casos" / nombre
    centros = lee_campo(caso / "0" / "C", 3)
    tiempos = sorted(float(d.name) for d in caso.iterdir()
                     if d.name.replace(".", "", 1).isdigit())
    s_lista, ux_lista, uy_lista = [], [], []
    historia = []
    media0 = None
    for t in tiempos:
        carpeta = caso / ("%g" % t)
        s = lee_campo(carpeta / "s", 1)[:, 0]
        u = lee_campo(carpeta / "U", 3)
        s_lista.append(rellena(a_rejilla(centros, s)))
        ux_lista.append(rellena(a_rejilla(centros, u[:, 0])))
        uy_lista.append(rellena(a_rejilla(centros, u[:, 1])))
        media = float(np.mean(s))
        if media0 is None:
            media0 = media
        # Zonas medidas sobre las celdas reales (sin relleno).
        almohada = (centros[:, 0] >= 1.55) & (centros[:, 0] <= 2.15) \
            & (centros[:, 1] >= 0.60) & (centros[:, 1] <= 1.10)
        techo = centros[:, 1] >= 2.20
        historia.append([t, 100.0 * media / media0,
                         float(np.mean(s[almohada])),
                         float(np.mean(s[techo])),
                         float(np.max(np.hypot(u[:, 0], u[:, 1])))])
        print(nombre, "t=", t, "queda %.1f %%" % historia[-1][1], flush=True)
    historia = np.array(historia, dtype=np.float64)
    cifras = {"media_inicial": media0, "instantaneas": len(tiempos),
              "queda_pct": {}, "almohada": {}, "techo": {}}
    for t in (30, 60, 90, 120):
        fila = historia[np.argmin(np.abs(historia[:, 0] - t))]
        cifras["queda_pct"][str(t)] = round(float(fila[1]), 1)
        cifras["almohada"][str(t)] = round(float(fila[2]), 4)
        cifras["techo"][str(t)] = round(float(fila[3]), 4)
    # Cruce a la almohada: primer t con media > 0.01 (1 % de la nube).
    cruces = historia[historia[:, 2] > 0.01, 0]
    cifras["cruce_almohada_s"] = float(cruces[0]) if len(cruces) else None
    cifras["vel_max_ms"] = round(float(np.max(historia[:, 4])), 3)
    datos = {"s": np.array(s_lista, dtype=np.float16),
             "Ux": np.array(ux_lista, dtype=np.float16),
             "Uy": np.array(uy_lista, dtype=np.float16),
             "historia": historia.astype(np.float32)}
    return datos, cifras


def main():
    """Extrae ambos casos y guarda campos.npz y numeros.json."""
    salida, numeros = {}, {}
    for nombre in ("cerrado", "ventilado"):
        datos, cifras = extrae_caso(nombre)
        for clave, valor in datos.items():
            salida["%s_%s" % (nombre, clave)] = valor
        numeros[nombre] = cifras
    salida["ejes"] = np.array([0.0, 4.5, 0.0, 2.6, DX])
    np.savez_compressed(BASE / "campos.npz", **salida)
    (BASE / "numeros.json").write_text(json.dumps(numeros, indent=2))
    print(json.dumps(numeros, indent=2))


if __name__ == "__main__":
    main()
