#!/usr/bin/env python3
"""Escribe la bocanada inicial (aerosol y velocidad) en 0/s y 0/U.

Lee constant/polyMesh del caso, calcula el centro de cada celda y
marca con s=1 la nube exhalada (x=0.85-1.45 m, y=1.05-1.45 m) con
velocidad de salida (0.9, 0.15) m/s; el núcleo (x=0.90-1.30 m,
y=1.13-1.37 m) sale a (1.4, 0.20) m/s. Se usa en vez de setFields,
que en OpenFOAM 14 no aplicó las regiones en este caso (verificado:
0/s y 0/U quedaron uniformes). Uso: aplicar_bocanada.py <caso>
"""
import re
import sys
from pathlib import Path


def leer_lista(ruta):
    """Lee una lista de polyMesh y devuelve su contenido como texto.

    Parámetro: ruta del archivo. Devuelve el texto entre paréntesis.
    """
    texto = Path(ruta).read_text()
    inicio = texto.index("\n(\n") + 3
    fin = texto.rindex("\n)")
    return texto[inicio:fin]


def centros_celda(caso):
    """Calcula el centro (x, y) de cada celda desde constant/polyMesh.

    Promedia los vértices de las caras de cada celda; en malla
    cartesiana uniforme eso da el centro exacto. Devuelve la lista de
    centros en el orden de celdas de OpenFOAM.
    """
    malla = Path(caso) / "constant" / "polyMesh"
    puntos = [tuple(float(v) for v in m.groups())
              for m in re.finditer(r"\(([\d.eE+-]+) ([\d.eE+-]+) ([\d.eE+-]+)\)",
                                   leer_lista(malla / "points"))]
    caras = [[int(v) for v in m.group(1).split()]
             for m in re.finditer(r"\d+\(([\d ]+)\)", leer_lista(malla / "faces"))]
    duenos = [int(v) for v in leer_lista(malla / "owner").split()]
    vecinos = [int(v) for v in leer_lista(malla / "neighbour").split()]
    n_celdas = max(duenos) + 1
    suma = [[0.0, 0.0, 0] for _ in range(n_celdas)]
    for cara, dueno in zip(caras, duenos):
        for vertice in cara:
            suma[dueno][0] += puntos[vertice][0]
            suma[dueno][1] += puntos[vertice][1]
            suma[dueno][2] += 1
    for i, vecino in enumerate(vecinos):
        for vertice in caras[i]:
            suma[vecino][0] += puntos[vertice][0]
            suma[vecino][1] += puntos[vertice][1]
            suma[vecino][2] += 1
    return [(sx / n, sy / n) for sx, sy, n in suma]


def reescribir_campo(ruta, valores):
    """Sustituye el internalField uniforme por la lista no uniforme dada.

    Parámetros: ruta del campo y lista de valores como texto.
    """
    texto = Path(ruta).read_text()
    lista = "nonuniform List<%s> %d\n(\n%s\n)" % (
        "vector" if valores[0].startswith("(") else "scalar",
        len(valores), "\n".join(valores))
    texto = re.sub(r"internalField uniform [^;]+;",
                   "internalField " + lista + ";", texto, count=1)
    Path(ruta).write_text(texto)


def main():
    """Aplica la bocanada inicial al caso indicado en la línea de comandos."""
    caso = Path(sys.argv[1])
    centros = centros_celda(caso)
    aerosol, velocidad = [], []
    for (x, y) in centros:
        en_nube = 0.85 <= x <= 1.45 and 1.05 <= y <= 1.45
        en_nucleo = 0.90 <= x <= 1.30 and 1.13 <= y <= 1.37
        aerosol.append("1" if en_nube else "0")
        if en_nucleo:
            velocidad.append("(1.4 0.2 0)")
        elif en_nube:
            velocidad.append("(0.9 0.15 0)")
        else:
            velocidad.append("(0 0 0)")
    reescribir_campo(caso / "0" / "s", aerosol)
    reescribir_campo(caso / "0" / "U", velocidad)
    media = sum(float(a) for a in aerosol) / len(aerosol)
    print(caso, "celdas", len(centros), "media inicial s =", round(media, 5))


if __name__ == "__main__":
    main()
