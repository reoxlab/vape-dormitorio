#!/usr/bin/env python3
"""Genera los casos OpenFOAM 2D del dormitorio con aerosol de vape.

Dormitorio de 4.5 m (ancho) x 2.6 m (alto) en corte 2D. Cama sólida
x=0.25-2.25 m, y=0-0.55 m; armario sólido x=3.60-4.10 m, y=0-2.05 m.
La persona, sentada en la cama a la izquierda, exhala una bocanada:
nube inicial de aerosol (escalar pasivo s=1) x=0.85-1.45 m,
y=1.05-1.45 m con velocidad de salida hacia la derecha (0.9 m/s,
núcleo 1.4 m/s). Caso cerrado: ventana (pared izquierda,
y=1.45-2.30 m) y puerta (pared derecha, y=0-2.05 m) con velocidad
cero. Caso ventilado: brisa invernal entrando por la ventana abierta
a 0.35 m/s y saliendo por la puerta abierta (0.145 m/s, mismo caudal
en la rebanada 2D: 0.35*0.85 = 0.145*2.05 aprox.). Difusividad
turbulenta constante del aerosol: 0.001 m2/s. 120 s simulados.
"""
import shutil
from pathlib import Path

# --- Parámetros del caso (metros, segundos) ---
DX = 0.025
V_VENTANA = 0.35                    # m/s, brisa por la ventana abierta
ALTO_VENTANA = 0.85                 # y=1.45-2.30
ALTO_PUERTA = 2.05                  # y=0-2.05
V_PUERTA = V_VENTANA * ALTO_VENTANA / ALTO_PUERTA   # 0.1451 m/s
T_FINAL = 120.0
DT = 0.025

# Rejilla tensorial: líneas de corte y sólidos (cama y armario).
XS = [0.0, 0.25, 2.25, 3.60, 4.10, 4.50]
YS = [0.0, 0.55, 1.45, 2.05, 2.30, 2.60]
SOLIDOS = [(0.25, 2.25, 0.0, 0.55),    # cama
           (3.60, 4.10, 0.0, 2.05)]    # armario
BLOQUES = []
for i in range(len(XS) - 1):
    for j in range(len(YS) - 1):
        b = (XS[i], XS[i + 1], YS[j], YS[j + 1])
        if b not in SOLIDOS and not any(
                b[0] >= s[0] and b[1] <= s[1] and b[2] >= s[2] and b[3] <= s[3]
                for s in SOLIDOS):
            BLOQUES.append(b)


def cabecera(clase, ubicacion, objeto):
    """Devuelve la cabecera FoamFile de un diccionario OpenFOAM.

    Parámetros: clase, ubicación y nombre del objeto. Devuelve texto.
    """
    return ("FoamFile\n{\n    format ascii;\n    class %s;\n"
            "    location \"%s\";\n    object %s;\n}\n" % (clase, ubicacion, objeto))


def vertices_y_bloques():
    """Construye vértices únicos y la lista de bloques de blockMesh.

    Sin parámetros. Devuelve (texto_vertices, texto_bloques, caras),
    donde caras mapea cada bloque a sus 6 caras como índices.
    """
    indice = {}
    puntos = []

    def vid(x, y, z):
        """Devuelve el índice del vértice (x, y, z), creándolo si falta."""
        clave = (round(x, 4), round(y, 4), round(z, 4))
        if clave not in indice:
            indice[clave] = len(puntos)
            puntos.append(clave)
        return indice[clave]

    lineas = []
    caras = []
    for (x0, x1, y0, y1) in BLOQUES:
        v = [vid(x0, y0, 0), vid(x1, y0, 0), vid(x1, y1, 0), vid(x0, y1, 0),
             vid(x0, y0, DX), vid(x1, y0, DX), vid(x1, y1, DX), vid(x0, y1, DX)]
        nx = round((x1 - x0) / DX)
        ny = round((y1 - y0) / DX)
        lineas.append("    hex (%s) (%d %d 1) simpleGrading (1 1 1)"
                      % (" ".join(str(i) for i in v), nx, ny))
        caras.append({
            "oeste": (v[0], v[4], v[7], v[3]),
            "este": (v[1], v[2], v[6], v[5]),
            "sur": (v[0], v[1], v[5], v[4]),
            "norte": (v[3], v[7], v[6], v[2]),
            "atras": (v[0], v[3], v[2], v[1]),
            "frente": (v[4], v[5], v[6], v[7]),
        })
    texto_v = "\n".join("    (%g %g %g)" % p for p in puntos)
    return texto_v, "\n".join(lineas), caras


def es_solido(x, y):
    """Dice si el punto (x, y) cae dentro de cama o armario.

    Parámetros: coordenadas en metros. Devuelve True si es sólido.
    """
    return any(s[0] < x < s[1] and s[2] < y < s[3] for s in SOLIDOS)


def texto_blockmesh():
    """Devuelve el blockMeshDict completo clasificando cada cara externa.

    Sin parámetros. Ventana: x=0, y en 1.45-2.30. Puerta: x=4.5,
    y en 0-2.05. El resto de caras externas o contra sólidos: paredes.
    Las caras internas entre bloques las fusiona blockMesh solo.
    """
    verts, bloques, c = vertices_y_bloques()
    ventana, puerta, paredes, frente = [], [], [], []

    def linea(cara):
        """Formatea una cara como línea de parche de blockMesh."""
        return "            (%s)" % " ".join(str(i) for i in cara)

    for (x0, x1, y0, y1), cara in zip(BLOQUES, c):
        # Vecino al otro lado de cada cara: si hay bloque, es interna.
        vecinos = {
            "oeste": (x0 - 0.01, (y0 + y1) / 2), "este": (x1 + 0.01, (y0 + y1) / 2),
            "sur": ((x0 + x1) / 2, y0 - 0.01), "norte": ((x0 + x1) / 2, y1 + 0.01),
        }
        for lado, (vx, vy) in vecinos.items():
            dentro = (0.0 < vx < 4.50 and 0.0 < vy < 2.60
                      and not es_solido(vx, vy))
            if dentro:
                continue    # cara interna: no va a ningún parche
            if lado == "oeste" and x0 == 0.0 and y0 >= 1.45 and y1 <= 2.30:
                ventana.append(linea(cara[lado]))
            elif lado == "este" and x1 == 4.50 and y1 <= 2.05:
                puerta.append(linea(cara[lado]))
            else:
                paredes.append(linea(cara[lado]))
        frente.append(linea(cara["atras"]))
        frente.append(linea(cara["frente"]))
    return (
        cabecera("dictionary", "system", "blockMeshDict")
        + "scale 1;\nvertices\n(\n%s\n);\nblocks\n(\n%s\n);\nedges ();\n"
          "boundary\n(\n"
          "    ventana { type patch; faces (\n%s\n    ); }\n"
          "    puerta { type patch; faces (\n%s\n    ); }\n"
          "    paredes { type wall; faces (\n%s\n    ); }\n"
          "    frenteYatras { type empty; faces (\n%s\n    ); }\n"
          ");\nmergePatchPairs ();\n"
        % (verts, bloques, "\n".join(ventana), "\n".join(puerta),
           "\n".join(paredes), "\n".join(frente)))


def campo(nombre, dimensiones, interno, bcs):
    """Devuelve el texto de un campo inicial con sus condiciones de borde.

    Parámetros: nombre, dimensiones, valor interno y dict parche->cuerpo.
    """
    cuerpo = "\n".join(
        "    %s\n    {\n%s\n    }" % (p, t) for p, t in bcs.items())
    clase = "volVectorField" if nombre == "U" else "volScalarField"
    return (cabecera(clase, "0", nombre)
            + "dimensions %s;\ninternalField %s;\nboundaryField\n{\n%s\n}\n"
            % (dimensiones, interno, cuerpo))


def generar_caso(destino, ventilado):
    """Escribe un caso OpenFOAM completo en ``destino``.

    Parámetros: ruta destino y ``ventilado`` (True: ventana y puerta
    abiertas con brisa; False: todo cerrado, velocidad cero).
    """
    destino = Path(destino)
    if destino.exists():
        shutil.rmtree(destino)
    for sub in ("0", "constant", "system"):
        (destino / sub).mkdir(parents=True)
    v_ven = V_VENTANA if ventilado else 0.0
    v_pue = V_PUERTA if ventilado else 0.0

    def escribir(ruta, texto):
        """Escribe ``texto`` en la ruta del caso indicada."""
        (destino / ruta).write_text(texto)

    escribir("system/blockMeshDict", texto_blockmesh())
    escribir("system/controlDict",
             cabecera("dictionary", "system", "controlDict")
             + "solver incompressibleFluid;\n"
               "startFrom startTime;\nstartTime 0;\nstopAt endTime;\n"
               "endTime %g;\ndeltaT %g;\nwriteControl runTime;\n"
               "writeInterval 2;\npurgeWrite 0;\nwriteFormat ascii;\n"
               "writePrecision 6;\nwriteCompression off;\n"
               "timeFormat general;\ntimePrecision 6;\n"
               "runTimeModifiable false;\n" % (T_FINAL, DT))
    escribir("system/functions",
             cabecera("dictionary", "system", "functions")
             + "#includeFunc scalarTransport(s, diffusivity=constant, D=0.001)\n"
               "mediaAerosol\n{\n    type volFieldValue;\n"
               "    libs (\"libfieldFunctionObjects.so\");\n"
               "    writeControl timeStep;\n    writeInterval 50;\n"
               "    writeFields false;\n    cellZone all;\n"
               "    operation volAverage;\n    fields (s);\n}\n")
    escribir("system/fvSchemes",
             cabecera("dictionary", "system", "fvSchemes")
             + "ddtSchemes { default Euler; }\n"
               "gradSchemes { default Gauss linear; }\n"
               "divSchemes { default none;\n"
               "    div(phi,U) Gauss linearUpwind grad(U);\n"
               "    div(phi,s) Gauss linearUpwind grad(s);\n"
               "    div(phi,k) Gauss upwind;\n"
               "    div(phi,epsilon) Gauss upwind;\n"
               "    div((nuEff*dev2(T(grad(U))))) Gauss linear; }\n"
               "laplacianSchemes { default Gauss linear corrected; }\n"
               "interpolationSchemes { default linear; }\n"
               "snGradSchemes { default corrected; }\n"
               "wallDist { method meshWave; }\n")
    escribir("system/fvSolution",
             cabecera("dictionary", "system", "fvSolution")
             + "solvers\n{\n"
               "    p { solver GAMG; tolerance 1e-7; relTol 0.01;"
               " smoother GaussSeidel; }\n"
               "    pFinal { $p; relTol 0; }\n"
               "    U { solver PBiCGStab; preconditioner DILU;"
               " tolerance 1e-7; relTol 0.1; }\n"
               "    UFinal { $U; relTol 0; }\n"
               "    \"(k|epsilon|s)\" { solver PBiCGStab;"
               " preconditioner DILU; tolerance 1e-7; relTol 0.1; }\n"
               "    \"(k|epsilon|s)Final\" { solver PBiCGStab;"
               " preconditioner DILU; tolerance 1e-7; relTol 0; }\n}\n"
               "PIMPLE { nOuterCorrectors 1; nCorrectors 2;"
               " nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }\n"
               "relaxationFactors { fields { p 0.9; } }\n")
    escribir("system/decomposeParDict",
             cabecera("dictionary", "system", "decomposeParDict")
             + "numberOfSubdomains 4;\nmethod scotch;\n")
    # Bocanada: nube con chorro a la derecha y leve subida (aire tibio).
    escribir("system/setFieldsDict",
             cabecera("dictionary", "system", "setFieldsDict")
             + "defaultFieldValues ( volScalarFieldValue s 0"
               " volVectorFieldValue U (0 0 0) );\nregions\n(\n"
               "    boxToCell { box (0.85 1.05 -0.01) (1.45 1.45 0.03);"
               " fieldValues ( volScalarFieldValue s 1"
               " volVectorFieldValue U (0.9 0.15 0) ); }\n"
               "    boxToCell { box (0.90 1.13 -0.01) (1.30 1.37 0.03);"
               " fieldValues ( volScalarFieldValue s 1"
               " volVectorFieldValue U (1.4 0.20 0) ); }\n);\n")
    escribir("constant/physicalProperties",
             cabecera("dictionary", "constant", "physicalProperties")
             + "viscosityModel constant;\nnu 1.5e-05;\n")
    escribir("constant/momentumTransport",
             cabecera("dictionary", "constant", "momentumTransport")
             + "simulationType RAS;\nRAS { model kEpsilon; turbulence on;"
               " viscosityModel Newtonian; }\n")

    vacio = "        type empty;"
    # Puerta cerrada: velocidad cero. Puerta abierta: salida de presión
    # (con ambas bocas fixedValue adjustPhi no puede balancear el flujo
    # inicial de la bocanada y la corrida muere en el primer paso).
    if ventilado:
        bc_puerta_u = ("        type pressureInletOutletVelocity;\n"
                       "        value uniform (%g 0 0);" % v_pue)
        bc_puerta_p = "        type fixedValue;\n        value uniform 0;"
    else:
        bc_puerta_u = "        type fixedValue;\n        value uniform (0 0 0);"
        bc_puerta_p = "        type zeroGradient;"
    escribir("0/U", campo("U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {
        "ventana": "        type fixedValue;\n        value uniform (%g 0 0);" % v_ven,
        "puerta": bc_puerta_u,
        "paredes": "        type noSlip;",
        "frenteYatras": vacio}))
    escribir("0/p", campo("p", "[0 2 -2 0 0 0 0]", "uniform 0", {
        "ventana": "        type zeroGradient;",
        "puerta": bc_puerta_p,
        "paredes": "        type zeroGradient;",
        "frenteYatras": vacio}))
    escribir("0/s", campo("s", "[]", "uniform 0", {
        "ventana": "        type fixedValue;\n        value uniform 0;",
        "puerta": "        type zeroGradient;",
        "paredes": "        type zeroGradient;",
        "frenteYatras": vacio}))
    escribir("0/k", campo("k", "[0 2 -2 0 0 0 0]", "uniform 0.001", {
        "ventana": "        type fixedValue;\n        value uniform 0.0001;",
        "puerta": "        type zeroGradient;",
        "paredes": "        type kqRWallFunction;\n        value uniform 0.001;",
        "frenteYatras": vacio}))
    escribir("0/epsilon", campo("epsilon", "[0 2 -3 0 0 0 0]", "uniform 0.001", {
        "ventana": "        type fixedValue;\n        value uniform 0.0001;",
        "puerta": "        type zeroGradient;",
        "paredes": "        type epsilonWallFunction;\n        value uniform 0.001;",
        "frenteYatras": vacio}))
    escribir("0/nut", campo("nut", "[0 2 -1 0 0 0 0]", "uniform 0", {
        "ventana": "        type calculated;\n        value uniform 0;",
        "puerta": "        type calculated;\n        value uniform 0;",
        "paredes": "        type nutkWallFunction;\n        value uniform 0;",
        "frenteYatras": vacio}))


def main():
    """Genera los casos ``cerrado`` y ``ventilado`` junto a este script."""
    base = Path(__file__).resolve().parent / "casos"
    generar_caso(base / "cerrado", ventilado=False)
    generar_caso(base / "ventilado", ventilado=True)
    print("casos generados en", base, "bloques:", len(BLOQUES))


if __name__ == "__main__":
    main()
