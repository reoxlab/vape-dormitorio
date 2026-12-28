#!/usr/bin/env python3
"""Render del vídeo Reox Lab «vape-dormitorio» (1080x1920, 30 fps, 54 s).

Serie «Aire en casa en invierno». Compone los campos OpenFOAM de
campos.npz (casos cerrado/ventilado, 120 s simulados) en un
dormitorio detallado: gancho con la bocanada a puerta y ventana
cerradas, mecanismo de la ventilación cruzada, contraste apilado con
la misma escala de aerosol, gráfica en vivo del % que queda,
fragmento de código, veredicto con la leyenda «Comenta VAPE…» y la
tarjeta oficial exacta los últimos 3.0 s. Las trazadoras se advectan
con el campo de velocidad simulado. Uso: render.py <dir-build> <salida.mp4>
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS, DUR = 1080, 1920, 30, 54.0
FONDO = (18, 13, 16)
VINO = (92, 24, 40)
DORADO = (212, 164, 55)
CREMA = (245, 238, 226)
GRIS = (178, 170, 162)
TEAL = (64, 196, 190)
ROJO = (232, 92, 76)
FUENTE = "/home/rixuko/.fonts/Montserrat-Variable.ttf"
FUENTE_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
# Corte simulado: 4.5 x 2.6 m, rejilla de 0.025 m.
ANCHO_M, ALTO_M, DX = 4.5, 2.6, 0.025


def fuente(tam, peso="Bold"):
    """Devuelve la fuente Montserrat del tamaño y peso pedidos."""
    f = ImageFont.truetype(FUENTE, tam)
    try:
        f.set_variation_by_name(peso)
    except Exception:
        pass
    return f


def texto(d, xy, s, tam, color=CREMA, peso="Bold", ancla="la", espaciado=6):
    """Dibuja texto con interlineado fijo y devuelve la y siguiente."""
    f = fuente(tam, peso)
    d.multiline_text(xy, s, font=f, fill=color, anchor=ancla, spacing=espaciado,
                     align="center" if ancla[0] == "m" else "left")
    caja = d.multiline_textbbox(xy, s, font=f, anchor=ancla, spacing=espaciado)
    return caja[3]


def lut_aerosol():
    """Tabla de color del aerosol: azul noche a crema, luminancia creciente.

    Misma escala en ambos casos: s=0 transparente, s=1 la bocanada
    densa. La luminancia crece con la concentración para leerse sin
    depender solo del tono.
    """
    paradas = [(0.0, (24, 30, 80)), (0.25, (36, 110, 150)),
               (0.5, (64, 196, 190)), (0.75, (240, 200, 90)),
               (1.0, (252, 240, 200))]
    lut = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        v = i / 255.0
        for (v0, c0), (v1, c1) in zip(paradas, paradas[1:]):
            if v0 <= v <= v1:
                f = (v - v0) / (v1 - v0)
                lut[i, :3] = [c0[k] + f * (c1[k] - c0[k]) for k in range(3)]
                break
        lut[i, 3] = int(235 * min(1.0, v * 2.4))
    lut[0, 3] = 0
    return lut


LUT = lut_aerosol()


class Datos:
    """Campos simulados e historias de ambos casos, con interpolación."""

    def __init__(self, base):
        """Carga campos.npz y numeros.json desde ``base``."""
        d = np.load(Path(base) / "campos.npz")
        self.datos = {k: d[k] for k in d.files}
        self.numeros = json.loads((Path(base) / "numeros.json").read_text())

    def campo(self, caso, t):
        """Devuelve (aerosol, Ux, Uy) interpolados en el tiempo t (s)."""
        pos = float(np.clip(t / 2.0, 0, 59.999))
        i, f = int(pos), pos - int(pos)
        salida = []
        for nombre in ("s", "Ux", "Uy"):
            arr = self.datos["%s_%s" % (caso, nombre)].astype(np.float32)
            salida.append(arr[i] * (1 - f) + arr[i + 1] * f)
        return salida

    def historia(self, caso):
        """Devuelve la historia (t, queda %, almohada, techo, vmax)."""
        return self.datos["%s_historia" % caso].astype(np.float64)

    def queda(self, caso, t):
        """Devuelve el % de aerosol que queda en el cuarto al tiempo t."""
        h = self.historia(caso)
        return float(np.interp(t, h[:, 0], h[:, 1]))


def trayectorias(datos, caso, n=190, semilla=11):
    """Advecta partículas trazadoras con la velocidad simulada.

    Siembra el 65 % en la bocanada y el resto en el cuarto; integra
    con pasos de 0.25 s hasta 120 s y guarda posiciones cada 1 s. La
    que sale por la puerta reaparece por la ventana (aire limpio).
    Devuelve un array (121, n, 2) en metros.
    """
    rng = np.random.default_rng(semilla)
    pos = np.empty((n, 2))
    n_nube = int(n * 0.65)
    pos[:n_nube, 0] = rng.uniform(0.87, 1.43, n_nube)
    pos[:n_nube, 1] = rng.uniform(1.07, 1.43, n_nube)
    pos[n_nube:, 0] = rng.uniform(0.15, 4.35, n - n_nube)
    pos[n_nube:, 1] = rng.uniform(0.15, 2.45, n - n_nube)
    salida = np.zeros((121, n, 2))
    salida[0] = pos
    for paso in range(1, 121 * 4):
        t = paso * 0.25
        _, ux, uy = datos.campo(caso, t)
        ix = np.clip((pos[:, 0] / DX).astype(int), 0, 179)
        iy = np.clip((pos[:, 1] / DX).astype(int), 0, 103)
        vx = np.nan_to_num(ux[iy, ix])
        vy = np.nan_to_num(uy[iy, ix])
        pos = pos + np.column_stack([vx, vy]) * 0.25
        salio = pos[:, 0] > 4.47
        if salio.any():
            pos[salio, 0] = rng.uniform(0.03, 0.10, salio.sum())
            pos[salio, 1] = rng.uniform(1.50, 2.25, salio.sum())
        pos[:, 0] = np.clip(pos[:, 0], 0.03, 4.47)
        pos[:, 1] = np.clip(pos[:, 1], 0.03, 2.57)
        en_cama = (pos[:, 0] > 0.23) & (pos[:, 0] < 2.27) & (pos[:, 1] < 0.57)
        pos[en_cama, 1] = 0.58
        en_armario = (pos[:, 0] > 3.58) & (pos[:, 0] < 4.12) & (pos[:, 1] < 2.07)
        pos[en_armario, 0] = 3.57
        if paso % 4 == 0:
            salida[paso // 4] = pos
    return salida


class Escena:
    """Dormitorio compuesto a un tamaño dado, capas estáticas cacheadas."""

    def __init__(self, ancho):
        """Prepara fondo y frente del dormitorio al ancho pedido."""
        self.ancho = ancho
        self.alto = int(round(ancho * ALTO_M / ANCHO_M))
        self.fondo = self._capa_fondo()
        self.frente = self._capa_frente()

    def X(self, m):
        """Convierte metros horizontales del corte a píxeles."""
        return m / ANCHO_M * self.ancho

    def Y(self, m):
        """Convierte metros verticales (desde el suelo) a píxeles."""
        return self.alto - m / ALTO_M * self.alto

    def _capa_fondo(self):
        """Dibuja pared, ventana con nieve, puerta, suelo y decoración."""
        img = Image.new("RGB", (self.ancho, self.alto), (66, 52, 62))
        d = ImageDraw.Draw(img, "RGBA")
        X, Y = self.X, self.Y
        # Pared con leve degradado y zócalo.
        for fila in range(self.alto):
            f = fila / self.alto
            tono = tuple(int(a + f * (b - a)) for a, b in
                         zip((84, 64, 74), (58, 44, 54)))
            d.line([0, fila, self.ancho, fila], fill=tono)
        d.rectangle([0, Y(0.12), self.ancho, Y(0.0)], fill=(44, 34, 40))
        # Suelo de madera con lamas.
        d.rectangle([0, Y(0.02), self.ancho, self.alto], fill=(96, 68, 48))
        for i in range(16):
            d.line([X(i * 0.3), Y(0.02), X(i * 0.3) - 14, self.alto],
                   fill=(76, 52, 36), width=2)
        # Alfombra bajo la cama y el escritorio.
        d.rounded_rectangle([X(0.35), Y(0.055), X(3.45), Y(0.005)], 10,
                            fill=(110, 40, 54))
        d.rounded_rectangle([X(0.45), Y(0.045), X(3.35), Y(0.012)], 8,
                            outline=DORADO + (170,), width=2)
        # Ventana izquierda (y=1.45-2.30 en el corte): noche y nieve.
        d.rectangle([0, Y(2.34), X(0.34), Y(1.41)], fill=(30, 38, 66))
        rng = np.random.default_rng(5)
        for _ in range(46):
            sx, sy = rng.uniform(2, X(0.32)), rng.uniform(Y(2.32), Y(1.44))
            d.ellipse([sx, sy, sx + 3, sy + 3], fill=(235, 242, 250, 210))
        d.ellipse([X(0.20), Y(2.28), X(0.30), Y(2.13)], fill=(240, 238, 220))
        d.rectangle([0, Y(2.34), X(0.34), Y(1.41)], outline=(210, 200, 190),
                    width=5)
        d.line([X(0.17), Y(2.34), X(0.17), Y(1.41)], fill=(210, 200, 190), width=4)
        d.line([0, Y(1.875), X(0.34), Y(1.875)], fill=(210, 200, 190), width=4)
        # Cortina recogida a un lado de la ventana.
        d.polygon([(X(0.34), Y(2.40)), (X(0.52), Y(2.40)), (X(0.44), Y(1.30)),
                   (X(0.34), Y(1.30))], fill=(122, 36, 54))
        d.line([0, Y(2.42), X(0.58), Y(2.42)], fill=DORADO, width=4)
        # Radiador bajo la ventana.
        for i in range(6):
            rx = X(0.05 + i * 0.055)
            d.rounded_rectangle([rx, Y(0.78), rx + X(0.038), Y(0.18)], 5,
                                fill=(215, 208, 198), outline=(150, 142, 132),
                                width=2)
        # Cuadro sobre la cama y reloj.
        d.rounded_rectangle([X(1.15), Y(2.32), X(2.05), Y(1.82)], 8,
                            fill=(40, 52, 72), outline=DORADO, width=4)
        d.ellipse([X(1.68), Y(2.22), X(1.88), Y(2.02)], fill=(245, 230, 190))
        d.polygon([(X(1.18), Y(1.85)), (X(1.55), Y(2.12)), (X(1.85), Y(1.85))],
                  fill=(52, 70, 84))
        d.ellipse([X(2.55), Y(2.38), X(2.85), Y(2.08)], fill=(240, 236, 226),
                  outline=DORADO, width=4)
        d.line([X(2.70), Y(2.23), X(2.70), Y(2.33)], fill=(40, 36, 40), width=4)
        d.line([X(2.70), Y(2.23), X(2.79), Y(2.18)], fill=(40, 36, 40), width=4)
        # Lámpara de techo.
        d.line([X(2.25), 0, X(2.25), Y(2.42)], fill=(200, 190, 175), width=4)
        d.polygon([(X(2.02), Y(2.42)), (X(2.48), Y(2.42)), (X(2.38), Y(2.28)),
                   (X(2.12), Y(2.28))], fill=(240, 214, 150))
        # Puerta derecha (y=0-2.05 en el corte).
        d.rectangle([X(4.22), Y(2.08), self.ancho, Y(0.0)], fill=(128, 92, 62))
        d.rectangle([X(4.30), Y(1.92), X(4.44), Y(1.15)], outline=(98, 68, 44),
                    width=3)
        d.rectangle([X(4.30), Y(0.95), X(4.44), Y(0.18)], outline=(98, 68, 44),
                    width=3)
        d.ellipse([X(4.24), Y(1.06), X(4.30), Y(0.98)], fill=DORADO)
        return img

    def _capa_frente(self):
        """Dibuja cama con dos personas, armario, escritorio y mesita.

        La persona de la izquierda está sentada con el vape en la mano
        (boca en x=0.85, y=1.25 m); la de al lado duerme con la cabeza
        en la almohada derecha (x=1.85 m). Cama y armario coinciden con
        los sólidos del corte simulado.
        """
        img = Image.new("RGBA", (self.ancho, self.alto), (0, 0, 0, 0))
        d = ImageDraw.Draw(img, "RGBA")
        X, Y = self.X, self.Y
        piel = (232, 184, 150, 255)
        # Armario (sólido x=3.60-4.10, y=0-2.05).
        d.rectangle([X(3.60), Y(2.05), X(4.10), Y(0.0)], fill=(104, 74, 52, 255),
                    outline=(76, 52, 36, 255), width=4)
        d.line([X(3.85), Y(2.05), X(3.85), Y(0.0)], fill=(76, 52, 36, 255), width=3)
        for hx in (3.80, 3.90):
            d.line([X(hx), Y(1.15), X(hx), Y(0.92)], fill=DORADO + (255,), width=5)
        d.rectangle([X(3.66), Y(2.18), X(3.96), Y(2.06)], fill=(70, 96, 120, 255))
        # Escritorio con portátil y lámpara (x=2.55-3.50).
        d.rectangle([X(2.55), Y(0.76), X(3.50), Y(0.72)], fill=(120, 86, 58, 255))
        for lx in (2.60, 3.42):
            d.rectangle([X(lx), Y(0.72), X(lx + 0.05), Y(0.0)],
                        fill=(96, 68, 44, 255))
        d.rectangle([X(2.86), Y(1.10), X(3.26), Y(0.78)], fill=(36, 40, 52, 255),
                    outline=(150, 160, 175, 255), width=3)
        d.rectangle([X(2.92), Y(1.04), X(3.20), Y(0.84)], fill=(110, 190, 220, 255))
        d.rectangle([X(2.82), Y(0.78), X(3.30), Y(0.745)], fill=(60, 64, 76, 255))
        d.line([X(3.40), Y(0.76), X(3.34), Y(1.12)], fill=DORADO + (255,), width=5)
        d.polygon([(X(3.22), Y(1.12)), (X(3.46), Y(1.12)), (X(3.40), Y(0.98)),
                   (X(3.28), Y(0.98))], fill=(240, 214, 150, 255))
        # Silla del escritorio.
        d.rectangle([X(2.92), Y(0.92), X(3.00), Y(0.48)], fill=(70, 60, 80, 255))
        d.rectangle([X(2.92), Y(0.50), X(3.30), Y(0.45)], fill=(70, 60, 80, 255))
        d.line([X(3.12), Y(0.45), X(3.12), Y(0.06)], fill=(50, 44, 58, 255), width=6)
        # Mesita de noche con vaso de agua (x=0.02-0.24).
        d.rectangle([X(0.02), Y(0.52), X(0.24), Y(0.0)], fill=(110, 78, 54, 255),
                    outline=(80, 56, 38, 255), width=3)
        d.ellipse([X(0.10), Y(0.34), X(0.16), Y(0.29)], fill=DORADO + (255,))
        d.rectangle([X(0.15), Y(0.64), X(0.21), Y(0.52)], fill=(180, 220, 235, 200),
                    outline=(220, 240, 250, 255), width=2)
        # Cama (sólido x=0.25-2.25, y=0-0.55): cabecero, base y colchón.
        d.rounded_rectangle([X(0.25), Y(1.18), X(0.42), Y(0.0)], 10,
                            fill=(96, 64, 44, 255))
        d.rectangle([X(0.25), Y(0.42), X(2.25), Y(0.0)], fill=(84, 56, 40, 255))
        d.rounded_rectangle([X(0.38), Y(0.58), X(2.25), Y(0.40)], 10,
                            fill=(238, 232, 222, 255))
        # Almohadas.
        d.rounded_rectangle([X(0.44), Y(0.82), X(1.02), Y(0.56)], 16,
                            fill=(248, 244, 236, 255), outline=(205, 196, 182, 255),
                            width=3)
        d.rounded_rectangle([X(1.48), Y(0.82), X(2.12), Y(0.56)], 16,
                            fill=(248, 244, 236, 255), outline=(205, 196, 182, 255),
                            width=3)
        # Edredón con franja dorada.
        d.rounded_rectangle([X(0.40), Y(0.60), X(2.27), Y(0.16)], 14,
                            fill=(122, 36, 54, 255))
        d.rectangle([X(0.40), Y(0.60), X(2.27), Y(0.52)], fill=(150, 52, 70, 255))
        d.line([X(0.40), Y(0.30), X(2.27), Y(0.30)], fill=DORADO + (220,), width=4)
        # Persona que duerme al lado: cabeza en la almohada derecha.
        d.ellipse([X(1.66), Y(0.96), X(2.00), Y(0.64)], fill=piel)
        d.pieslice([X(1.66), Y(0.96), X(2.00), Y(0.64)], 90, 290,
                   fill=(58, 40, 34, 255))
        d.arc([X(1.84), Y(0.86), X(1.97), Y(0.74)], 20, 160,
              fill=(90, 60, 48, 255), width=3)
        # Persona sentada con el vape: torso, cabeza y brazo.
        d.rounded_rectangle([X(0.48), Y(1.16), X(0.80), Y(0.52)], 22,
                            fill=(52, 92, 120, 255))
        d.ellipse([X(0.52), Y(1.52), X(0.86), Y(1.16)], fill=piel)
        d.pieslice([X(0.52), Y(1.52), X(0.86), Y(1.16)], 160, 360,
                   fill=(40, 30, 28, 255))
        d.ellipse([X(0.76), Y(1.36), X(0.805), Y(1.315)], fill=(40, 32, 30, 255))
        # Brazo hacia la boca con el dispositivo.
        d.line([X(0.72), Y(1.02), X(0.90), Y(0.88)], fill=(52, 92, 120, 255),
               width=int(X(0.09)))
        d.line([X(0.90), Y(0.88), X(0.84), Y(1.16)], fill=piel, width=int(X(0.07)))
        d.rounded_rectangle([X(0.80), Y(1.30), X(0.875), Y(1.08)], 6,
                            fill=(30, 32, 40, 255), outline=TEAL + (255,), width=3)
        d.ellipse([X(0.822), Y(1.16), X(0.852), Y(1.115)], fill=TEAL + (255,))
        return img

    def componer(self, aerosol, particulas, ventilado, t_video):
        """Compone un fotograma del dormitorio con aerosol y trazadoras.

        Parámetros: campo de aerosol, (posiciones, previas) en metros,
        si hay ventilación (flechas ventana->puerta) y tiempo de vídeo.
        """
        img = self.fondo.copy()
        rejilla = np.nan_to_num(aerosol, nan=0.0)
        indices = np.clip(np.power(np.clip(rejilla, 0, 1), 0.38) * 255, 0, 255) \
            .astype(np.uint8)[::-1]
        capa = Image.fromarray(LUT[indices], "RGBA").resize(
            (self.ancho, self.alto), Image.BICUBIC)
        capa = capa.filter(ImageFilter.GaussianBlur(2))
        img.paste(Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB"),
                  (0, 0))
        img.paste(self.frente, (0, 0), self.frente)
        d = ImageDraw.Draw(img, "RGBA")
        # Flechas de la ventilación cruzada: ventana -> puerta.
        if ventilado:
            pulso = (t_video * 0.55) % 1.0
            for fila_y, desfase in [(1.95, 0.0), (1.65, 0.33), (1.10, 0.66)]:
                for k in range(3):
                    f = (pulso + desfase + k / 3.0) % 1.0
                    ax = self.X(0.15 + f * 4.05)
                    ay = self.Y(fila_y - f * 0.55)
                    largo = self.X(0.30)
                    d.line([ax, ay, ax + largo, ay + largo * 0.10],
                           fill=TEAL + (215,), width=max(3, self.ancho // 180))
                    d.polygon([(ax + largo, ay + largo * 0.10 - 9),
                               (ax + largo, ay + largo * 0.10 + 9),
                               (ax + largo + 18, ay + largo * 0.10)],
                              fill=TEAL + (235,))
        # Trazadoras con estela.
        if particulas is not None:
            pos, prev = particulas
            for (x, y), (px, py) in zip(pos, prev):
                x1, y1 = self.X(x), self.Y(y)
                x0 = self.X(x - (x - px) * 0.22)
                y0 = self.Y(y - (y - py) * 0.22)
                d.line([x0, y0, x1, y1], fill=(255, 244, 200, 140), width=2)
                d.ellipse([x1 - 2.2, y1 - 2.2, x1 + 2.2, y1 + 2.2],
                          fill=(255, 250, 225, 230))
        return img


def fondo_general():
    """Crea el fondo carbón-vino del vídeo con motas doradas."""
    y = np.linspace(0, 1, H)[:, None, None]
    base = (np.array(FONDO) * (1 - y) + np.array((38, 18, 26)) * y)
    img = Image.fromarray(np.repeat(base, W, axis=1).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img, "RGBA")
    for i in range(26):
        x = (i * 173) % W
        yy = (i * 389) % H
        d.ellipse([x, yy, x + 5, yy + 5], fill=DORADO + (36,))
    return img


class Render:
    """Compone los actos del vídeo fotograma a fotograma."""

    def __init__(self, base):
        """Carga datos, logo, tarjeta y precalcula las trazadoras."""
        self.base = Path(base)
        self.datos = Datos(base)
        self.fondo = fondo_general()
        self.logo = Image.open(self.base / "logo-v2.png").convert("RGB")
        self.tarjeta = Image.open(
            self.base / "tarjeta-suscripcion-oficial.png").convert("RGB")
        self.escena = Escena(984)
        self.trazas = {caso: trayectorias(self.datos, caso)
                       for caso in ("cerrado", "ventilado")}

    def particulas(self, caso, t):
        """Devuelve posiciones y estelas de trazadoras al tiempo t."""
        traza = self.trazas[caso]
        i = int(np.clip(round(t), 0, 120))
        j = int(np.clip(i - 1, 0, 120))
        return traza[i], traza[j]

    def cabecera(self, img, titulo, subtitulo=None):
        """Dibuja logo v2, marca, crédito OpenFOAM y título del acto."""
        d = ImageDraw.Draw(img, "RGBA")
        logo = self.logo.resize((104, 104), Image.LANCZOS)
        mascara = Image.new("L", (104, 104), 0)
        ImageDraw.Draw(mascara).rounded_rectangle([0, 0, 104, 104], 22, fill=255)
        img.paste(logo, (44, 40), mascara)
        d.rounded_rectangle([44, 40, 148, 144], 22, outline=DORADO, width=3)
        texto(d, (172, 48), "REOX LAB", 46, CREMA, "ExtraBold")
        texto(d, (172, 104), "Aire en casa en invierno", 30, GRIS, "SemiBold")
        d.rounded_rectangle([640, 52, 1036, 118], 33, fill=(30, 24, 30, 235),
                            outline=DORADO, width=2)
        texto(d, (838, 66), "Modelado con OpenFOAM", 29, DORADO, "Bold", ancla="ma")
        texto(d, (540, 1852), "Serie: Aire en casa en invierno · Reox Lab",
              27, (130, 120, 118), "SemiBold", ancla="ma")
        y = texto(d, (540, 168), titulo, 56, CREMA, "ExtraBold", ancla="ma")
        if subtitulo:
            texto(d, (540, y + 8), subtitulo, 33, GRIS, "SemiBold", ancla="ma")
        return img

    def pegar_escena(self, img, xy, caso, t_sim, t_video, etiqueta, color):
        """Pega el dormitorio de un caso con marco y etiqueta."""
        aerosol, _, _ = self.datos.campo(caso, t_sim)
        foto = self.escena.componer(aerosol, self.particulas(caso, t_sim),
                                    caso == "ventilado", t_video)
        img.paste(foto, xy)
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle([xy[0] - 3, xy[1] - 3,
                             xy[0] + self.escena.ancho + 3,
                             xy[1] + self.escena.alto + 3],
                            14, outline=DORADO, width=4)
        d.rounded_rectangle([xy[0] + 18, xy[1] + 16, xy[0] + 58 + len(etiqueta) * 21, xy[1] + 76],
                            14, fill=(18, 13, 16, 220))
        texto(d, (xy[0] + 38, xy[1] + 28), etiqueta, 34, color, "ExtraBold")
        return img

    def medidor(self, img, xy, ancho, caso, t_sim, etiqueta):
        """Dibuja la barra del % de aerosol que queda en un caso."""
        d = ImageDraw.Draw(img, "RGBA")
        queda = min(self.datos.queda(caso, t_sim), 100.0)
        color = TEAL if caso == "ventilado" else ROJO
        texto(d, (xy[0], xy[1]), etiqueta, 32, CREMA, "ExtraBold")
        texto(d, (xy[0] + ancho, xy[1] - 6), "%.0f %%" % queda, 44, color,
              "ExtraBold", ancla="ra")
        d.rounded_rectangle([xy[0], xy[1] + 52, xy[0] + ancho, xy[1] + 84], 16,
                            fill=(52, 44, 50))
        d.rounded_rectangle([xy[0], xy[1] + 52,
                             xy[0] + ancho * queda / 100.0, xy[1] + 84], 16,
                            fill=color)

    def grafica(self, img, caja, t_sim):
        """Dibuja la gráfica en vivo del % que queda (ambos casos)."""
        x0, y0, x1, y1 = caja
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle(caja, 18, fill=(26, 20, 26, 240), outline=(90, 74, 80),
                            width=2)
        texto(d, (x0 + 26, y0 + 14), "Aerosol que queda en el dormitorio", 31,
              CREMA, "ExtraBold")
        gx0, gy0, gx1, gy1 = x0 + 86, y0 + 72, x1 - 30, y1 - 52
        for pct in (0, 50, 100):
            yy = gy1 - pct / 100.0 * (gy1 - gy0)
            d.line([gx0, yy, gx1, yy], fill=(80, 68, 76), width=1)
            texto(d, (gx0 - 12, yy - 15), "%d %%" % pct, 24, GRIS, "SemiBold",
                  ancla="ra")
        for t in (0, 30, 60, 90, 120):
            xx = gx0 + t / 120.0 * (gx1 - gx0)
            texto(d, (xx, gy1 + 8), "%d s" % t, 24, GRIS, "SemiBold", ancla="ma")
        for caso, color, nombre in (("cerrado", ROJO, "cerrado"),
                                    ("ventilado", TEAL, "ventilado")):
            puntos = []
            for t in np.linspace(0, 120, 121):
                xx = gx0 + t / 120.0 * (gx1 - gx0)
                yy = gy1 - min(self.datos.queda(caso, t), 100.0) / 100.0 \
                    * (gy1 - gy0)
                puntos.append((xx, yy))
            d.line(puntos, fill=color + (110,), width=3)
            vivos = [p for p, t in zip(puntos, np.linspace(0, 120, 121))
                     if t <= t_sim]
            if len(vivos) > 1:
                d.line(vivos, fill=color, width=6)
            if vivos:
                px, py = vivos[-1]
                d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=color,
                          outline=CREMA, width=3)
        texto(d, (gx1 - 170, gy0 + 16), "cerrado", 27, ROJO, "ExtraBold")
        texto(d, (gx1 - 190, gy1 - 92), "ventilado", 27, TEAL, "ExtraBold")

    def acto_gancho(self, t_video):
        """Acto 1 (0-7 s): la bocanada con todo cerrado."""
        img = self.fondo.copy()
        self.cabecera(img, "Vapeas en la cama…\n¿y el cuarto?",
                      "La nube se va en segundos. ¿El aerosol también?")
        t_sim = t_video / 7.0 * 22.0
        self.pegar_escena(img, (48, 420), "cerrado", t_sim, t_video,
                          "VENTANA Y PUERTA CERRADAS", ROJO)
        self.medidor(img, (48, 1030), 984, "cerrado", t_sim,
                     "Aerosol en el dormitorio")
        d = ImageDraw.Draw(img, "RGBA")
        texto(d, (540, 1160),
              "Sin ventilación, la bocanada cruza la cama\ny se reparte por todo el cuarto.",
              38, CREMA, "SemiBold", ancla="ma")
        texto(d, (540, 1330), "t = %.0f s tras la bocanada" % t_sim, 32, GRIS,
              "SemiBold", ancla="ma")
        self.grafica(img, (48, 1420, 1032, 1760), t_sim)
        return img

    def acto_mecanismo(self, t_video):
        """Acto 2 (7-15 s): ventilación cruzada ventana -> puerta."""
        img = self.fondo.copy()
        self.cabecera(img, "El mecanismo: que el aire\ncruce el cuarto",
                      "Ventana abierta: brisa de 0.35 m/s hacia la puerta")
        t_sim = (t_video - 7) / 8.0 * 30.0
        self.pegar_escena(img, (48, 420), "ventilado", t_sim, t_video,
                          "VENTILACIÓN CRUZADA", TEAL)
        self.medidor(img, (48, 1030), 984, "ventilado", t_sim,
                     "Aerosol en el dormitorio")
        d = ImageDraw.Draw(img, "RGBA")
        texto(d, (540, 1160),
              "El aire limpio entra por la ventana,\narrastra la nube y sale por la puerta.",
              38, CREMA, "SemiBold", ancla="ma")
        texto(d, (540, 1330), "t = %.0f s tras la bocanada" % t_sim, 32, GRIS,
              "SemiBold", ancla="ma")
        self.grafica(img, (48, 1420, 1032, 1760), t_sim)
        return img

    def acto_contraste(self, t_video):
        """Acto 3 (15-37 s): cerrado contra ventilado, misma escala."""
        img = self.fondo.copy()
        self.cabecera(img, "Misma bocanada, misma escala",
                      "120 s de simulación en cada dormitorio")
        t_sim = (t_video - 15) / 22.0 * 120.0
        self.pegar_escena(img, (48, 392), "cerrado", t_sim, t_video,
                          "CERRADO", ROJO)
        self.medidor(img, (48, 992), 984, "cerrado", t_sim, "Queda")
        self.pegar_escena(img, (48, 1122), "ventilado", t_sim, t_video,
                          "VENTILADO · queda %.0f %%"
                          % min(self.datos.queda("ventilado", t_sim), 100.0),
                          TEAL)
        d = ImageDraw.Draw(img, "RGBA")
        texto(d, (540, 1712), "t = %.0f s tras la bocanada" % t_sim, 40, DORADO,
              "ExtraBold", ancla="ma")
        texto(d, (540, 1772),
              "Crema = nube densa · transparente = aire limpio",
              30, GRIS, "SemiBold", ancla="ma")
        return img

    def acto_codigo(self, t_video):
        """Acto 4 (37-43 s): fragmento de código y cifras medidas."""
        img = self.fondo.copy()
        self.cabecera(img, "Así se simuló",
                      "OpenFOAM 2D · 15 320 celdas · escalar pasivo")
        self.pegar_escena(img, (48, 392), "cerrado", 120.0, t_video,
                          "CERRADO a los 120 s", ROJO)
        self.pegar_escena(img, (48, 992), "ventilado", 120.0, t_video,
                          "VENTILADO a los 120 s", TEAL)
        d = ImageDraw.Draw(img, "RGBA")
        num = self.datos.numeros
        d.rounded_rectangle([48, 1586, 1032, 1726], 18, fill=(26, 20, 26, 245),
                            outline=DORADO, width=2)
        texto(d, (540, 1602),
              "A los 120 s queda el %.0f %% cerrado\ncontra el %.0f %% ventilado"
              % (min(num["cerrado"]["queda_pct"]["120"], 100.0),
                 num["ventilado"]["queda_pct"]["120"]),
              36, CREMA, "ExtraBold", ancla="ma")
        d.rounded_rectangle([48, 1752, 1032, 1836], 14, fill=(14, 16, 22, 255),
                            outline=(90, 100, 120), width=2)
        f = ImageFont.truetype(FUENTE_MONO, 27)
        d.multiline_text((84, 1766),
                         "#includeFunc scalarTransport(s, D=0.001)\n"
                         "ventana U=(0.35 0 0)  puerta: salida de presión",
                         font=f, fill=(170, 230, 200), spacing=10)
        return img

    def acto_veredicto(self, t_video):
        """Acto 5 (43-51 s): veredicto y leyenda de palabra clave."""
        img = self.fondo.copy()
        num = self.datos.numeros
        self.cabecera(img, "Veredicto",
                      "La nube se va; el aerosol se queda")
        self.pegar_escena(img, (48, 392), "cerrado", 120.0, t_video,
                          "CERRADO a los 120 s", ROJO)
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle([48, 992, 1032, 1230], 20, fill=VINO + (245,),
                            outline=DORADO, width=3)
        texto(d, (540, 1020),
              "Cerrado: a los 2 min queda el %.0f %%\n"
              "de la bocanada flotando en el cuarto.\n"
              "Ventilado: solo el %.0f %%."
              % (min(num["cerrado"]["queda_pct"]["120"], 100.0),
                 num["ventilado"]["queda_pct"]["120"]),
              38, CREMA, "ExtraBold", ancla="ma")
        texto(d, (540, 1280),
              "Abre la ventana unos minutos,\no vapea fuera del dormitorio.",
              38, CREMA, "SemiBold", ancla="ma")
        d.rounded_rectangle([48, 1440, 1032, 1560], 18, fill=(26, 20, 26, 250),
                            outline=DORADO, width=2)
        texto(d, (540, 1462),
              "Comenta VAPE y te compartimos la\n"
              "simulación y su código público en GitHub",
              34, DORADO, "ExtraBold", ancla="ma")
        self.grafica(img, (48, 1600, 1032, 1830), 120.0)
        return img

    def fotograma(self, t_video):
        """Devuelve el fotograma del vídeo en el tiempo t_video."""
        if t_video >= 51.0:
            return self.tarjeta.copy()
        actos = [(7.0, self.acto_gancho), (15.0, self.acto_mecanismo),
                 (37.0, self.acto_contraste), (43.0, self.acto_codigo),
                 (51.0, self.acto_veredicto)]
        for fin, acto in actos:
            if t_video < fin:
                img = acto(t_video)
                inicio = {7.0: 0.0, 15.0: 7.0, 37.0: 15.0,
                          43.0: 37.0, 51.0: 43.0}[fin]
                if inicio > 0 and t_video - inicio < 0.35:
                    previo = {7.0: self.acto_gancho, 15.0: self.acto_mecanismo,
                              37.0: self.acto_contraste,
                              43.0: self.acto_codigo}[inicio](inicio - 0.001)
                    img = Image.blend(previo, img, (t_video - inicio) / 0.35)
                return img
        return self.tarjeta.copy()


def main():
    """Renderiza el vídeo completo y lo codifica con ffmpeg (sin audio)."""
    base, salida = Path(sys.argv[1]), sys.argv[2]
    render = Render(base)
    proceso = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
         "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-preset", "medium", salida],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for n in range(int(DUR * FPS)):
        proceso.stdin.write(render.fotograma(n / FPS).tobytes())
        if n % 150 == 0:
            print("fotograma", n, flush=True)
    proceso.stdin.close()
    proceso.wait()
    print("listo", salida)


if __name__ == "__main__":
    main()
