# Vape en el dormitorio: la nube se va, ¿el cuarto queda limpio?

Serie «Aire en casa en invierno» — Reox Lab. Ciencia y tecnología sin humo.

Una bocanada en un dormitorio de 4.5 × 2.6 m (corte 2D), simulada con
OpenFOAM: ventana y puerta cerradas contra ventilación cruzada con brisa
de 0.35 m/s de la ventana a la puerta. El aerosol es un escalar pasivo.

## Cifras medidas (% del aerosol que queda en el cuarto)

| t | Cerrado | Ventilado |
|---|---|---|
| 30 s | ~100 % | 49.4 % |
| 60 s | ~100 % | 28.3 % |
| 90 s | ~100 % | 22.9 % |
| 120 s | ~100 % | 19.7 % |

La nube visible desaparece en segundos; el aerosol no. Abre la ventana unos
minutos, o vapea fuera del dormitorio.

## Archivos

- `generar_casos.py` — genera los casos OpenFOAM (cerrado y ventilado).
- `aplicar_bocanada.py` — escribe la nube inicial del aerosol.
- `extraer_campos.py` — extrae campos y mediciones.
- `render.py` — renderiza el vídeo 1080×1920, 30 fps.
- `numeros.json` — cifras medidas de la simulación.

Modelado con OpenFOAM.
