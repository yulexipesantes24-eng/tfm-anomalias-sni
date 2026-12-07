"""Figura explicativa: ¿cómo evolucionó la energía hidráulica y cuándo empeoró? (2004-2026)

Gráfico de líneas, porque la pregunta es de tendencia (Zacks y Tversky, 1999: las líneas comunican tendencias; las
barras, comparaciones puntuales), con el tiempo en el eje horizontal y la posición sobre una escala común como
codificación principal (Cleveland y McGill, 1984). Se representa la diferencia con lo habitual (mediana del mismo
mes en años anteriores), que elimina la estacionalidad: la referencia es siempre la línea del cero.

Uso:  python src/figura_evolucion.py data/procesado data/portal docs/figuras
Salida: fig4_evolucion_hidraulica.png (200 ppp) y .pdf (vectorial, para la memoria).
"""
import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import situacion as sit  # noqa: E402
from detectar import RACIONAMIENTOS  # noqa: E402

RAC = [("R0", "2009-11-05", "2010-01-20")] + list(RACIONAMIENTOS)

D, PORTAL, F = (pathlib.Path(a) for a in sys.argv[1:4])
TXT, TXT2, GRIS, AZUL, ROJO = "#191919", "#666666", "#ececec", "#257de0", "#dc3c3d"
MES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb",
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})

# ------------------------------------------------------------------ datos
panel = pd.read_csv(D / "panel_consolidado.csv", parse_dates=["mes"], index_col="mes")
comp = pd.read_csv(D / "composicion.csv", parse_dates=["mes"], index_col="mes")
sisdat = pd.read_csv(D / "sisdat_sni_por_tipo_gwh.csv", parse_dates=["mes"], index_col="mes")
mensual = sit.mensual_historico(panel, comp, sisdat)
CAMBIO = sit.detectar_regimenes(mensual["cuota_hidraulica"])
if CAMBIO is None:
    sys.exit("No se detecta el cambio de sistema: faltan los datos de SISDAT 2001-2016 en data/procesado "
             "(ejecute src/sisdat.py con todos los años).")
sit.CAMBIOS_REGIMEN = [sit.regimen_desde(CAMBIO)]
s = sit.senal(mensual, "cuota_hidraulica", "mensual").dropna(subset=["mediana"])
s["desvio"] = s["valor"] - s["mediana"]

# mes en curso, desde el portal (si todavía no hay informe mensual)
curso = None
t = sit.leer_capturas(PORTAL)
m = sit.ultima(t["resumen"], "mensual") if len(t["resumen"]) else pd.DataFrame()
if len(m):
    f = m.fecha_referencia.iloc[0]
    inicio = f.to_period("M").start_time
    if inicio not in s.index:
        u = sit.umbrales(mensual, "cuota_hidraulica", pd.DatetimeIndex([inicio])).iloc[0]
        curso = (inicio, sit.balance(m)["cuota_hidraulica"] * 100 - u.mediana, f.day)

s = s.asfreq("MS")          # deja huecos visibles donde no hay referencia (2017-2019)
x, y = s.index, s["desvio"].to_numpy()

# ------------------------------------------------------------------ figura
fig, ax = plt.subplots(figsize=(10, 5.6))
for n, i, f in RAC:
    ax.axvspan(pd.Timestamp(i), pd.Timestamp(f), color=GRIS, lw=0, zorder=0)
    ax.text(pd.Timestamp(i) + (pd.Timestamp(f) - pd.Timestamp(i)) / 2, 27, n,
            ha="center", va="bottom", fontsize=8.5, color=TXT2)
NUEVO = sit.regimen_desde(CAMBIO)
viejo = np.asarray(x < NUEVO)
GRIS_LINEA = "#9aa3ad"
ax.fill_between(x, y, 0, where=(np.nan_to_num(y) < 0) & ~viejo, interpolate=True, color=ROJO, alpha=0.14, lw=0, zorder=1)
ax.fill_between(x, y, 0, where=(np.nan_to_num(y) < 0) & viejo, interpolate=True, color=GRIS_LINEA, alpha=0.15, lw=0,
                zorder=1)
ax.axhline(0, color=TXT, lw=0.9, zorder=2)
ax.text(1.005, 0, "lo habitual", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=TXT)
# sistema anterior en gris (contexto) y sistema actual en azul (lo que se analiza): gris para el contexto, color para el
# mensaje
ax.plot(x[viejo], y[viejo], color=GRIS_LINEA, lw=1.3, zorder=3, solid_joinstyle="round")
ax.plot(x[~viejo], y[~viejo], color=AZUL, lw=2.0, zorder=3, solid_joinstyle="round")
if curso:
    ax.plot([s["desvio"].last_valid_index(), curso[0]], [s["desvio"].dropna().iloc[-1], curso[1]], color=AZUL, lw=1.6, ls=(0, (2, 2)), zorder=3)
    ax.scatter([curso[0]], [curso[1]], s=28, facecolor="white", edgecolor=AZUL, lw=1.6, zorder=4)
    ax.annotate(f"dic 2026\n(1-{curso[2]})", (curso[0], curso[1]), xytext=(5, 8), textcoords="offset points",
                fontsize=7, color=TXT2)


def nota(fecha, texto, x_txt, y_txt, ha="left"):
    """Rótulo de una etapa, colocado en coordenadas de datos, con una línea fina hasta el punto de la serie."""
    f = pd.Timestamp(fecha)
    ax.annotate(texto, (f, s.loc[f, "desvio"]), xytext=(pd.Timestamp(x_txt), y_txt), textcoords="data", ha=ha,
                va="center", fontsize=8, color=TXT, linespacing=1.25,
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7, shrinkA=3, shrinkB=3))


nota("2009-12-01", "R0: sequía en Paute,\nnov 2009 - ene 2010", "2010-09-01", -30)
nota("2023-09-01", "Quiebre: sep 2023,\nun mes antes de R1", "2021-09-01", 33, ha="center")
nota("2024-11-01", "Fondo: nov 2024,\n−26 puntos", "2025-03-01", -30)
nota("2026-04-01", "2026: de nuevo\nbajo lo habitual", "2025-11-01", 36, ha="center")
ax.text(pd.Timestamp("2001-03-01"), 41, "Sistema anterior: caídas frecuentes, cubiertas con térmica e importación;\n"
        "solo la de 2009 terminó en racionamiento", fontsize=7.6, color=TXT2, va="top", linespacing=1.25,
        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.9), zorder=5)
# cambio de sistema detectado en los datos y años sin referencia del nuevo sistema
ax.axvline(CAMBIO, color=TXT2, lw=0.9, ls=(0, (3, 2)), zorder=2)
cuota = mensual["cuota_hidraulica"] * 100
antes, despues = cuota[cuota.index < NUEVO].mean(), cuota[cuota.index >= NUEVO].mean()
ax.text(CAMBIO + pd.Timedelta(days=90), -16, f"Cambio de sistema ({MES[CAMBIO.month - 1]} {CAMBIO.year}, detectado\n"
        f"en los datos): entran las grandes\nhidroeléctricas y la hidráulica pasa\ndel {antes:.0f} % al {despues:.0f} % de la "
        "energía.\nCada periodo se compara consigo mismo.", ha="left", va="top", fontsize=7.2, color=TXT,
        linespacing=1.25, bbox=dict(boxstyle="square,pad=0.35", fc="#f7f7f7", ec="#dddddd", lw=0.6), zorder=5)


# eje: año en la línea inferior y meses de cada trimestre encima
ini, fin = x[0] - pd.DateOffset(days=20), (curso[0] if curso else x[-1]) + pd.DateOffset(days=20)
ax.set_xlim(ini, fin)
ax.set_xticks(pd.date_range(f"{x[0].year}-01-01", fin, freq="YS"), [])
ax.set_xticks(pd.date_range(x[0], fin, freq="MS"), minor=True)
ax.tick_params(axis="x", which="minor", length=2, color="#cccccc")
ax.tick_params(axis="x", which="major", length=6, color="#bbbbbb")
for anio in range(x[0].year, fin.year + 1):
    a0, a1 = max(pd.Timestamp(f"{anio}-01-01"), ini), min(pd.Timestamp(f"{anio}-12-31"), fin)
    ax.text(a0 + (a1 - a0) / 2, -0.035, f"{anio % 100:02d}" if anio % 5 else str(anio),
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5,
            fontweight="bold" if anio % 5 == 0 else "normal", color=TXT)
ax.set_ylim(-36, 44)
ax.set_yticks(np.arange(-30, 26, 10), [f"{v:+d}".replace("-", "−") if v else "0" for v in range(-30, 26, 10)])
ax.grid(axis="y", color="#eeeeee", lw=0.8)
ax.tick_params(axis="y", length=0)
ax.set_ylabel("puntos respecto a lo habitual", color=TXT2, fontsize=8.5)

fig.suptitle("En el sistema actual, las mayores caídas de la energía hidráulica llegaron con los\n"
             "racionamientos de 2023 y 2024; en 2026 vuelve a estar por debajo de lo habitual", x=0.07, y=0.985, ha="left", fontsize=11.5,
             color=TXT, fontweight="bold", linespacing=1.3)
fig.text(0.07, 0.835, "Cuota hidráulica de la producción del SNI: diferencia de cada mes con la mediana del mismo mes "
         "en los demás años del mismo sistema,\nen puntos porcentuales. Gris: racionamientos. Línea punteada: mes en "
         "curso. Una marca por mes; años abreviados (05 = 2005).",
         fontsize=8.3, color=TXT2, linespacing=1.35)
fig.text(0.07, 0.015, "Fuente: ARCONEL-SISDAT (2001 - mar 2017 y mar 2021); CENACE, informes mensuales (abr 2017 - "
         "oct 2026) y portal operativo (dic 2026, parcial).\nElaboración propia.", fontsize=7, color=TXT2, linespacing=1.3)
fig.subplots_adjust(left=0.07, right=0.91, top=0.76, bottom=0.14)
F.mkdir(parents=True, exist_ok=True)
fig.savefig(F / "fig4_evolucion_hidraulica.png", dpi=200)
fig.savefig(F / "fig4_evolucion_hidraulica.pdf")
print("Guardada:", F / "fig4_evolucion_hidraulica.png")
