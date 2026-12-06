"""Situación actual del SNI a partir de las capturas del portal de CENACE.

Compara el mes en curso con el mismo mes de años anteriores (abril 2017 en adelante, informes mensuales de CENACE)
y resume el estado en un semáforo. Lo usa la sección «Situación actual» del dashboard.

Reglas del semáforo (las mismas ideas que la regla simple del estudio retrospectivo, en detectar.linea_base):
  - Cuota hidráulica del mes en curso, frente al mismo mes de años anteriores:
        rojo  = por debajo del mínimo histórico de ese mes
        ámbar = por debajo del percentil 25 de ese mes
        verde = en otro caso
  - Importación sobre el total del mes en curso: simétrico (rojo por encima del máximo, ámbar por encima del p75).
  - Vigilancia diaria (vigilancia.py, p-valor conforme): gris mientras no haya 30 días de historial;
        rojo si algún p <= 0,05 en la dirección de riesgo, ámbar si p <= 0,10, verde en otro caso.

Los porcentajes del mes en curso se calculan con los días transcurridos (pestaña «mensual» del portal), por lo que
al inicio del mes son más inestables; el dashboard indica cuántos días incluyen.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import vigilancia

TABLAS = ("resumen", "centrales", "curvas", "demanda")


def leer_capturas(carpeta: Path) -> dict[str, pd.DataFrame]:
    """Une los CSV de todos los meses de data/portal en una tabla por tipo."""
    salida = {}
    for t in TABLAS:
        archivos = sorted(Path(carpeta).glob(f"*/{t}.csv"))
        df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True) if archivos else pd.DataFrame()
        if len(df):
            df["fecha_captura"] = pd.to_datetime(df["fecha_captura"], utc=True)
            df["fecha_referencia"] = pd.to_datetime(df["fecha_referencia"])
        salida[t] = df
    return salida


def ultima(df: pd.DataFrame, pestana: str) -> pd.DataFrame:
    """Filas de la captura más reciente de una pestaña."""
    d = df[df.pestana == pestana] if len(df) else df
    if not len(d):
        return d
    return d[d.fecha_captura == d.fecha_captura.max()]


def balance(resumen_pestana: pd.DataFrame) -> dict:
    """Totales y cuotas de una pestaña (hidráulica, térmica, no convencional, importación)."""
    v = resumen_pestana.set_index("variable")["valor"]
    gen = v.get("hidraulica", np.nan) + v.get("termica", np.nan) + v.get("r_no_convencional", 0.0)
    total = v.get("produccion_total", np.nan)
    return {"hidraulica": v.get("hidraulica", np.nan), "termica": v.get("termica", np.nan),
            "no_convencional": v.get("r_no_convencional", np.nan), "importacion": v.get("importacion", np.nan),
            "exportacion": v.get("exportacion", np.nan), "total": total,
            "cuota_hidraulica": v.get("hidraulica", np.nan) / gen,
            "cuota_importacion": v.get("importacion", np.nan) / total,
            "cuadra": abs(gen + v.get("importacion", 0.0) - total) <= max(2.0, 0.002 * total)}


@dataclass
class Indicador:
    nombre: str
    valor: float          # en %
    estado: str           # verde, ambar, rojo, gris
    etiqueta: str         # texto corto del estado
    detalle: str          # explicación en lenguaje llano


ETIQUETAS = {"verde": "Dentro de lo habitual", "ambar": "Por debajo de lo habitual", "rojo": "Fuera del rango histórico",
             "gris": "En calibración"}
MES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre"]


def historico_mes(panel: pd.DataFrame, variable: str, mes: int, hasta: pd.Timestamp) -> pd.Series:
    """Valores del mismo mes del año en años anteriores al mes en curso (en %)."""
    s = panel[variable]
    return s[(s.index.month == mes) & (s.index < hasta)].dropna() * 100


def semaforo_mes(panel: pd.DataFrame, valor: float, variable: str, fecha: pd.Timestamp, direccion: int,
                 nombre: str) -> Indicador:
    h = historico_mes(panel, variable, fecha.month, fecha.to_period("M").start_time)
    v = valor * 100
    if direccion < 0:
        estado = "rojo" if v < h.min() else ("ambar" if v < h.quantile(0.25) else "verde")
    else:
        estado = "rojo" if v > h.max() else ("ambar" if v > h.quantile(0.75) else "verde")
    etiqueta = ETIQUETAS[estado] if direccion < 0 or estado != "ambar" else "Por encima de lo habitual"
    mes = MES_ES[fecha.month - 1]
    detalle = (f"En {mes} de {h.index.min().year} a {h.index.max().year} estuvo entre {h.min():.1f} % y "
               f"{h.max():.1f} % (mediana {h.median():.1f} %).")
    return Indicador(nombre, v, estado, etiqueta, _coma(detalle))


def semaforo_vigilancia(carpeta: Path, alfa: float = 0.05) -> Indicador:
    d = vigilancia.serie_diaria(Path(carpeta))
    n = int(len(d.dropna(how="all"))) if len(d) else 0
    if n < vigilancia.MIN_DIAS:
        return Indicador("Vigilancia diaria", np.nan, "gris", ETIQUETAS["gris"],
                         f"Lleva {n} de {vigilancia.MIN_DIAS} días de historial. Las alertas diarias se activan "
                         f"cuando haya un mes de datos para saber qué es normal.")
    ps = {}
    for var, (desc, direccion) in vigilancia.VARIABLES.items():
        p, _, _ = vigilancia.p_conforme(d[var], direccion)
        ps[desc] = p
    pmin = np.nanmin(list(ps.values()))
    estado = "rojo" if pmin <= alfa else ("ambar" if pmin <= 2 * alfa else "verde")
    peor = min(ps, key=lambda k: ps[k] if not np.isnan(ps[k]) else 1)
    texto = {"rojo": "Alerta", "ambar": "Atención", "verde": "Sin alertas"}[estado]
    return Indicador("Vigilancia diaria", pmin * 100, estado, texto,
                     _coma(f"Valor más inusual del último día: {peor.lower()} (p = {pmin:.3f}). Un p pequeño "
                           f"significa que pocas veces se vio un cambio así en los días anteriores."))


def _coma(texto: str) -> str:
    """Decimales con coma, al estilo español (solo en números)."""
    import re
    return re.sub(r"(\d)\.(\d)", r"\1,\2", texto)


def serie_diaria_fuentes(resumen: pd.DataFrame) -> pd.DataFrame:
    """Producción de cada día completo (pestaña diaria, última captura de cada día), en GWh."""
    d = resumen[resumen.pestana == "diaria"].sort_values("fecha_captura") if len(resumen) else resumen
    if not len(d):
        return pd.DataFrame()
    w = d.pivot_table(index="fecha_referencia", columns="variable", values="valor", aggfunc="last") / 1000
    return w.sort_index()
