"""Vigilancia diaria (versión inicial) sobre las capturas del portal de CENACE.

Toma la pestaña 'Información operativa diaria' (el día completo anterior), construye una serie diaria y calcula,
para el último día, un p-valor conforme: qué fracción de los errores pasados fue al menos tan extrema como el de hoy.
Si el p-valor es menor que alfa en la dirección de riesgo, escribe una alerta (y, en GitHub Actions, abre un issue).

Esta primera versión usa como predicción la mediana de los 14 días anteriores. Se sustituirá por el núcleo de
pronóstico + calibración conforme del TFM cuando haya historial suficiente.

Uso:  python src/vigilancia.py data/portal [--alfa 0.05] [--salida alerta.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# variable -> (descripción, dirección de riesgo: +1 aumento, -1 descenso)
VARIABLES = {
    "cuota_hidraulica": ("Cuota hidráulica de la producción", -1),
    "cuota_termica": ("Cuota térmica de la producción", +1),
    "importacion_mwh": ("Importación de electricidad (MWh)", +1),
}
MIN_DIAS = 30        # historial mínimo para emitir alertas
VENTANA_PRED = 14    # días usados para la predicción (mediana)
VENTANA_CAL = 90     # días de errores pasados usados para calibrar


def serie_diaria(carpeta: Path) -> pd.DataFrame:
    archivos = sorted(carpeta.glob("*/resumen.csv"))
    if not archivos:
        return pd.DataFrame()
    r = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
    r = r[r.pestana == "diaria"].sort_values("fecha_captura")
    # una fila por día: la última captura de cada fecha de referencia
    w = r.pivot_table(index="fecha_referencia", columns="variable", values="valor", aggfunc="last")
    w.index = pd.to_datetime(w.index)
    d = pd.DataFrame(index=w.index.sort_values())
    total = w["produccion_total"]
    d["cuota_hidraulica"] = w["hidraulica"] / total
    d["cuota_termica"] = w["termica"] / total
    d["importacion_mwh"] = w["importacion"]
    return d.asfreq("D")


def p_conforme(s: pd.Series, direccion: int) -> tuple[float, float, float]:
    """p-valor conforme del último valor de la serie (unilateral, en la dirección de riesgo)."""
    pred = s.shift(1).rolling(VENTANA_PRED, min_periods=7).median()
    err = (s - pred) * direccion
    pasados = err.iloc[:-1].dropna().tail(VENTANA_CAL)
    hoy = err.iloc[-1]
    if np.isnan(hoy) or len(pasados) < MIN_DIAS - VENTANA_PRED:
        return np.nan, s.iloc[-1], pred.iloc[-1]
    p = (1 + (pasados >= hoy).sum()) / (len(pasados) + 1)
    return float(p), float(s.iloc[-1]), float(pred.iloc[-1])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("carpeta", type=Path)
    a.add_argument("--alfa", type=float, default=0.05)
    a.add_argument("--salida", type=Path, default=None, help="archivo Markdown con la alerta, si la hay")
    args = a.parse_args()
    d = serie_diaria(args.carpeta)
    if len(d.dropna(how="all")) < MIN_DIAS:
        print(f"Historial insuficiente: {len(d.dropna(how='all'))} días (se necesitan {MIN_DIAS}). Sin alertas.")
        return
    dia = d.index[-1].date()
    lineas, alertas = [], 0
    for var, (nombre, sentido) in VARIABLES.items():
        p, valor, pred = p_conforme(d[var], sentido)
        marca = "ALERTA" if (not np.isnan(p) and p <= args.alfa) else "normal"
        alertas += marca == "ALERTA"
        lineas.append(f"| {nombre} | {valor:,.3f} | {pred:,.3f} | {p:.3f} | {marca} |")
    tabla = ("| Variable | Valor del día | Esperado (mediana 14 días) | p-valor conforme | Estado |\n"
             "|---|---|---|---|---|\n" + "\n".join(lineas))
    print(f"Día {dia}:\n{tabla}")
    if alertas and args.salida:
        args.salida.write_text(
            f"Se detectaron {alertas} señal(es) atípica(s) en la operación del {dia} "
            f"(alfa = {args.alfa}).\n\n{tabla}\n\nFuente: portal de Información Operativa de CENACE, "
            f"pestaña 'Información operativa diaria'. Generado automáticamente por src/vigilancia.py.\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
