"""Situación actual del SNI: señal con umbrales, bitácora de estados y comprobación de los datos.

Fuentes:
  - Capturas del portal de CENACE (data/portal): un valor por día completo (pestaña «diaria»).
  - Informes mensuales de CENACE (data/procesado): abril 2017 en adelante, para saber qué es habitual en cada mes.

Señal. Para la escala diaria, la señal es la cuota de los últimos 7 días (energía de la fuente / energía total de esos
días), que suaviza la variación de un día a otro y es comparable con los valores mensuales. Para la escala mensual,
la señal es el valor del mes.

Umbrales. Para cada fecha se usan los años anteriores del mismo mes del año dentro del mismo régimen del sistema (la
información disponible en ese momento; se exigen al menos 3). El régimen cambia en agosto de 2016 (detectado en los
datos, ver detectar_regimenes): antes la térmica cubría una parte mucho mayor, y compararse con aquellos años haría
pasar por normal una crisis actual. Una ventana móvil de N años tampoco sirve como referencia principal, porque
acaba incluyendo los años de crisis y normaliza la escasez; se usa solo en el análisis de sensibilidad:
  - Energía hidráulica (riesgo a la baja), frente al mismo mes del año en años anteriores:
        ámbar = percentil 25, rojo = mínimo histórico.
  - Importación (riesgo al alza): es casi siempre cero y no tiene estacionalidad clara, así que se compara con todos
        los meses anteriores: ámbar = percentil 90, rojo = percentil 95.
La energía térmica no se muestra aparte porque es prácticamente el complemento de la hidráulica.
La regla roja es la regla simple del estudio retrospectivo (detectar.linea_base), así que las dos partes del TFM usan
el mismo criterio.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TABLAS = ("resumen", "centrales", "curvas", "demanda")
MES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre"]
# variable -> (nombre para el usuario, dirección de riesgo: -1 baja, +1 sube)
VARIABLES = {
    "cuota_hidraulica": ("Energía hidráulica", -1),
    "cuota_importacion": ("Importación", +1),
}
ESTADOS = {"verde": "Normal", "ambar": "Atención", "rojo": "Alerta", "gris": "Sin referencia"}
VENTANA_DIAS = 7
MIN_ANIOS = 3
ANIOS_REF = 0     # 0 = todos los años anteriores del mismo régimen; N = solo los últimos N años (sensibilidad)
CAMBIOS_REGIMEN: list[pd.Timestamp] = []
# Referencia: "historica" = el mismo mes en todos los demás años del mismo sistema (anteriores y posteriores; para
# describir la historia, como las normales climatológicas); "tiempo_real" = solo años anteriores (lo que se sabía en
# ese momento; la usa la evaluación de alertas). Para el mes en curso las dos coinciden.
MODO_REF = "historica"   # se rellena con detectar_regimenes() al cargar los datos


# ------------------------------------------------------------------------------------------------ lectura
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
    return d[d.fecha_captura == d.fecha_captura.max()] if len(d) else d


def energias_diarias(resumen: pd.DataFrame) -> pd.DataFrame:
    """Energía de cada día completo (pestaña diaria, última captura de cada día), en MWh, con días faltantes vacíos."""
    d = resumen[resumen.pestana == "diaria"].sort_values("fecha_captura") if len(resumen) else resumen
    if not len(d):
        return pd.DataFrame()
    w = d.pivot_table(index="fecha_referencia", columns="variable", values="valor", aggfunc="last").sort_index()
    return w.asfreq("D")


def mensual_historico(panel: pd.DataFrame, composicion: pd.DataFrame,
                      sisdat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cuotas mensuales (proporciones entre 0 y 1) de los informes de CENACE.

    Si falta la cuota hidráulica de un mes (marzo de 2021: la tabla del informe no se pudo leer), se completa con
    ARCONEL (SISDAT, producción por tipo). En los meses con ambas fuentes la diferencia mediana es de 0,65 puntos,
    pequeña frente a los umbrales. La columna «fuente» indica de dónde sale cada mes.
    """
    m = panel[["cuota_hidraulica", "cuota_importacion"]].copy()
    m["fuente"] = np.where(m["cuota_hidraulica"].notna(), "CENACE", "")
    if sisdat is not None and len(sisdat):
        # los meses anteriores a los informes de CENACE (2001 - mar 2017) salen solo de ARCONEL
        m = m.reindex(m.index.union(sisdat.index))
        m["fuente"] = m["fuente"].fillna("")
        gen = sisdat.drop(columns=["Interconexión"], errors="ignore").sum(axis=1)
        sh = (sisdat["Hidráulica"] / gen).reindex(m.index)
        imp = (sisdat.get("Interconexión", 0) / sisdat.sum(axis=1)).reindex(m.index)
        falta = m["cuota_hidraulica"].isna() & sh.notna()
        m.loc[falta, "cuota_hidraulica"] = sh[falta]
        m.loc[falta, "fuente"] = "ARCONEL"
        falta_i = m["cuota_importacion"].isna() & imp.notna()
        m.loc[falta_i, "cuota_importacion"] = imp[falta_i]
    return m.sort_index()


def composicion_mensual(panel: pd.DataFrame, composicion: pd.DataFrame,
                        sisdat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Reparto de la energía de cada mes por fuente, en % del total (incluida la importación)."""
    c = composicion[~composicion.index.duplicated(keep="last")]
    imp = panel["cuota_importacion"].reindex(c.index).fillna(0)
    gen = c["hidraulica"] + c["termica"] + c["no_convencional"].fillna(0)
    out = pd.DataFrame({"Hidráulica": c["hidraulica"] / gen, "Térmica": c["termica"] / gen,
                        "No convencional": c["no_convencional"].fillna(0) / gen}).mul(1 - imp, axis=0)
    out["Importación"] = imp
    out["fuente"] = "CENACE"
    if sisdat is not None and len(sisdat):
        faltan = sisdat.index.difference(out.index)   # incluye 2001 - mar 2017, antes de los informes de CENACE
        s = sisdat.reindex(faltan).dropna(how="all")
        if len(s):
            tot = s.sum(axis=1)
            extra = pd.DataFrame({"Hidráulica": s["Hidráulica"] / tot, "Térmica": s["Térmica"] / tot,
                                  "No convencional": s[["Biomasa", "Eólica", "Solar", "Biogas"]].sum(axis=1) / tot,
                                  "Importación": s["Interconexión"] / tot, "fuente": "ARCONEL"})
            out = pd.concat([out, extra])
    cols = ["Hidráulica", "Térmica", "No convencional", "Importación"]
    out[cols] = out[cols] * 100
    return out.sort_index()


def composicion_diaria(energias: pd.DataFrame) -> pd.DataFrame:
    """Reparto de la energía de cada día por fuente, en % del total."""
    e = energias
    tot = e["produccion_total"]
    return pd.DataFrame({"Hidráulica": e["hidraulica"] / tot, "Térmica": e["termica"] / tot,
                         "No convencional": e.get("r_no_convencional", 0) / tot,
                         "Importación": e["importacion"] / tot}) * 100


def balance(resumen_pestana: pd.DataFrame) -> dict:
    """Totales y cuotas de una pestaña, y si las fuentes suman el total publicado."""
    v = resumen_pestana.set_index("variable")["valor"]
    h, t, nc, imp = (v.get(k, np.nan) for k in ("hidraulica", "termica", "r_no_convencional", "importacion"))
    total = v.get("produccion_total", np.nan)
    gen = h + t + (0.0 if np.isnan(nc) else nc)
    return {"hidraulica": h, "termica": t, "no_convencional": nc, "importacion": imp, "total": total,
            "cuota_hidraulica": h / gen, "cuota_termica": t / gen, "cuota_importacion": imp / total,
            "cuadra": bool(abs(gen + (0.0 if np.isnan(imp) else imp) - total) <= max(2.0, 0.002 * total))}


# ------------------------------------------------------------------------------------------------ señal y umbrales
def detectar_regimenes(serie: pd.Series, min_meses: int = 24, salto_min: float = 15.0,
                       anios_min: int = 5) -> pd.Timestamp | None:
    """Punto de cambio de nivel más fuerte de una serie mensual (en proporción o %), tras quitar la estacionalidad
    con la media de cada mes. Es la segmentación binaria por mínimos cuadrados (un cambio en la media; Killick et al.,
    2012, la generalizan a varios cambios con PELT). En la cuota hidráulica sale agosto de 2016: la entrada de las
    grandes hidroeléctricas, que separa dos sistemas eléctricos distintos.

    Solo se acepta como cambio de sistema si el nivel medio cambia al menos `salto_min` puntos porcentuales y cada
    lado tiene al menos `anios_min` años de datos; si no, devuelve None. Así una crisis (2023-2024, unos 9 puntos y
    pocos años después) no se confunde con un cambio estructural del parque generador."""
    y = serie.dropna()
    z = (y - y.groupby(y.index.month).transform("mean")).to_numpy()
    mejor, k_mejor = np.inf, None
    for k in range(min_meses, len(z) - min_meses):
        a, b = z[:k], z[k:]
        coste = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if coste < mejor:
            mejor, k_mejor = coste, k
    if k_mejor is None:
        return None
    antes, despues = y.iloc[:k_mejor], y.iloc[k_mejor:]
    escala = 100 if y.max() <= 1.5 else 1      # admite proporciones (0-1) o porcentajes
    salto = abs(despues.mean() - antes.mean()) * escala
    if salto < salto_min or len(antes) < 12 * anios_min or len(despues) < 12 * anios_min:
        return None
    return y.index[k_mejor]


def regimen_desde(cambio: pd.Timestamp) -> pd.Timestamp:
    """El nuevo régimen cuenta desde el primer año completo tras el cambio (2017 para un cambio en agosto de 2016):
    los meses de transición, con las centrales nuevas entrando por etapas, no representan ninguno de los dos sistemas."""
    return pd.Timestamp(cambio.year + (cambio.month > 1), 1, 1)


def inicio_regimen(f: pd.Timestamp) -> pd.Timestamp | None:
    """Fecha de inicio del régimen al que pertenece f (None si no hay cambios detectados o es el primero)."""
    previos = [c for c in CAMBIOS_REGIMEN if c <= f]
    return max(previos) if previos else None


def fin_regimen(f: pd.Timestamp) -> pd.Timestamp | None:
    """Fecha en que termina el régimen al que pertenece f (None si es el último)."""
    siguientes = [c for c in CAMBIOS_REGIMEN if c > f]
    return min(siguientes) if siguientes else None


def umbrales(mensual: pd.DataFrame, variable: str, fechas: pd.DatetimeIndex,
             anios_ref: int | None = None, modo: str | None = None) -> pd.DataFrame:
    """Umbrales ámbar y rojo de cada fecha con la información anterior a esa fecha (en %).
    anios_ref: si se indica, solo cuentan los últimos N años (referencia móvil, que se adapta a los cambios del
    parque generador); si es 0 o None con ANIOS_REF = 0, todos los años anteriores del mismo régimen (ver
    detectar_regimenes): un mes de 2024 se compara con 2017-2023, no con la década de 2000, cuando el sistema era otro."""
    anios_ref = ANIOS_REF if anios_ref is None else (None if anios_ref == 0 else anios_ref)
    modo = modo or MODO_REF
    s = mensual[variable].dropna() * 100
    filas = []
    for f in fechas:
        inicio_mes = pd.Timestamp(f).to_period("M").start_time
        ini, fin = inicio_regimen(inicio_mes), fin_regimen(inicio_mes)
        if variable == "cuota_importacion":
            if modo == "historica":   # todos los meses del mismo sistema salvo los del propio año
                h = s[s.index.year != f.year]
                if fin is not None:
                    h = h[h.index < fin]
            else:
                h = s[s.index < inicio_mes]
            if ini is not None:
                h = h[h.index >= ini]
            if anios_ref:
                h = h[h.index >= inicio_mes - pd.DateOffset(years=anios_ref)]
            ok = len(h) >= 12 * MIN_ANIOS
            filas.append((h.quantile(0.90), h.quantile(0.95), h.median(), len(h) // 12) if ok else (np.nan,) * 3 + (0,))
        else:
            if modo == "historica":   # el mismo mes en los demás años del mismo sistema (no el propio año)
                h = s[(s.index.month == f.month) & (s.index.year != f.year)]
                if fin is not None:
                    h = h[h.index < fin]
            else:
                h = s[(s.index.month == f.month) & (s.index.year < f.year)]
            if ini is not None:
                h = h[h.index >= ini]
            if anios_ref:
                h = h[h.index.year >= f.year - anios_ref]
            ok = len(h) >= MIN_ANIOS
            filas.append((h.quantile(0.25), h.min(), h.median(), len(h)) if ok else (np.nan,) * 3 + (0,))
    return pd.DataFrame(filas, index=fechas, columns=["ambar", "rojo", "mediana", "n_anios"])


def clasificar(valor: float, ambar: float, rojo: float, direccion: int) -> str:
    if np.isnan(valor) or np.isnan(ambar):
        return "gris"
    if direccion < 0:   # riesgo a la baja: alerta por debajo del mínimo, atención por debajo del p25
        return "rojo" if valor < rojo else ("ambar" if valor < ambar else "verde")
    return "rojo" if valor > rojo else ("ambar" if valor > ambar else "verde")


def senal(mensual: pd.DataFrame, variable: str, escala: str, energias: pd.DataFrame | None = None,
          anios_ref: int | None = None, modo: str | None = None) -> pd.DataFrame:
    """Señal de una variable con sus umbrales y el estado de cada punto. escala: 'diaria' o 'mensual'."""
    if escala == "mensual":
        valor = mensual[variable].dropna() * 100
        dato = valor
    else:
        if energias is None or not len(energias):
            return pd.DataFrame(columns=["valor", "dato", "ambar", "rojo", "mediana", "n_anios", "estado"])
        e = energias
        gen = e["hidraulica"] + e["termica"] + e.get("r_no_convencional", 0).fillna(0)
        num, den = {"cuota_hidraulica": (e["hidraulica"], gen),
                    "cuota_importacion": (e["importacion"], e["produccion_total"])}[variable]
        dato = num / den * 100
        v = VENTANA_DIAS
        valor = num.rolling(v, min_periods=1).sum() / den.rolling(v, min_periods=1).sum() * 100
        valor[dato.isna()] = np.nan
    u = umbrales(mensual, variable, valor.index, anios_ref, modo)
    out = u.assign(valor=valor, dato=dato)
    d = VARIABLES[variable][1]
    out["estado"] = [clasificar(a, b, c, d) for a, b, c in zip(out.valor, out.ambar, out.rojo)]
    return out


def estados_por_fecha(mensual: pd.DataFrame, escala: str, energias: pd.DataFrame | None = None) -> pd.DataFrame:
    """Bitácora: estado de cada variable en cada fecha y el estado general (el peor)."""
    orden = {"gris": -1, "verde": 0, "ambar": 1, "rojo": 2}
    cols = {}
    for v in VARIABLES:
        s = senal(mensual, v, escala, energias)
        cols[v] = s["valor"]
        cols[f"estado_{v}"] = s["estado"]
    b = pd.DataFrame(cols).dropna(subset=list(VARIABLES), how="all")
    est = b[[f"estado_{v}" for v in VARIABLES]].fillna("gris")
    b[est.columns] = est
    b["estado"] = est.apply(lambda r: max(r, key=lambda x: orden[x]), axis=1)
    return b


def resumen_desde(bitacora: pd.DataFrame, desde: pd.Timestamp | None) -> dict:
    """Cuántos días (o meses) nuevos hay desde una fecha y en qué estado estuvieron."""
    b = bitacora if desde is None else bitacora[bitacora.index > desde]
    cuenta = b["estado"].value_counts().to_dict()
    return {"n": len(b), "verde": cuenta.get("verde", 0), "ambar": cuenta.get("ambar", 0),
            "rojo": cuenta.get("rojo", 0), "gris": cuenta.get("gris", 0),
            "fechas_alerta": list(b.index[b["estado"].isin(["ambar", "rojo"])])}


# ------------------------------------------------------------------------------------------------ calidad de datos
def comprobaciones(t: dict[str, pd.DataFrame]) -> list[tuple[str, str, str]]:
    """Lista de (estado, comprobación, detalle) con estado 'ok', 'aviso' o 'error'."""
    r = t["resumen"]
    if not len(r):
        return [("error", "Capturas del portal", "Todavía no hay capturas.")]
    out = []
    capt = r.fecha_captura.drop_duplicates().sort_values()
    primera, ultima_c = capt.iloc[0], capt.iloc[-1]
    horas = (pd.Timestamp.now(tz="UTC") - ultima_c).total_seconds() / 3600
    out.append(("ok" if horas < 18 else "aviso", "Capturas automáticas",
                f"{len(capt)} capturas desde el {primera:%d/%m/%Y}; la última hace {horas:.0f} h "
                f"(se esperan 2 al día)."))
    # balance de cada captura y pestaña
    fallos = []
    for (fc, p), g in r[r.pestana.isin(["diaria", "mensual", "anual", "tiempo_real"])].groupby(["fecha_captura", "pestana"]):
        if not balance(g)["cuadra"]:
            fallos.append(f"{p} {fc:%d/%m %H:%M}")
    n_bal = r[r.pestana.isin(["diaria", "mensual", "anual", "tiempo_real"])].groupby(["fecha_captura", "pestana"]).ngroups
    out.append(("ok" if not fallos else "aviso", "Las fuentes suman el total publicado",
                f"{n_bal - len(fallos)} de {n_bal} tablas cuadran (hidráulica + térmica + no convencional + "
                f"importación = producción total)." + (f" No cuadran: {', '.join(fallos[:5])}." if fallos else "")))
    # días faltantes
    e = energias_diarias(r)
    faltan = e.index[e["produccion_total"].isna()] if len(e) else []
    out.append(("ok" if len(faltan) == 0 else "aviso", "Días sin dato",
                "Ninguno." if len(faltan) == 0 else
                f"{len(faltan)}: {', '.join(f'{f:%d/%m}' for f in faltan[:10])}. CENACE no los publicó mientras "
                f"hubo capturas, o la captura falló."))
    # suma de los días frente al acumulado del mes que publica el propio portal
    m = ultima(r, "mensual")
    if len(m) and len(e):
        fm = m.fecha_referencia.iloc[0]
        dias = e.loc[fm.to_period("M").start_time:fm, "hidraulica"]
        if dias.notna().all() and len(dias) == fm.day:
            acum = m.set_index("variable").valor["hidraulica"]
            dif = (dias.sum() - acum) / acum * 100
            out.append(("ok" if abs(dif) < 1 else "aviso", "Suma de los días = acumulado del mes",
                        f"Hidráulica del 1 al {fm.day}: suma diaria {dias.sum():,.0f} MWh frente a "
                        f"{acum:,.0f} MWh del acumulado mensual (diferencia {dif:+.2f} %).".replace(",", " ")))
        else:
            out.append(("aviso", "Suma de los días = acumulado del mes",
                        f"Se podrá comprobar cuando estén todos los días del 1 al {fm.day} de "
                        f"{MES_ES[fm.month - 1]} (hay {int(dias.notna().sum())})."))
    out.append(("pendiente", "Comparación con el informe mensual de CENACE",
                "Cuando CENACE publique el informe del mes, el total del mes debe coincidir con la suma de los días."))
    return [(a, b, _coma(c)) for a, b, c in out]


def _coma(texto: str) -> str:
    """Decimales con coma, al estilo español (solo en números)."""
    return re.sub(r"(\d)\.(\d)", r"\1,\2", texto)


# ------------------------------------------------------------------------------------------------ fuentes
FUENTES = ["Hidráulica", "Térmica", "No convencional", "Importación"]


def fuentes_mensual(sisdat: pd.DataFrame) -> pd.DataFrame:
    """Energía de cada mes por fuente (GWh), del SISDAT de ARCONEL (2001 en adelante). «No convencional» suma
    biomasa, eólica, solar y biogás; «Importación» es la interconexión con Colombia y Perú."""
    nc = [c for c in ("Biomasa", "Eólica", "Solar", "Biogas") if c in sisdat]
    return pd.DataFrame({"Hidráulica": sisdat.get("Hidráulica", 0.0), "Térmica": sisdat.get("Térmica", 0.0),
                         "No convencional": sisdat[nc].sum(axis=1) if nc else 0.0,
                         "Importación": sisdat.get("Interconexión", 0.0)}).sort_index()


def fuentes_anual(mensual_gwh: pd.DataFrame) -> pd.DataFrame:
    """Totales por año (GWh) y número de meses con dato (el último año puede estar incompleto)."""
    a = mensual_gwh.groupby(mensual_gwh.index.year).sum()
    a["meses"] = mensual_gwh.groupby(mensual_gwh.index.year).size()
    return a
