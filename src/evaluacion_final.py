"""Evaluación final de las alertas sin información futura (OE3), con la serie larga 2001-2026.

Regla evaluada (la misma del dashboard, pero en tiempo real): un mes es alerta si su cuota hidráulica queda por debajo
del mínimo del mismo mes en los años ANTERIORES de su mismo sistema (rojo), y atención si queda por debajo del p25
(ámbar). Variante combinada: alerta también si la importación supera el p95 de los meses anteriores del sistema.

Cuándo se conoce cada alerta: en la fecha de publicación del informe mensual de CENACE (abril 2017 en adelante); para
los meses anteriores, que solo están en ARCONEL, el fin de mes más la mediana del retraso observado en CENACE.

Eventos: R0 (nov 2009), R1 (oct 2023), R2 (abr 2024), R3 (sep 2024). Un evento se anticipa si hay una alerta conocida
en los 6 meses previos a su inicio (sin contar las publicadas durante un racionamiento anterior y el mes siguiente).
Falsas alarmas: alertas fuera de esas ventanas, contadas por meses y por episodios (meses consecutivos = un episodio).

Prueba de permutación: se desplaza circularmente la serie de alertas (conserva cuántas hay y cómo se agrupan) y se
cuenta cuántos eventos «anticipa» cada desplazamiento; el p-valor es la proporción de desplazamientos que anticipan
tantos eventos como la serie real o más.

Uso: python src/evaluacion_final.py data/procesado
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import situacion as sit  # noqa: E402
from detectar import RACIONAMIENTOS  # noqa: E402

EVENTOS = [("R0", "2009-11-05", "2010-01-20")] + list(RACIONAMIENTOS)


def cargar(D: pathlib.Path):
    panel = pd.read_csv(D / "panel_consolidado.csv", parse_dates=["mes"], index_col="mes")
    comp = pd.read_csv(D / "composicion.csv", parse_dates=["mes", "fecha_publicacion"])
    sisdat = pd.read_csv(D / "sisdat_sni_por_tipo_gwh.csv", parse_dates=["mes"], index_col="mes")
    mensual = sit.mensual_historico(panel, comp.set_index("mes"), sisdat)
    pub = comp.sort_values("fecha_publicacion").drop_duplicates("mes").set_index("mes")["fecha_publicacion"]
    retraso = int((pub - (pub.index + pd.offsets.MonthEnd(0))).dt.days.median())
    return mensual, pub, retraso


def fechas_disponibles(meses: pd.DatetimeIndex, pub: pd.Series, retraso: int, escenario: str) -> pd.Series:
    fin_mes = meses + pd.offsets.MonthEnd(0)
    if escenario == "fin_de_mes":
        return pd.Series(fin_mes, index=meses)
    f = pub.reindex(meses)
    return f.fillna(pd.Series(fin_mes + pd.Timedelta(days=retraso), index=meses))


def alertas(mensual, anios_ref=0, nivel="rojo", combinada=False) -> pd.Series:
    h = sit.senal(mensual, "cuota_hidraulica", "mensual", anios_ref=anios_ref, modo="tiempo_real")
    h = h[h.estado != "gris"]
    estados = ["rojo"] if nivel == "rojo" else ["rojo", "ambar"]
    a = h.estado.isin(estados)
    if combinada:
        i = sit.senal(mensual, "cuota_importacion", "mensual", anios_ref=anios_ref, modo="tiempo_real")
        a = a | i.estado.reindex(a.index).isin(estados).fillna(False)
    return a


def evaluar(a: pd.Series, disp: pd.Series, ventana=6):
    meses_alerta = a.index[a.values]
    fa = disp.reindex(meses_alerta)
    filas = []
    for n, i, f in EVENTOS:
        i, f = pd.Timestamp(i), pd.Timestamp(f)
        if a.index.min() > i - pd.DateOffset(months=ventana):
            continue
        prev = fa[(fa < i) & (fa >= i - pd.DateOffset(months=ventana))]
        for _, i2, f2 in EVENTOS:
            if pd.Timestamp(f2) < i:
                prev = prev[~prev.between(pd.Timestamp(i2), pd.Timestamp(f2) + pd.DateOffset(months=1))]
        filas.append(dict(evento=n, inicio=i.date(), anticipado=len(prev) > 0,
                          antelacion_dias=(i - prev.min()).days if len(prev) else np.nan,
                          primer_mes_alerta=prev.idxmin().strftime("%Y-%m") if len(prev) else ""))
    def en_ventana(fecha):
        return any(pd.Timestamp(i) - pd.DateOffset(months=ventana) <= fecha <= pd.Timestamp(f) + pd.DateOffset(months=1)
                   for _, i, f in EVENTOS)
    dentro = disp.reindex(a.index).apply(en_ventana)
    fuera = a[~dentro.values]
    falsas = fuera[fuera]
    episodios = int(((fuera.astype(int).diff().fillna(fuera.iloc[0] if len(fuera) else 0)) == 1).sum()) if len(fuera) else 0
    ev = pd.DataFrame(filas)
    return ev, dict(eventos=len(ev), anticipados=int(ev.anticipado.sum()) if len(ev) else 0,
                    antelacion_mediana_dias=float(ev.antelacion_dias.median()) if ev.anticipado.any() else np.nan,
                    falsas_alarmas_meses=int(len(falsas)), meses_sin_evento=int(len(fuera)),
                    tasa_falsas=round(len(falsas) / max(len(fuera), 1), 3), episodios_falsos=episodios)


def permutacion(a: pd.Series, disp: pd.Series, ventana=6, margen=12):
    obs = evaluar(a, disp, ventana)[1]["anticipados"]
    vals = a.to_numpy()
    n = len(vals)
    cuentas = []
    for k in range(margen, n - margen):
        s = pd.Series(np.roll(vals, k), index=a.index)
        cuentas.append(evaluar(s, disp, ventana)[1]["anticipados"])
    cuentas = np.array(cuentas)
    p = (np.sum(cuentas >= obs) + 1) / (len(cuentas) + 1)
    return obs, p, cuentas


if __name__ == "__main__":
    D = pathlib.Path(sys.argv[1])
    mensual, pub, retraso = cargar(D)
    cambio = sit.detectar_regimenes(mensual["cuota_hidraulica"])
    sit.CAMBIOS_REGIMEN = [sit.regimen_desde(cambio)] if cambio is not None else []
    print(f"Cambio de sistema detectado: {cambio:%Y-%m}; retraso mediano de publicación: {retraso} días")

    # configuración principal
    a = alertas(mensual)
    disp = fechas_disponibles(a.index, pub, retraso, "publicacion")
    ev, res = evaluar(a, disp)
    obs, p, cuentas = permutacion(a, disp)
    print("\nRegla principal (cuota hidráulica bajo el mínimo histórico del mismo mes, tiempo real, ventana 6 meses)")
    print(ev.to_string(index=False))
    print(res)
    print(f"Permutación circular: {obs} de {res['eventos']} eventos anticipados; p = {p:.3f} "
          f"({len(cuentas)} desplazamientos; media al azar = {cuentas.mean():.2f})")
    ev.to_csv(D / "evaluacion_final_eventos.csv", index=False)

    # sensibilidad
    filas = []
    for anios_ref in (0, 3, 5):
        for nivel in ("rojo", "ambar"):
            for combinada in (False, True):
                al = alertas(mensual, anios_ref, nivel, combinada)
                for escenario in ("publicacion", "fin_de_mes"):
                    di = fechas_disponibles(al.index, pub, retraso, escenario)
                    for ventana in (3, 6, 9):
                        e, r = evaluar(al, di, ventana)
                        o, pp, _ = permutacion(al, di, ventana) if ventana == 6 else (r["anticipados"], np.nan, None)
                        filas.append(dict(referencia="sistema completo" if anios_ref == 0 else f"últimos {anios_ref} años",
                                          nivel="alerta (rojo)" if nivel == "rojo" else "atención o alerta",
                                          variables="hidráulica + importación" if combinada else "hidráulica",
                                          fecha=escenario, ventana_meses=ventana, **r,
                                          p_permutacion=round(pp, 3) if pp == pp else np.nan,
                                          detalle=" ".join(f"{x.evento}:{int(x.antelacion_dias)}d" if x.anticipado
                                                           else f"{x.evento}:—" for x in e.itertuples())))
    sens = pd.DataFrame(filas)
    sens.to_csv(D / "evaluacion_final_sensibilidad.csv", index=False)
    resumen = pd.DataFrame([dict(configuracion="principal", **res, p_permutacion=round(p, 3))])
    resumen.to_csv(D / "evaluacion_final_resumen.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nSensibilidad (ventana de 6 meses):")
    print(sens[sens.ventana_meses == 6][["referencia", "nivel", "variables", "fecha", "anticipados", "eventos",
                                         "antelacion_mediana_dias", "tasa_falsas", "episodios_falsos",
                                         "p_permutacion", "detalle"]].to_string(index=False))
