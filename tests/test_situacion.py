"""Pruebas de la señal, los umbrales y las comprobaciones de datos (situacion.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import situacion as sit  # noqa: E402

meses = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
MENSUAL = pd.DataFrame({"cuota_hidraulica": 0.85 + 0.03 * np.sin(np.arange(len(meses))),
                        "cuota_importacion": np.r_[np.zeros(len(meses) - 6), np.full(6, 0.05)]}, index=meses)


def test_clasificar_en_las_dos_direcciones():
    assert sit.clasificar(80, 75, 70, -1) == "verde"
    assert sit.clasificar(72, 75, 70, -1) == "ambar"
    assert sit.clasificar(65, 75, 70, -1) == "rojo"
    assert sit.clasificar(1, 2, 3, +1) == "verde"
    assert sit.clasificar(4, 2, 3, +1) == "rojo"
    assert sit.clasificar(np.nan, 2, 3, +1) == "gris"


def test_umbrales_en_tiempo_real_solo_con_anios_anteriores():
    u = sit.umbrales(MENSUAL, "cuota_hidraulica", pd.DatetimeIndex(["2026-12-03", "2019-12-01"]), anios_ref=0,
                     modo="tiempo_real")
    dic = MENSUAL["cuota_hidraulica"][MENSUAL.index.month == 12] * 100
    assert np.isclose(u.loc["2026-12-03", "rojo"], dic.min())
    assert np.isclose(u.loc["2026-12-03", "ambar"], dic.quantile(0.25))
    assert np.isnan(u.loc["2019-12-01", "ambar"])        # menos de 3 años de referencia: sin umbral


def test_referencia_historica_usa_los_demas_anios_pero_no_el_propio():
    u = sit.umbrales(MENSUAL, "cuota_hidraulica", pd.DatetimeIndex(["2019-12-01"]), modo="historica")
    otros = MENSUAL["cuota_hidraulica"][(MENSUAL.index.month == 12) & (MENSUAL.index.year != 2019)] * 100
    assert np.isclose(u.iloc[0]["mediana"], otros.median()) and u.iloc[0]["n_anios"] == 7


def test_senal_diaria_y_bitacora():
    dias = pd.date_range("2026-12-01", "2026-12-03")
    e = pd.DataFrame({"hidraulica": [60000, 60000, 50000], "termica": [40000, 40000, 50000],
                      "r_no_convencional": 0, "importacion": 0, "produccion_total": 100000}, index=dias)
    s = sit.senal(MENSUAL, "cuota_hidraulica", "diaria", e)
    assert np.isclose(s.loc["2026-12-03", "dato"], 50)
    assert np.isclose(s.loc["2026-12-03", "valor"], 170000 / 300000 * 100)   # cuota de los días disponibles
    assert s.loc["2026-12-03", "estado"] == "rojo"
    b = sit.estados_por_fecha(MENSUAL, "diaria", e)
    r = sit.resumen_desde(b, pd.Timestamp("2026-12-01"))
    assert r["n"] == 2 and r["rojo"] == 2


def test_balance_del_portal():
    r = pd.DataFrame({"variable": ["produccion_total", "hidraulica", "termica", "r_no_convencional", "importacion"],
                      "valor": [306624, 221653, 83431, 1336, 204]})      # pestaña mensual del 5 dic 2026
    b = sit.balance(r)
    assert b["cuadra"] and round(b["cuota_hidraulica"], 4) == 0.7234


def test_composicion_suma_100_y_completa_meses_con_arconel():
    meses = pd.date_range("2021-01-01", "2021-03-01", freq="MS")
    comp = pd.DataFrame({"hidraulica": [900.0, 950.0], "termica": [90.0, 45.0], "no_convencional": [10.0, 5.0],
                         "total": [1000.0, 1000.0]}, index=meses[[0, 2]])
    panel = pd.DataFrame({"cuota_hidraulica": [0.9, np.nan, 0.95], "cuota_importacion": [0.01, 0.0, 0.0]}, index=meses)
    sisdat = pd.DataFrame({"Hidráulica": [0.0, 940.0, 0.0], "Térmica": [0.0, 50.0, 0.0], "Biomasa": 0.0,
                           "Eólica": 0.0, "Solar": 0.0, "Biogas": [0.0, 10.0, 0.0], "Interconexión": 0.0}, index=meses)
    c = sit.composicion_mensual(panel, comp, sisdat)
    assert np.allclose(c[["Hidráulica", "Térmica", "No convencional", "Importación"]].sum(axis=1), 100)
    assert c.loc["2021-02-01", "fuente"] == "ARCONEL"
    m = sit.mensual_historico(panel, comp, sisdat)
    assert np.isclose(m.loc["2021-02-01", "cuota_hidraulica"], 0.94) and m.loc["2021-02-01", "fuente"] == "ARCONEL"


def test_referencia_movil_usa_solo_los_ultimos_anios():
    u = sit.umbrales(MENSUAL, "cuota_hidraulica", pd.DatetimeIndex(["2026-12-03"]), anios_ref=5, modo="tiempo_real")
    dic = MENSUAL["cuota_hidraulica"][(MENSUAL.index.month == 12) & (MENSUAL.index.year >= 2021)] * 100
    assert np.isclose(u.iloc[0]["rojo"], dic.min()) and u.iloc[0]["n_anios"] == 5


def test_detecta_el_cambio_de_regimen_y_lo_usa_como_referencia():
    meses = pd.date_range("2005-01-01", "2024-12-01", freq="MS")
    nivel = np.where(meses < "2016-08-01", 0.60, 0.85) + 0.05 * np.sin(2 * np.pi * meses.month / 12)
    m = pd.DataFrame({"cuota_hidraulica": nivel, "cuota_importacion": 0.0}, index=meses)
    cambio = sit.detectar_regimenes(m["cuota_hidraulica"])
    assert cambio == pd.Timestamp("2016-08-01") and sit.regimen_desde(cambio) == pd.Timestamp("2017-01-01")
    sit.CAMBIOS_REGIMEN = [sit.regimen_desde(cambio)]
    try:
        u = sit.umbrales(m, "cuota_hidraulica", pd.DatetimeIndex(["2024-12-01"]))
        assert u.iloc[0]["n_anios"] == 7          # diciembres de 2017 a 2023, no los de la década anterior
    finally:
        sit.CAMBIOS_REGIMEN = []


def test_una_crisis_no_se_confunde_con_un_cambio_de_sistema():
    meses = pd.date_range("2017-01-01", "2026-10-01", freq="MS")
    nivel = np.where((meses >= "2023-09-01"), 0.78, 0.87) + 0.03 * np.sin(2 * np.pi * meses.month / 12)
    assert sit.detectar_regimenes(pd.Series(nivel, index=meses)) is None
