"""Pruebas del lector del portal con un HTML sintético que reproduce la estructura real de la página de CENACE
(recuadros de resumen, gráficos de Plotly con datos en base64 y fechas en español)."""
import base64
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import portal_cenace as pc  # noqa: E402

HORAS = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 30)]


def b64(valores):
    return {"dtype": "f8", "bdata": base64.b64encode(np.asarray(valores, dtype="<f8").tobytes()).decode()}


def plot(trazas):
    return (f'<div id="x" class="plotly-graph-div"></div><script type="text/javascript"> '
            f'Plotly.newPlot( "abc-123", {json.dumps(trazas)}, {{"template":{{"data":{{}}}}}}, {{"responsive": true}} ) </script>')


def pestana(titulo, fecha, unidad="MWh", hidro=None):
    curva = [{"name": "Hidráulica", "type": "scatter", "x": HORAS, "y": b64(hidro if hidro is not None else np.full(48, 3000.0))},
             {"name": "Térmica", "type": "scatter", "x": HORAS, "y": b64(np.full(48, 1000.0))}]
    centrales = [{"name": "Coca Codo", "type": "bar", "x": [1], "y": [20274]},
                 {"name": "Agoyán ", "type": "bar", "x": [1], "y": [3386]}]
    termicas = [{"name": "Térmica", "type": "bar", "x": [1], "y": [23118]},
                {"name": "Gas Natural", "type": "bar", "x": [1], "y": [2836]}]
    return f'''<div class="tab-content">
<header><h2>{titulo}</h2></header>
<div style="text-align: center;"><span>{fecha}</span></div>
<h3>PRODUCCIÓN ENERGÉTICA ({unidad})</h3>
<div class="resumen-box total"><div>PRODUCCIÓN TOTAL</div><div>102 925</div></div>
<div class="resumen-box hidraulica"><div>HIDRÁULICA</div><div>74 362</div></div>
<div class="resumen-box noconvencional"><div>R. NO CONVENCIONAL</div><div>375</div></div>
{plot(centrales)}{plot(termicas)}{plot(curva)}
</div>'''


def html_prueba(hidro=None):
    demanda = [{"type": "bar", "orientation": "h", "y": ["CNEL GUAYAQUIL", "E.E. QUITO"], "x": b64([1242.0, 539.0])}]
    return ("<html><body>"
            + pestana("PRODUCCIÓN EN TIEMPO REAL", "Jueves, 03 de diciembre de 2026")
            + f'''<div class="tab-content"><header><h2>DEMANDAS EMPRESAS ELÉCTRICAS DE DISTRIBUCIÓN</h2></header>
<div><span>Jueves, 03 de diciembre de 2026</span></div><h3>DEMANDA (MW)</h3>
<div class="resumen-box total"><div>DEMANDA TOTAL</div><div>4 509</div></div>{plot(demanda)}</div>'''
            + pestana("INFORMACIÓN OPERATIVA DIARIA", "Miércoles, 02 de diciembre de 2026", hidro=hidro)
            + pestana("INFORMACIÓN OPERATIVA ANUAL", "2026 (hasta el día 02 de diciembre)", unidad="GWh")
            + "</body></html>")


CAPTURA = dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.timezone.utc)


def test_numero_y_fecha():
    assert pc.numero("95 772") == 95772
    assert pc.numero("1 234,5") == 1234.5
    assert pc.fecha_es("Miércoles, 02 de diciembre de 2026") == dt.date(2026, 12, 2)
    assert pc.fecha_es("Diciembre de 2026 (hasta el día 02)") == dt.date(2026, 12, 2)
    assert pc.fecha_es("2026 (hasta el día 02 de diciembre)") == dt.date(2026, 12, 2)


def test_decodificar_base64():
    valores = [1.5, np.nan, 3.25]
    np.testing.assert_array_equal(pc.decodificar(b64(valores)), np.array(valores))


def test_leer_html_completo():
    t = pc.leer_html(html_prueba(), CAPTURA)
    r = t["resumen"]
    assert set(r.pestana) == {"tiempo_real", "demanda", "diaria", "anual"}
    diaria = r[r.pestana == "diaria"].set_index("variable").valor
    assert diaria["produccion_total"] == 102925 and diaria["hidraulica"] == 74362
    assert r[(r.pestana == "anual")].unidad.iloc[0] == "GWh"
    assert r[(r.pestana == "demanda")].unidad.iloc[0] == "MW"
    c = t["centrales"]
    assert {"hidraulica", "termica"} == set(c.grupo)
    assert "Agoyán" in set(c.central)  # se eliminan espacios sobrantes del nombre
    cu = t["curvas"]
    assert len(cu[(cu.pestana == "diaria") & (cu.serie == "Hidráulica")]) == 48
    d = t["demanda"]
    assert d.set_index("empresa").mw["CNEL GUAYAQUIL"] == 1242.0


def test_valores_ausentes_en_curva():
    hidro = np.full(48, 3000.0)
    hidro[-3:] = np.nan  # horas futuras en la pestaña de tiempo real
    cu = pc.leer_html(html_prueba(hidro=hidro), CAPTURA)["curvas"]
    serie = cu[(cu.pestana == "diaria") & (cu.serie == "Hidráulica")]
    assert serie.mw.isna().sum() == 3


def test_guardar_acumula(tmp_path):
    t = pc.leer_html(html_prueba(), CAPTURA)
    pc.guardar(t, tmp_path, CAPTURA)
    pc.guardar(t, tmp_path, CAPTURA)
    import pandas as pd
    res = pd.read_csv(tmp_path / "2026-12" / "resumen.csv")
    assert len(res) == 2 * len(t["resumen"])
    curvas = pd.read_csv(tmp_path / "2026-12" / "curvas.csv")
    assert set(curvas.pestana) == {"diaria"}  # solo se guarda la curva del día completo
