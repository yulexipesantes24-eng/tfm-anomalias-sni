"""Pruebas de la vigilancia diaria con capturas sintéticas."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import vigilancia as vg  # noqa: E402


def capturas(carpeta: Path, dias: int, hidro_ultimo: float):
    rng = np.random.default_rng(0)
    filas = []
    for i, f in enumerate(pd.date_range("2027-01-01", periods=dias, freq="D")):
        hidro = hidro_ultimo if i == dias - 1 else 75000 + rng.normal(0, 800)
        termica = 100000 - hidro
        for var, val in {"produccion_total": 100000, "hidraulica": hidro, "termica": termica, "importacion": 50}.items():
            filas.append(dict(fecha_captura=f"{f:%Y-%m-%d}T12:00:00+00:00", pestana="diaria",
                              fecha_referencia=f"{f:%Y-%m-%d}", variable=var, valor=val, unidad="MWh"))
    (carpeta / "2027-01").mkdir(parents=True)
    pd.DataFrame(filas).to_csv(carpeta / "2027-01" / "resumen.csv", index=False)


def test_alerta_cuando_cae_la_hidraulica(tmp_path):
    capturas(tmp_path, 40, hidro_ultimo=60000)
    salida = tmp_path / "alerta.md"
    subprocess.run([sys.executable, str(RAIZ / "src" / "vigilancia.py"), str(tmp_path), "--salida", str(salida)], check=True)
    assert salida.exists() and "ALERTA" in salida.read_text(encoding="utf-8")


def test_sin_alerta_en_dia_normal(tmp_path):
    capturas(tmp_path, 40, hidro_ultimo=75000)
    salida = tmp_path / "alerta.md"
    subprocess.run([sys.executable, str(RAIZ / "src" / "vigilancia.py"), str(tmp_path), "--salida", str(salida)], check=True)
    assert not salida.exists()


def test_historial_insuficiente(tmp_path):
    capturas(tmp_path, 10, hidro_ultimo=60000)
    r = subprocess.run([sys.executable, str(RAIZ / "src" / "vigilancia.py"), str(tmp_path)], capture_output=True, text=True)
    assert "Historial insuficiente" in r.stdout
