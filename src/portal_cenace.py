"""Descarga y lectura del portal de Información Operativa de CENACE.

El portal (https://www.cenace.gob.ec/info-operativa/InformacionOperativa.htm) es una página HTML estática que
CENACE regenera cada ~30 minutos. No ofrece histórico ni filtro de fecha: cada captura solo muestra el estado de ese
momento. Por eso este módulo guarda cada captura con su fecha y hora (fecha_captura), igual que la tabla de versiones
de los informes mensuales, y así se va construyendo el histórico diario.

La página tiene cinco pestañas. Cada una trae recuadros de resumen (energía en MWh o GWh) y gráficos de Plotly cuyos
datos van dentro del HTML; las series numéricas largas vienen codificadas en base64 ({"dtype": "f8", "bdata": ...}).

Uso:
    python src/portal_cenace.py data/portal            # descarga, lee y guarda
    python src/portal_cenace.py data/portal --html f.htm  # lee un archivo ya descargado (pruebas)
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://www.cenace.gob.ec/info-operativa/InformacionOperativa.htm"
PESTANAS = {  # título h2 normalizado -> clave corta
    "PRODUCCION EN TIEMPO REAL": "tiempo_real",
    "DEMANDAS EMPRESAS ELECTRICAS DE DISTRIBUCION": "demanda",
    "INFORMACION OPERATIVA DIARIA": "diaria",
    "INFORMACION OPERATIVA MENSUAL": "mensual",
    "INFORMACION OPERATIVA ANUAL": "anual",
}
MESES = {m: i for i, m in enumerate(["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                                      "septiembre", "octubre", "noviembre", "diciembre"], 1)}
DTYPES = {"f8": "<f8", "f4": "<f4", "i4": "<i4", "i2": "<i2", "i1": "<i1", "u4": "<u4", "u2": "<u2", "u1": "<u1"}


def normalizar(texto: str) -> str:
    """Mayúsculas sin tildes ni espacios repetidos, para comparar etiquetas."""
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", t).strip().upper()


def numero(texto: str) -> float:
    """'95 772' -> 95772.0 ; '1 234,5' -> 1234.5 (el portal usa espacio como separador de miles)."""
    t = texto.replace(" ", " ").replace("\xa0", " ").strip()
    t = t.replace(" ", "").replace(".", "").replace(",", ".") if "," in t else t.replace(" ", "")
    return float(t)


def fecha_es(texto: str) -> dt.date | None:
    """Fecha de referencia de una pestaña, como último día incluido en sus datos.
    'Jueves, 03 de diciembre de 2026' -> 2026-12-03 ; 'Diciembre de 2026 (hasta el día 02)' -> 2026-12-02 ;
    '2026 (hasta el día 02 de diciembre)' -> 2026-12-02."""
    t = texto.lower()
    hasta = re.search(r"hasta el d[ií]a (\d{1,2})(?: de ([a-záéíóú]+))?", t)
    anio = re.search(r"\b(\d{4})\b", t)
    if hasta and anio:
        mes_txt = hasta.group(2) or next((m for m in MESES if re.search(rf"\b{m}\b", t)), None)
        if mes_txt in MESES:
            return dt.date(int(anio.group(1)), MESES[mes_txt], int(hasta.group(1)))
    m = re.search(r"(\d{1,2}) de ([a-záéíóú]+) de (\d{4})", t)
    if m and m.group(2) in MESES:
        return dt.date(int(m.group(3)), MESES[m.group(2)], int(m.group(1)))
    m = re.search(r"([a-záéíóú]+) de (\d{4})", t)
    if m and m.group(1) in MESES:
        return dt.date(int(m.group(2)), MESES[m.group(1)], 1)
    return dt.date(int(anio.group(1)), 1, 1) if anio else None


def decodificar(valor):
    """Convierte un arreglo de Plotly (lista o {'dtype','bdata'} en base64) en un arreglo numpy."""
    if isinstance(valor, dict) and "bdata" in valor:
        datos = np.frombuffer(base64.b64decode(valor["bdata"]), dtype=DTYPES[valor.get("dtype", "f8")])
        return datos.reshape(valor["shape"]) if "shape" in valor and isinstance(valor["shape"], list) else datos
    return np.asarray(valor) if valor is not None else np.array([])


def _trazas(bloque: str) -> list[list[dict]]:
    """Extrae la lista de trazas de cada llamada Plotly.newPlot(id, [trazas], layout, config) del bloque."""
    decoder = json.JSONDecoder()
    salida = []
    for m in re.finditer(r"Plotly\.newPlot\(\s*\"[^\"]+\"\s*,\s*", bloque):
        try:
            trazas, _ = decoder.raw_decode(bloque, m.end())
            salida.append(trazas)
        except json.JSONDecodeError:
            continue
    return salida


def leer_html(html: str, fecha_captura: dt.datetime) -> dict[str, pd.DataFrame]:
    """Lee una captura del portal y devuelve cuatro tablas en formato largo."""
    resumen, centrales, curvas, demanda = [], [], [], []
    partes = re.split(r'<div class="tab-content[^"]*">', html)[1:]
    for parte in partes:
        h2 = re.search(r"<h2>(.*?)</h2>", parte, re.S)
        if not h2:
            continue
        pestana = PESTANAS.get(normalizar(h2.group(1)), normalizar(h2.group(1)).lower())
        span = re.search(r"<span>(.*?)</span>", parte, re.S)
        fecha_ref = fecha_es(span.group(1)) if span else None
        unidad = "GWh" if "(GWh)" in parte[:3000] else ("MW" if pestana == "demanda" else "MWh")
        base = dict(fecha_captura=fecha_captura.isoformat(timespec="seconds"), pestana=pestana, fecha_referencia=fecha_ref)
        # 1. Recuadros de resumen
        for etiqueta, valor in re.findall(r'<div class="resumen-box[^"]*"><div>(.*?)</div><div>(.*?)</div></div>', parte):
            try:
                resumen.append({**base, "variable": normalizar(etiqueta).lower().replace(" ", "_").replace(".", ""),
                                "valor": numero(valor), "unidad": unidad})
            except ValueError:
                pass
        # 2. Gráficos
        for trazas in _trazas(parte):
            tipos = {t.get("type") for t in trazas}
            if tipos == {"bar"} and all(t.get("orientation") == "h" for t in trazas):      # demanda por empresa
                for t in trazas:
                    for empresa, mw in zip(t.get("y", []), decodificar(t.get("x"))):
                        demanda.append({**base, "empresa": empresa, "mw": float(mw)})
            elif tipos == {"bar"}:                                                          # producción por central
                grupo = "termica" if any(normalizar(t.get("name", "")) in ("TERMICA", "GAS NATURAL") for t in trazas) else "hidraulica"
                for t in trazas:
                    y = decodificar(t.get("y"))
                    if len(y):
                        centrales.append({**base, "grupo": grupo, "central": t.get("name", "").strip(),
                                          "energia": float(y[0]), "unidad": unidad})
            elif tipos == {"scatter"}:                                                      # curva cada 30 minutos
                for t in trazas:
                    for hora, mw in zip(t.get("x", []), decodificar(t.get("y"))):
                        curvas.append({**base, "serie": t.get("name", "").strip(), "hora": hora,
                                       "mw": None if np.isnan(mw) else float(mw)})
    return {"resumen": pd.DataFrame(resumen), "centrales": pd.DataFrame(centrales),
            "curvas": pd.DataFrame(curvas), "demanda": pd.DataFrame(demanda)}


def _cadena_completa(host: str, puerto: int = 443, max_niveles: int = 3) -> str:
    """Devuelve la ruta de un archivo PEM con las autoridades raíz de certifi más los certificados intermedios del
    servidor, descargados de la dirección que el propio certificado indica (extensión AIA, «CA Issuers»).

    El servidor de CENACE no envía su certificado intermedio. Los navegadores lo completan solos, pero Python no, y
    la verificación falla con «unable to get local issuer certificate». Esta función completa la cadena; la conexión
    se sigue verificando contra las raíces de confianza, así que no se desactiva ninguna comprobación de seguridad.
    """
    import socket
    import ssl
    import tempfile
    import urllib.request

    import certifi

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # solo para leer el certificado del servidor; no se envían datos
    with socket.create_connection((host, puerto), timeout=30) as sock:
        with ctx.wrap_socket(sock, server_hostname=host) as ssock:
            der = ssock.getpeercert(binary_form=True)

    intermedios = []
    for _ in range(max_niveles):
        m = re.search(rb"http://[\x21-\x7e]+?\.(?:crt|cer|der)", der)
        if not m:
            break
        with urllib.request.urlopen(m.group(0).decode(), timeout=30) as r:
            der = r.read()
        if der.lstrip().startswith(b"-----BEGIN"):
            pem = der.decode()
            der = ssl.PEM_cert_to_DER_cert(pem)
        else:
            pem = ssl.DER_cert_to_PEM_cert(der)
        intermedios.append(pem)

    destino = Path(tempfile.gettempdir()) / f"cadena_{host}.pem"
    destino.write_text(Path(certifi.where()).read_text() + "\n" + "\n".join(intermedios))
    return str(destino)


def descargar(url: str = URL, intentos: int = 3, pausa: int = 20) -> str:
    """Descarga la página identificándose como proyecto académico, con reintentos espaciados."""
    import requests
    from urllib.parse import urlparse
    contacto = os.environ.get("CONTACTO_TFM", "").strip() or "investigacion academica"
    cabeceras = {"User-Agent": f"tfm-anomalias-sni/1.0 (+https://github.com; {contacto})"}
    verificar: bool | str = True
    for i in range(intentos):
        try:
            r = requests.get(url, headers=cabeceras, timeout=60, verify=verificar)
            r.raise_for_status()
            r.encoding = "utf-8"
            return r.text
        except requests.exceptions.SSLError as e:
            if verificar is not True or i == intentos - 1:
                raise
            print(f"Cadena de certificados incompleta ({e}); se completa con el intermedio publicado por la CA",
                  file=sys.stderr)
            u = urlparse(url)
            verificar = _cadena_completa(u.hostname, u.port or 443)
        except Exception as e:  # noqa: BLE001
            if i == intentos - 1:
                raise
            print(f"Intento {i + 1} fallido ({e}); reintento en {pausa} s", file=sys.stderr)
            time.sleep(pausa)


def guardar(tablas: dict[str, pd.DataFrame], carpeta: Path, fecha_captura: dt.datetime,
            pestanas_curva=("diaria",)) -> dict[str, int]:
    """Añade la captura a los CSV del mes (data/portal/AAAA-MM/<tabla>.csv). Las curvas solo de las pestañas
    indicadas para que el repositorio no crezca demasiado (la curva diaria es el día completo anterior)."""
    destino = carpeta / f"{fecha_captura:%Y-%m}"
    destino.mkdir(parents=True, exist_ok=True)
    filas = {}
    for nombre, df in tablas.items():
        if df.empty:
            filas[nombre] = 0
            continue
        if nombre == "curvas":
            df = df[df.pestana.isin(pestanas_curva)]
        ruta = destino / f"{nombre}.csv"
        df.to_csv(ruta, mode="a", header=not ruta.exists(), index=False)
        filas[nombre] = len(df)
    return filas


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("carpeta", type=Path, help="carpeta de salida, p. ej. data/portal")
    p.add_argument("--html", type=Path, help="leer un HTML ya descargado en lugar de descargar")
    a = p.parse_args()
    ahora = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    html = a.html.read_text(encoding="utf-8") if a.html else descargar()
    tablas = leer_html(html, ahora)
    if tablas["resumen"].empty:
        sys.exit("La página no tiene el formato esperado: no se encontraron recuadros de resumen.")
    filas = guardar(tablas, a.carpeta, ahora)
    print(f"Captura {ahora:%Y-%m-%d %H:%M} UTC guardada: {filas}")


if __name__ == "__main__":
    main()
