"""Extrae la composición de la producción del mes del informe (hidráulica, térmica, no convencional)."""
import re, sys, pathlib, subprocess
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from extraer import mes_informe, fecha_publicacion, num

PAT = {'hidraulica': r'PRODUCCI[OÓ]N HIDR[AÁ]ULICA', 'termica': r'PRODUCCI[OÓ]N T[EÉ]RMICA',
       'no_convencional': r'PRODUCCI[OÓ]N NO CONVENCIONAL'}
NUM = r'(\d{1,3}(?:[ .,]\d{3})*[.,]\d{2}|\d{4}[.,]\d{2})'

if __name__ == '__main__':
    filas = []
    for pdf in sorted(pathlib.Path(sys.argv[1]).glob('*/*.pdf')):
        txt = subprocess.run(['pdftotext', '-layout', str(pdf), '-'], capture_output=True, text=True).stdout
        fpub, ff = fecha_publicacion(txt, pdf)
        fila = dict(archivo=pdf.name, mes=mes_informe(pdf), fecha_publicacion=fpub, fuente_fecha=ff)
        for k, p in PAT.items():
            m = re.search(p + r'\s+' + NUM, txt)
            if m:
                t = m.group(1)
                ingles = bool(re.search(r',\d{3}\.\d{2}$', t)) or bool(re.search(r'^\d{1,3}\.\d{2}$', t) and ',' not in t)
                fila[k] = num(t, ingles)
        filas.append(fila)
    d = pd.DataFrame(filas)
    d['total'] = d[list(PAT)].sum(axis=1, min_count=3)
    d['cuota_hidraulica'] = d.hidraulica / d.total
    d.to_csv(sys.argv[2], index=False)
    print(d.isna().sum()); print(d.describe().to_string())
