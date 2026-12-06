"""Extracción de las series de 13 meses de los Informes Ejecutivos de Gestión de CENACE (2017-2026).

Cada informe del mes M publica, para cada variable, los valores de M-12 a M. El mes de cada valor
se deduce del mes del informe (nombre de archivo + carpeta) y se contrasta con la cabecera de meses
cuando ésta se puede leer. Salida: una fila por (informe, variable, mes) = tabla de versiones."""
import re, subprocess, sys, pathlib, datetime as dt
import pandas as pd

MESES = {'ene':1,'feb':2,'mar':3,'abr':4,'may':5,'jun':6,'jul':7,'ago':8,'sep':9,'oct':10,'nov':11,'dic':12}
MESES_LARGOS = {m:i for i,m in enumerate(['enero','febrero','marzo','abril','mayo','junio','julio','agosto',
                'septiembre','octubre','noviembre','diciembre'],1)}
NUMTOK = re.compile(r'^-?\d{1,3}(?:[ .,]\d{3})*(?:[.,]\d{1,2})?$|^-?\d+(?:[.,]\d+)?$')
LABEL_NUM = re.compile(r'^(.*?[A-Za-zÁÉÍÓÚáéíóúñ)\.\*])\s+(-?\d{1,3}(?:[ .,]\d{3})*(?:[.,]\d{1,2})?|-?\d+(?:[.,]\d+)?)$')
MES_RE = re.compile(r'\b(Ene|Feb|Mar|Abr|May|Jun|Jul|Ago|Sep|Oct|Nov|Dic)\.?\s?-?\s?(\d{2})\b', re.I)
TITULO = re.compile(r'(PRODUCCI[OÓ]N NETA|COMPOSICI[OÓ]N|GENERACI[OÓ]N M[AÁ]XIMA|CONSUMO DE ENERG|DEMANDA M[AÁ]XIMA|'
                    r'M[AÁ]XIMA POTENCIA|COMBUSTIBLES|DEMANDA DE ENERG)', re.I)

def num(s, ingles=False):
    """Convierte un número del informe. Formato español: 2.659 / 37,27. Formato inglés (2017): 2,038 / 1 587.8."""
    s = s.replace(' ', '')
    if ingles:
        return float(s.replace(',', ''))
    return float(s.replace('.', '').replace(',', '.'))

def formato_ingles(filas_txt):
    """Un informe usa formato inglés si sus filas de valores tienen más 'd,ddd' / 'd.d' que 'd.ddd' / 'd,dd'."""
    t = ' '.join(filas_txt)
    ing = len(re.findall(r'\b\d{1,3},\d{3}\b(?![.,]\d)', t)) + len(re.findall(r'\d \d{3}\.\d\b', t))
    esp = len(re.findall(r'\b\d{1,3}\.\d{3}\b(?!,\d{3})', t)) + len(re.findall(r'\d,\d{1,2}\b', t))
    return ing > esp

def mes_informe(pdf):
    m = re.search(r'(Ene|Feb|Mar|Abr|May|Jun|Jul|Ago|Sep|Oct|Nov|Dic)', pdf.name, re.I)
    return pd.Timestamp(int(pdf.parent.name), MESES[m.group(1).lower()], 1)

def fecha_publicacion(txt, pdf):
    pats = [(r'[Pp]ublicaci[oó]n:?\s*(\d{4})-(\d{1,2})-(\d{1,2})', 'ymd'),
            (r'[Pp]ublicaci[oó]n:?\s*(\d{1,2})/(\d{1,2})/(\d{4})', 'dmy'),
            (r'[Pp]ublicaci[oó]n:?\s*(\d{1,2}) de (\w+) de (\d{4})', 'dMy')]
    for p, f in pats:
        m = re.search(p, txt)
        if not m: continue
        a, b, c = m.groups()
        try:
            if f == 'ymd': return dt.date(int(a), int(b), int(c)), 'portada'
            if f == 'dmy': return dt.date(int(c), int(b), int(a)), 'portada'
            if b.lower() in MESES_LARGOS: return dt.date(int(c), MESES_LARGOS[b.lower()], int(a)), 'portada'
        except ValueError: pass
    info = subprocess.run(['pdfinfo', str(pdf)], capture_output=True, text=True).stdout
    m = re.search(r'CreationDate:\s+\w+ (\w+)\s+(\d+) [\d:]+ (\d{4})', info)
    if m:
        return dt.datetime.strptime(f"{m.group(3)} {m.group(1)} {m.group(2)}", '%Y %b %d').date(), 'metadatos_pdf'
    return None, 'desconocida'

def es_texto(l):
    l = l.strip()
    return bool(l) and not re.search(r'\d', l) and len(l) < 60

def partir(linea):
    """Devuelve (etiqueta, [números]) si la línea termina en una fila de valores."""
    toks = [t for t in re.split(r'\s{2,}', linea.strip()) if t]
    nums = []
    while toks and NUMTOK.match(toks[-1]):
        nums.insert(0, toks.pop())
    if toks:
        m = LABEL_NUM.match(toks[-1])
        if m:
            toks[-1] = m.group(1); nums.insert(0, m.group(2))
    return ' '.join(toks).strip(' *:'), nums

def extraer(pdf):
    txt = subprocess.run(['pdftotext', '-layout', str(pdf), '-'], capture_output=True, text=True).stdout
    fpub, ffuente = fecha_publicacion(txt, pdf)
    mfin = mes_informe(pdf)
    meses = [mfin - pd.DateOffset(months=12 - i) for i in range(13)]
    lineas = txt.splitlines()
    filas, brutas, titulo, avisos = [], [], None, []
    for i, l in enumerate(lineas):
        if TITULO.search(l) and not re.search(r'\d{2,}', l):
            titulo = re.sub(r'\s+', ' ', l.strip())
        hdr = MES_RE.findall(l)
        if len(hdr) >= 12:
            ult = pd.Timestamp(2000 + int(hdr[-1][1]), MESES[hdr[-1][0].lower()], 1)
            if ult != mfin: avisos.append(f'cabecera termina en {ult:%Y-%m}, se esperaba {mfin:%Y-%m}')
            continue
        etiqueta, nums = partir(l)
        if len(nums) != 13: continue
        if not etiqueta:
            prev = next((lineas[j] for j in range(i-1, max(i-3, -1), -1) if lineas[j].strip()), '')
            nxt = next((lineas[j] for j in range(i+1, min(i+3, len(lineas))) if lineas[j].strip()), '')
            etiqueta = ' '.join(x.strip() for x in (prev, nxt) if es_texto(x))
        elif i + 1 < len(lineas) and es_texto(lineas[i+1]) and lineas[i+1].strip().endswith(')'):
            etiqueta += ' ' + lineas[i+1].strip()
        if not re.search(r'[A-Za-zÁÉÍÓÚ]{3,}', etiqueta):
            avisos.append(f'fila sin etiqueta en línea {i}'); continue
        brutas.append((titulo, re.sub(r'\s+', ' ', etiqueta), nums))
    ingles = formato_ingles([' '.join(n) for _, _, n in brutas])
    for titulo, etiqueta, nums in brutas:
        for mes, v in zip(meses, nums):
            filas.append(dict(archivo=pdf.name, mes_informe=mfin, fecha_publicacion=fpub, fuente_fecha=ffuente,
                              formato='ingles' if ingles else 'espanol', titulo=titulo, variable_original=etiqueta,
                              mes=mes, valor=num(v, ingles), valor_texto=v))
    return filas, avisos

if __name__ == '__main__':
    raiz, salida = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    todas, log = [], []
    for pdf in sorted(raiz.glob('*/*.pdf')):
        f, av = extraer(pdf); todas += f
        log.append(dict(archivo=f'{pdf.parent.name}/{pdf.name}', observaciones=len(f),
                        filas=len(f)//13, avisos='; '.join(sorted(set(av)))))
    pd.DataFrame(todas).to_csv(salida, index=False)
    pd.DataFrame(log).to_csv(salida.with_name('log_extraccion.csv'), index=False)
