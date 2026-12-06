"""Integra las exportaciones anuales de SISDAT BI (ARCONEL), reporte 'Energía Producida', y las contrasta con CENACE.

El archivo exportado no incluye el año: se toma del nombre del archivo y se verifica comparando la producción
hidráulica del SNI con la composición mensual publicada por CENACE."""
import re, sys, pathlib
import numpy as np, pandas as pd

NUM_COLS = ['Energia Bruta (MWh)', 'Consumo Auxiliares Unidades (MWh)', 'Energia Neta (MWh)', 'FUELOIL (gal)',
            'Diesel2 (gal)', 'Nafta (gal)', 'Gas Natural (kpc)', 'Biogas (mpc)', 'Crudo (gal)', 'Residuo (gal)',
            'Bagazo (t)', 'LPG (gal)', 'Energia Entregada Servicio Publico MWh', 'Energia Entregada Servicio No Publico MWh']

def a_numero(s):
    """Las columnas mezclan números ya leídos (punto decimal) y texto con coma decimal ('0,001000')."""
    if s.dtype != object and str(s.dtype) != 'str':
        return s.astype(float)
    t = s.astype(str).str.strip()
    coma = t.str.contains(',', regex=False)
    t = t.where(~coma, t.str.replace('.', '', regex=False).str.replace(',', '.', regex=False))
    return pd.to_numeric(t.replace({'nan': np.nan, '': np.nan}), errors='coerce')

def leer(xlsx):
    anio = int(re.search(r'(20\d{2})', xlsx.name).group(1))
    d = pd.read_excel(xlsx)
    d.columns = [c.strip() for c in d.columns]
    for c in NUM_COLS:
        if c in d: d[c] = a_numero(d[c])
    d.insert(0, 'anio', anio)
    d.insert(1, 'mes', pd.to_datetime(dict(year=anio, month=d['Id Mes'], day=1)))
    d['archivo'] = xlsx.name
    return d

if __name__ == '__main__':
    carpeta, D = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    partes = [leer(f) for f in sorted(carpeta.glob('*.xlsx'))]
    # Control de duplicados: una exportación repetida con otro nombre de archivo tiene la misma huella
    huellas = {}
    for p in partes:
        h = (len(p), round(p['Energia Neta (MWh)'].sum(), 3), tuple(p['Energia Neta (MWh)'].head(50).round(3)))
        huellas.setdefault(h, []).append(int(p.anio.iloc[0]))
    duplicados = {a for anios in huellas.values() if len(anios) > 1 for a in anios}
    if duplicados:
        print('AVISO: estos archivos tienen contenido idéntico y no se usan:', sorted(duplicados))
    # Se conserva el año cuyo contenido coincide con CENACE (se verifica más abajo); los idénticos se descartan
    comp0 = pd.read_csv(D / 'composicion.csv', parse_dates=['mes']).set_index('mes')['hidraulica']
    validas = []
    for p in partes:
        a = int(p.anio.iloc[0])
        if a in duplicados:
            h = p[p['Sistema'].str.strip() == 'S.N.I'].query("`Tipo Central` == 'Hidráulica'").groupby('mes')['Energia Neta (MWh)'].sum() / 1000
            ce = comp0.reindex(h.index)
            if ce.notna().sum() < 6 or np.nanmedian(np.abs(h / ce - 1)) > 0.02:
                continue
        validas.append(p)
    d = pd.concat(validas, ignore_index=True)
    print('Años integrados:', sorted(d.anio.unique()))
    d.to_csv(D / 'sisdat_unidades.csv', index=False)
    sni = d[d['Sistema'].str.strip() == 'S.N.I']
    tipo = (sni.groupby(['mes', 'Tipo Central'])['Energia Neta (MWh)'].sum().unstack(fill_value=0) / 1000)
    tipo.to_csv(D / 'sisdat_sni_por_tipo_gwh.csv')
    central = (sni.groupby(['mes', 'Central', 'Tipo Central'])['Energia Neta (MWh)'].sum() / 1000).rename('gwh').reset_index()
    central.to_csv(D / 'sisdat_sni_por_central_gwh.csv', index=False)
    # Contraste con CENACE
    comp = pd.read_csv(D / 'composicion.csv', parse_dates=['mes']).set_index('mes')
    v = pd.read_csv(D / 'vintages.csv', parse_dates=['mes'])
    imp = v[v.variable == 'importacion'].groupby('mes').valor.median()
    c = pd.DataFrame({'hidraulica_sisdat': tipo.get('Hidráulica'), 'hidraulica_cenace': comp['hidraulica'],
                      'termica_sisdat': tipo.get('Térmica'), 'termica_cenace': comp['termica'],
                      'importacion_sisdat': tipo.get('Interconexión'), 'importacion_cenace': imp}).dropna(how='all')
    c['dif_hidraulica_pct'] = (c.hidraulica_sisdat / c.hidraulica_cenace - 1) * 100
    c['dif_termica_pct'] = (c.termica_sisdat / c.termica_cenace - 1) * 100
    c.to_csv(D / 'contraste_cenace_arconel.csv')
    # Verificación del año: correlación mensual de la hidráulica con el mismo año y con los adyacentes
    print('Verificación del año (correlación de la hidráulica mensual SISDAT vs CENACE):')
    for a in sorted(d.anio.unique()):
        h = tipo.loc[str(a), 'Hidráulica']
        res = {}
        for b in (a - 1, a, a + 1):
            ce = comp['hidraulica'].reindex(pd.date_range(f'{b}-01-01', periods=len(h), freq='MS'))
            if ce.notna().sum() >= 6:
                res[b] = round(np.corrcoef(h.values[ce.notna().values], ce.dropna().values)[0, 1], 3)
        print(a, len(h), 'meses', res)
    print(c[['dif_hidraulica_pct', 'dif_termica_pct']].describe().round(2).to_string())
    print(c.groupby(c.index.year)[['dif_hidraulica_pct', 'dif_termica_pct']].median().round(2).to_string())
