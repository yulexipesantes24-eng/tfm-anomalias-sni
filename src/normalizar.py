"""Normaliza nombres de variables, valida la extracción y construye la tabla de versiones (vintages)."""
import re, sys, unicodedata, pathlib
import pandas as pd, numpy as np

def clave(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z]', '', s)

VARIABLES = {  # clave normalizada de la etiqueta -> (variable canónica, unidad)
    'produccion': ('produccion_neta', 'GWh'),
    'importacion': ('importacion', 'GWh'),
    'consumodeenergia': ('consumo_energia', 'GWh'),
    'demandadeenergia': ('demanda_energia_2016_18', 'GWh'),
    'demandadeenergiaelectricagwh': ('demanda_energia_2016_18', 'GWh'),
    'generacionmaximadepotencia': ('generacion_maxima', 'MW'),
    'importacionmaxima': ('importacion_maxima', 'MW'),
    'demandamaximadepotencia': ('demanda_maxima_distribuidoras', 'MW'),
    'exportacionmaxima': ('exportacion_maxima', 'MW'),
    'demandamaxima': ('demanda_maxima_bornes_2016_18', 'MW'),
    'demandamaximadepotenciaenbornesdegeneracionmw': ('demanda_maxima_bornes_2016_18', 'MW'),
    'demandabornesgeneracion': ('demanda_bornes_hora_max', 'MW'),
    'maximaproduccion': ('maxima_produccion', 'MW'),
    'fueloilresiduo': ('fuel_oil_residuo', 'Mgal'),
    'diesel': ('diesel', 'Mgal'),
    'nafta': ('nafta', 'Mgal'),
    'gasnatural': ('gas_natural', 'Mpie3'),
}

def canonica(fila):
    k = clave(fila.variable_original)
    if k == 'exportacion':
        t = clave(fila.titulo)
        return ('exportacion_hora_max', 'MW') if ('maximapotenciagenerada' in t or 'estademanda' in t) else ('exportacion', 'GWh')
    return VARIABLES.get(k, (None, None))

if __name__ == '__main__':
    d = pd.read_csv(sys.argv[1], parse_dates=['mes', 'mes_informe', 'fecha_publicacion'])
    salida = pathlib.Path(sys.argv[2])
    cu = d.apply(canonica, axis=1, result_type='expand'); d['variable'], d['unidad'] = cu[0], cu[1]
    sin = d[d.variable.isna()].variable_original.unique()
    if len(sin): print('Etiquetas sin mapear:', sin)
    d = d.dropna(subset=['variable'])
    # duplicados dentro de un mismo informe (p. ej. filas repetidas en dos páginas)
    d = d.drop_duplicates(['archivo', 'variable', 'mes', 'valor'])
    dup = d.groupby(['archivo', 'variable', 'mes']).valor.nunique()
    conflictos = dup[dup > 1]
    print('Conflictos dentro de un informe:', len(conflictos))
    d = d.drop_duplicates(['archivo', 'variable', 'mes'])
    v = d[['variable', 'unidad', 'mes', 'mes_informe', 'fecha_publicacion', 'fuente_fecha', 'archivo', 'valor', 'valor_texto']]
    v = v.sort_values(['variable', 'mes', 'mes_informe'])
    # revisión respecto a la versión anterior del mismo dato
    v['valor_previo'] = v.groupby(['variable', 'mes']).valor.shift()
    v['revision_pct'] = (v.valor / v.valor_previo - 1) * 100
    v['n_version'] = v.groupby(['variable', 'mes']).cumcount() + 1
    v.to_csv(salida, index=False)
    print(v.groupby('variable').agg(meses=('mes', 'nunique'), desde=('mes', 'min'), hasta=('mes', 'max'),
                                    versiones=('valor', 'size')).to_string())
