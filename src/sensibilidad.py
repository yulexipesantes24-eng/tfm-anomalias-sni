"""Análisis de sensibilidad de la evaluación en tiempo real a parámetros y umbrales, y efecto del retraso de publicación."""
import sys, pathlib, itertools
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from detectar import residuos_tiempo_real, tiempo_real, evaluar, linea_base

D = pathlib.Path(sys.argv[1])
v = pd.read_csv(D / 'vintages.csv', parse_dates=['mes', 'mes_informe', 'fecha_publicacion'])
comp = pd.read_csv(D / 'composicion.csv', parse_dates=['mes', 'fecha_publicacion'])
filas = []
for seasonal in [7, 13, 21]:
    R = residuos_tiempo_real(v, comp, seasonal=seasonal)
    for z, pct, k, piso in itertools.product([2.5, 3.0, 3.5], [90, 95, 97.5], [5, 10, 20], [0.1, 0.25]):
        if (seasonal != 13) and (pct, k, piso) != (97.5, 10, 0.25):
            continue  # la ventana estacional se varía solo con el resto de parámetros por defecto
        rt, _ = tiempo_real(R, z_umbral=z, pct=pct, k=k, piso_frac=piso)
        for escenario in ['publicacion', 'fin_de_mes']:
            r2 = rt.copy()
            if escenario == 'fin_de_mes':
                r2['fecha_publicacion'] = r2.mes + pd.offsets.MonthEnd(0)
            for m in ['stl', 'iforest', 'lof']:
                for ventana in [3, 6, 9]:
                    ev, res = evaluar(r2, m, ventana_meses=ventana)
                    filas.append(dict(seasonal=seasonal, z_umbral=z, percentil=pct, k_lof=k, piso_escala=piso,
                                      escenario=escenario, ventana_meses=ventana, **res,
                                      **{f'{e.evento}_detectado': e.detectado for e in ev.itertuples()},
                                      **{f'{e.evento}_antelacion': e.antelacion_dias for e in ev.itertuples()}))
s = pd.DataFrame(filas).drop_duplicates()
s.to_csv(D / 'sensibilidad.csv', index=False)
base = s[(s.ventana_meses == 6)]
print(base.groupby(['metodo', 'escenario'])[['eventos_detectados', 'tasa_falsas_alarmas']].describe().round(2).to_string())
