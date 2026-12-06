"""Detección de anomalías (STL+MAD, Isolation Forest, LOF) y evaluación en tiempo real sobre versiones publicadas.

Modo retrospectivo: serie consolidada (mediana de versiones), STL sobre todo el periodo.
Modo tiempo real: para cada informe t, solo se usan los valores publicados hasta la fecha de publicación de t;
STL, la escala robusta y los modelos se reajustan con esa información y se puntúa únicamente el mes t."""
import sys, pathlib, json, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.seasonal import STL
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
warnings.filterwarnings('ignore')

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path('data')
# Variables de alerta: nombre -> dirección de riesgo (+1 = aumento es riesgo, -1 = descenso es riesgo)
ALERTA = {'produccion_dia': -1, 'cuota_hidraulica': -1, 'cuota_importacion': +1,
          'liquidos_dia': +1, 'gas_dia': +1}
CONTEXTO = ['consumo_dia', 'demanda_maxima_distribuidoras']  # se describen, no generan alertas
RACIONAMIENTOS = [('R1', '2023-10-27', '2023-12-16'), ('R2', '2024-04-16', '2024-04-30'),
                  ('R3', '2024-09-23', '2024-12-20')]
# Escenario alternativo: R3 empieza con el primer apagón nacional nocturno del 18-09-2024
RACIONAMIENTOS_ALT = [('R1', '2023-10-27', '2023-12-16'), ('R2', '2024-04-16', '2024-04-30'),
                      ('R3', '2024-09-18', '2024-12-20')]

def panel(vint, comp):
    """Construye las variables derivadas a partir de una tabla de valores (variable, mes, valor)."""
    w = vint.pivot_table(index='mes', columns='variable', values='valor', aggfunc='last')
    c = comp.set_index('mes')
    w = w.join(c[['hidraulica', 'termica', 'no_convencional', 'cuota_hidraulica']], how='outer')
    dias = w.index.days_in_month
    out = pd.DataFrame(index=w.index)
    out['produccion_dia'] = np.log(w['produccion_neta'] / dias)
    out['cuota_hidraulica'] = w['cuota_hidraulica']
    out['cuota_importacion'] = w['importacion'] / (w['produccion_neta'] + w['importacion'])
    out['liquidos_dia'] = np.log1p((w['diesel'] + w['fuel_oil_residuo'] + w['nafta'].fillna(0)) / dias * 30)
    out['gas_dia'] = w['gas_natural'] / dias
    out['consumo_dia'] = np.log(w['consumo_energia'] / dias)
    out['demanda_maxima_distribuidoras'] = w['demanda_maxima_distribuidoras']
    return out.loc['2017-04-01':]

def stl_z(s, seasonal=13, ref_hasta=None):
    """Residuo STL robusto estandarizado con mediana y MAD (calculadas hasta ref_hasta)."""
    s = s.copy(); faltan = s.isna()
    s = s.interpolate(limit_direction='both')
    r = STL(s, period=12, seasonal=seasonal, robust=True).fit().resid
    base = r if ref_hasta is None else r.loc[:ref_hasta]
    base = base[~faltan.reindex(base.index)]
    mad = 1.4826 * np.median(np.abs(base - np.median(base)))
    z = (r - np.median(base)) / mad
    z[faltan] = np.nan
    return z

def matriz_z(p, seasonal=13, ref_hasta=None):
    return pd.DataFrame({v: stl_z(p[v], seasonal, ref_hasta) * sgn for v, sgn in ALERTA.items()})

def consolidado(v):
    """Valor de referencia de cada (variable, mes): mediana de las versiones publicadas."""
    return v.groupby(['variable', 'mes'], as_index=False).valor.median()

def informes_publicados(v, comp):
    a = v[['mes_informe', 'fecha_publicacion']].drop_duplicates('mes_informe')
    b = comp[['mes', 'fecha_publicacion']].rename(columns={'mes': 'mes_informe'})
    i = pd.concat([a, b]).sort_values('fecha_publicacion').drop_duplicates('mes_informe')
    return i.dropna().sort_values('mes_informe')

def residuos_tiempo_real(v, comp, seasonal=13, desde='2019-04-01', transformar=None):
    """Para cada informe t: STL ajustado con lo publicado hasta su fecha, sin el mes t; residuo = error de predicción a un paso."""
    filas = []
    for _, inf in informes_publicados(v, comp).iterrows():
        t, f = inf.mes_informe, inf.fecha_publicacion
        if t < pd.Timestamp(desde): continue
        vv = v[v.fecha_publicacion <= f].sort_values('fecha_publicacion')
        cc = comp[comp.fecha_publicacion <= f]
        p = panel(vv.groupby(['variable', 'mes'], as_index=False).last(), cc).loc[:t]
        if t not in p.index: continue
        fila = dict(mes=t, fecha_publicacion=f)
        for var in ALERTA:
            s = p[var]
            if pd.isna(s.loc[t]): fila[var] = np.nan; continue
            hist = s.loc[:t - pd.DateOffset(months=1)].interpolate(limit_direction='both')
            fit = STL(hist, period=12, seasonal=seasonal, robust=True).fit()
            # Predicción a un paso: tendencia del último mes conocido + componente estacional del mismo mes un año antes
            pred = fit.trend.iloc[-1] + fit.seasonal.iloc[-12]
            fila[var] = s.loc[t] - pred
        filas.append(fila)
    return pd.DataFrame(filas).set_index('mes')

def escala_robusta(x, piso_frac=0.25):
    """Mediana y escala MAD; la escala tiene un piso (fracción de la desviación típica) para series con muchos ceros."""
    x = x.dropna()
    med = np.median(x); mad = 1.4826 * np.median(np.abs(x - med))
    return med, max(mad, piso_frac * np.std(x))

def tiempo_real(R, z_umbral=3.5, z_pers=2.0, pct=97.5, k=10, burn_in=12, piso_frac=0.25):
    """Convierte los residuos en tiempo real en puntuaciones y alertas usando solo meses anteriores."""
    meses = R.index
    Z = pd.DataFrame(index=meses, columns=list(ALERTA), dtype=float)
    for i, t in enumerate(meses):
        if i < burn_in: continue
        for var, sgn in ALERTA.items():
            med, esc = escala_robusta(R[var].iloc[:i], piso_frac)
            Z.loc[t, var] = sgn * (R[var].iloc[i] - med) / esc
    filas = []
    for i, t in enumerate(meses):
        if i < 2 * burn_in: continue  # los modelos multivariantes necesitan historia de puntuaciones
        zt, zp = Z.loc[t], Z.iloc[i - 1]
        vars_ = [c for c in ALERTA if zt[c] > z_umbral or (zt[c] > z_pers and zp[c] > z_pers)]
        X = Z.iloc[burn_in:i + 1].fillna(0)
        tr, te = X.iloc[:-1], X.iloc[[-1]]
        iso = IsolationForest(n_estimators=200, random_state=0).fit(tr)
        s_tr, s_te = -iso.score_samples(tr), -iso.score_samples(te)[0]
        lof = LocalOutlierFactor(n_neighbors=min(k, len(tr) - 1), novelty=True).fit(tr)
        l_tr, l_te = -lof.negative_outlier_factor_, -lof.score_samples(te)[0]
        filas.append(dict(mes=t, fecha_publicacion=R.loc[t, 'fecha_publicacion'], stl=bool(vars_),
                          stl_variables=','.join(vars_), iforest=bool(s_te > np.percentile(s_tr, pct)),
                          lof=bool(l_te > np.percentile(l_tr, pct)), iforest_score=s_te, lof_score=l_te,
                          **{f'z_{c}': zt[c] for c in ALERTA}))
    return pd.DataFrame(filas), Z

def linea_base(v, comp, rt, pct=95):
    """Regla simple sin modelos: cuota hidráulica publicada por debajo de su percentil 5 histórico para ese mes
    del año, o cuota de importación por encima de su percentil 95 histórico."""
    out = []
    for _, r in rt.iterrows():
        f, t = r.fecha_publicacion, r.mes
        vv = v[v.fecha_publicacion <= f].sort_values('fecha_publicacion')
        p = panel(vv.groupby(['variable', 'mes'], as_index=False).last(), comp[comp.fecha_publicacion <= f]).loc[:t]
        h = p.loc[:t - pd.DateOffset(months=1)]
        mismo_mes = h[h.index.month == t.month]['cuota_hidraulica']
        hid = p.loc[t, 'cuota_hidraulica'] < mismo_mes.min() if len(mismo_mes) else False
        imp = p.loc[t, 'cuota_importacion'] > np.nanpercentile(h['cuota_importacion'], pct)
        out.append(bool(hid or imp))
    return out

def evaluar(rt, metodo, ventana_meses=6, desde='2023-01-01'):
    """Métricas por evento: acierto si hay alerta publicada en los 6 meses previos al inicio del racionamiento."""
    a = rt[rt[metodo]]
    res = []
    for nombre, ini, fin in RACIONAMIENTOS:
        ini, fin = pd.Timestamp(ini), pd.Timestamp(fin)
        previas = a[(a.fecha_publicacion < ini) & (a.fecha_publicacion >= ini - pd.DateOffset(months=ventana_meses))]
        for _, i2, f2 in RACIONAMIENTOS:  # una alerta emitida durante un racionamiento anterior no anticipa el siguiente
            if pd.Timestamp(f2) < ini:
                previas = previas[~previas.fecha_publicacion.between(pd.Timestamp(i2), pd.Timestamp(f2) + pd.DateOffset(months=1))]
        res.append(dict(metodo=metodo, evento=nombre, detectado=len(previas) > 0,
                        antelacion_dias=(ini - previas.fecha_publicacion.min()).days if len(previas) else np.nan,
                        primera_alerta_mes=previas.mes.min() if len(previas) else pd.NaT))
    def en_ventana(fecha):
        return any(pd.Timestamp(i) - pd.DateOffset(months=ventana_meses) <= fecha <= pd.Timestamp(f) + pd.DateOffset(months=1)
                   for _, i, f in RACIONAMIENTOS)
    fuera = a[~a.fecha_publicacion.apply(en_ventana).astype(bool)] if len(a) else a
    meses_fuera = rt[~rt.fecha_publicacion.apply(en_ventana).astype(bool)]
    resumen = dict(metodo=metodo, eventos_detectados=sum(r['detectado'] for r in res),
                   falsas_alarmas_total=len(fuera), meses_sin_evento=len(meses_fuera),
                   tasa_falsas_alarmas=len(fuera) / max(len(meses_fuera), 1),
                   falsas_2019_2022=int((fuera.mes < '2023-01-01').sum()),
                   falsas_2025_2026=int((fuera.mes >= '2025-01-01').sum()))
    return pd.DataFrame(res), resumen

if __name__ == '__main__':
    v = pd.read_csv(D / 'vintages.csv', parse_dates=['mes', 'mes_informe', 'fecha_publicacion'])
    comp = pd.read_csv(D / 'composicion.csv', parse_dates=['mes', 'fecha_publicacion'])
    p = panel(consolidado(v), comp); p.to_csv(D / 'panel_consolidado.csv')
    matriz_z(p, ref_hasta='2022-12-01').to_csv(D / 'z_retrospectivo.csv')
    R = residuos_tiempo_real(v, comp); R.to_csv(D / 'residuos_tiempo_real.csv')
    rt, Z = tiempo_real(R)
    rt['base'] = linea_base(v, comp, rt)
    rt.to_csv(D / 'alertas_tiempo_real.csv', index=False)
    ev, res = [], []
    for m in ['stl', 'iforest', 'lof', 'base']:
        e, r = evaluar(rt, m); ev.append(e); res.append(r)
    pd.concat(ev).to_csv(D / 'evaluacion_eventos.csv', index=False)
    pd.DataFrame(res).to_csv(D / 'evaluacion_resumen.csv', index=False)
    print(pd.concat(ev).to_string()); print(pd.DataFrame(res).to_string())
