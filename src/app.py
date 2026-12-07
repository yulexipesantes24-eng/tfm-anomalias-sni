"""Dashboard (Plotly Dash) del TFM, en dos pestañas.

  Vigilancia: para cualquier persona. Estado actual, resumen desde la última visita, señal con umbrales, bitácora y
              comprobaciones de los datos. Usa las capturas del portal de CENACE (data/portal).
  Estudio:    detalle técnico del análisis retrospectivo con los informes mensuales (2017-2026).

Ejecutar desde la carpeta del proyecto:  python src/app.py data/procesado data/portal   ->  http://127.0.0.1:8050"""
import sys, pathlib
import pandas as pd, numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, dash_table, Input, Output, State, Patch, no_update

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from detectar import RACIONAMIENTOS
# para la vigilancia (serie larga desde 2001) se añade el racionamiento de 2009-2010 (R0)
RAC_TODOS = [('R0', '2009-11-05', '2010-01-20')] + list(RACIONAMIENTOS)
import situacion as sit

D = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path('data/procesado')
panel = pd.read_csv(D / 'panel_consolidado.csv', parse_dates=['mes'], index_col='mes')
rt = pd.read_csv(D / 'alertas_tiempo_real.csv', parse_dates=['mes', 'fecha_publicacion'])
vint = pd.read_csv(D / 'vintages.csv', parse_dates=['mes', 'fecha_publicacion'])
comp = pd.read_csv(D / 'composicion.csv', parse_dates=['mes', 'fecha_publicacion']).set_index('mes').sort_index()
centrales = pd.read_csv(D / 'sisdat_sni_por_central_gwh.csv', parse_dates=['mes'])
hid = centrales[centrales['Tipo Central'] == 'Hidráulica'].pivot_table(index='mes', columns='Central', values='gwh', aggfunc='sum')
REF = hid.loc['2019':'2022'].groupby(hid.loc['2019':'2022'].index.month).median()  # mediana por mes del año
PRINCIPALES = hid.sum().nlargest(8).index.tolist()
sens = pd.read_csv(D / 'sensibilidad.csv') if (D / 'sensibilidad.csv').exists() else None
PORTAL = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else D.parent / 'portal'  # capturas diarias del portal

MES_ES = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic']
AZUL, NARANJA, GRIS_TXT = '#257de0', '#f47230', '#666'
METODOS = {'stl': 'STL + MAD', 'iforest': 'Isolation Forest', 'lof': 'LOF', 'base': 'Regla simple'}
NOMBRE_VAR = {'produccion_neta': 'Producción neta (GWh)', 'importacion': 'Importación (GWh)',
              'consumo_energia': 'Consumo de energía (GWh)', 'exportacion': 'Exportación (GWh)',
              'diesel': 'Diésel (millones de galones)', 'fuel_oil_residuo': 'Fuel oil y residuo (millones de galones)',
              'nafta': 'Nafta (millones de galones)', 'gas_natural': 'Gas natural (millones de pies cúbicos)',
              'generacion_maxima': 'Generación máxima de potencia (MW)', 'importacion_maxima': 'Importación máxima (MW)',
              'exportacion_maxima': 'Exportación máxima (MW)', 'demanda_maxima_distribuidoras': 'Demanda máxima de distribuidoras (MW)',
              'demanda_bornes_hora_max': 'Demanda en bornes a la hora de máxima producción (MW)',
              'maxima_produccion': 'Máxima producción (MW)', 'exportacion_hora_max': 'Exportación a la hora de máxima producción (MW)',
              'demanda_energia_2016_18': 'Demanda de energía, formato 2016-2018 (GWh)',
              'demanda_maxima_bornes_2016_18': 'Demanda máxima en bornes, formato 2016-2018 (MW)'}

def mes_txt(f):
    return f'{MES_ES[f.month - 1]} {f.year}'

def fecha_txt(f):
    return f'{f.day} {MES_ES[f.month - 1]} {f.year}'

def eje_meses(fig, inicio, fin, cada=3):
    """Etiquetas de meses en español cada `cada` meses (ene 2024, abr 2024...)."""
    marcas = pd.date_range(pd.Timestamp(inicio).to_period('Q').start_time, fin, freq=f'{cada}MS')
    fig.update_xaxes(tickvals=marcas, ticktext=[f'{MES_ES[m.month - 1]}<br>{m.year}' for m in marcas],
                     range=[inicio, fin], showgrid=True, gridcolor='#f0f0f0')

def sombrear(fig):
    for n, i, f in RACIONAMIENTOS:
        fig.add_vrect(x0=i, x1=f, fillcolor='#e6e6e6', line_width=0, layer='below',
                      annotation_text=f'{n}', annotation_position='top left', annotation_font_size=11)

# Series en unidades naturales (las transformaciones logarítmicas solo se usan dentro del cálculo)
dias = panel.index.days_in_month
SERIES = {
    'cuota_hidraulica': ('Cuota hidráulica de la producción', '%', panel['cuota_hidraulica'] * 100, 'descenso'),
    'cuota_importacion': ('Importación sobre el total de energía', '%', panel['cuota_importacion'] * 100, 'aumento'),
    'liquidos_dia': ('Consumo de combustibles líquidos (diésel + fuel oil + nafta)', 'millones de galones al mes',
                     np.expm1(panel['liquidos_dia']) * dias / 30, 'aumento'),
    'gas_dia': ('Consumo de gas natural', 'millones de pies cúbicos al mes', panel['gas_dia'] * dias, 'aumento'),
    'produccion_dia': ('Producción neta de energía', 'GWh al mes', np.exp(panel['produccion_dia']) * dias, 'descenso'),
}

def guia(fig, y=False):
    """Línea de guía punteada que sigue al ratón (de arriba abajo de la gráfica) para leer con precisión la fecha
    o el mes que se está mirando. Se aplica a todas las gráficas."""
    picos = dict(showspikes=True, spikemode='across', spikesnap='cursor', spikedash='dot', spikecolor='#191919',
                 spikethickness=1)
    fig.update_xaxes(**picos)
    if y:
        fig.update_yaxes(**picos)
    fig.update_layout(spikedistance=-1, hoverdistance=100)
    return fig

def fig_cronologia(fecha_ref):
    fig = go.Figure()
    nombres = list(METODOS.values())
    for m, nombre in METODOS.items():
        a = rt[rt[m]]
        x = a['fecha_publicacion'] if fecha_ref == 'publicacion' else a['mes'] + pd.offsets.MonthEnd(0)
        if len(a):
            cd = np.stack([a['mes'].apply(mes_txt), a['fecha_publicacion'].apply(fecha_txt),
                           a['stl_variables'].fillna('').str.replace('_', ' ').replace('', '-')], axis=1)
            fig.add_scatter(x=x, y=[nombre] * len(a), mode='markers', name=nombre, customdata=cd,
                            marker=dict(size=11, color=AZUL if m == 'stl' else NARANJA, line=dict(color='white', width=1.5)),
                            hovertemplate='<b>%{y}</b><br>Datos del mes: %{customdata[0]}<br>'
                                          'Informe publicado el: %{customdata[1]}<br>Variables: %{customdata[2]}<extra></extra>')
        else:
            fig.add_annotation(x=pd.Timestamp('2023-12-01'), y=nombre, text='sin alertas en todo el periodo',
                               showarrow=False, font=dict(color=GRIS_TXT, size=12))
    sombrear(fig)
    fig.update_yaxes(categoryorder='array', categoryarray=nombres[::-1], type='category', range=[-0.5, 3.6])
    eje_meses(fig, '2021-04-01', '2026-12-31', cada=3)
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=40), showlegend=False, plot_bgcolor='white',
                      xaxis_title='Fecha en que la alerta estuvo disponible' if fecha_ref == 'publicacion'
                      else 'Último día del mes al que corresponden los datos')
    return guia(fig)

def fig_serie(var):
    titulo, unidad, y, riesgo = SERIES[var]
    fig = go.Figure()
    sombrear(fig)
    fig.add_scatter(x=y.index, y=y, mode='lines', line=dict(color=AZUL, width=2), name='Valor mensual',
                    customdata=[mes_txt(m) for m in y.index],
                    hovertemplate='%{customdata}: %{y:,.1f} ' + unidad + '<extra></extra>')
    a = rt[rt.stl_variables.fillna('').str.contains(var)]
    fig.add_scatter(x=a.mes, y=y.reindex(a.mes), mode='markers', name='Mes señalado como atípico (STL)',
                    marker=dict(size=11, color=NARANJA, line=dict(color='white', width=1.5)),
                    customdata=np.stack([a.mes.apply(mes_txt), a.fecha_publicacion.apply(fecha_txt)], axis=1)
                    if len(a) else None,
                    hovertemplate='%{customdata[0]}: %{y:,.1f} ' + unidad +
                                  '<br>Alerta disponible el %{customdata[1]}<extra></extra>')
    eje_meses(fig, '2017-04-01', '2026-11-30', cada=6)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=40), plot_bgcolor='white',
                      title=dict(text=f'{titulo} ({unidad}). Se considera riesgo un {riesgo}.', font=dict(size=13)),
                      legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'),
                      yaxis=dict(title=unidad, gridcolor='#eee'))
    return guia(fig)

def fig_composicion():
    c = comp.loc['2017-04-01':]
    fig = go.Figure()
    sombrear(fig)
    cd = np.stack([[mes_txt(m) for m in c.index], c.fecha_publicacion.apply(fecha_txt)], axis=1)
    fig.add_scatter(x=c.index, y=c.hidraulica, name='Hidráulica', mode='lines', line=dict(color=AZUL, width=2),
                    customdata=cd, hovertemplate='%{customdata[0]}: %{y:,.0f} GWh<br>Publicado el %{customdata[1]}'
                                                 '<extra>Hidráulica</extra>')
    fig.add_scatter(x=c.index, y=c.termica, name='Térmica', mode='lines', line=dict(color=NARANJA, width=2),
                    customdata=cd, hovertemplate='%{customdata[0]}: %{y:,.0f} GWh<extra>Térmica</extra>')
    eje_meses(fig, '2017-04-01', '2026-11-30', cada=6)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=40), plot_bgcolor='white',
                      legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'),
                      yaxis=dict(title='GWh al mes', gridcolor='#eee'))
    return guia(fig)

def fig_centrales(mes):
    m = pd.Timestamp(mes)
    dev = (hid.loc[m, PRINCIPALES] - REF.loc[m.month, PRINCIPALES]).sort_values()
    fig = go.Figure(go.Bar(x=dev.values, y=dev.index, orientation='h',
                           marker_color=[NARANJA if x < 0 else AZUL for x in dev.values],
                           customdata=np.stack([hid.loc[m, dev.index].values, REF.loc[m.month, dev.index].values], axis=1),
                           hovertemplate='<b>%{y}</b><br>Producción del mes: %{customdata[0]:,.0f} GWh<br>'
                                         'Lo normal para ese mes: %{customdata[1]:,.0f} GWh<br>'
                                         'Diferencia: %{x:+,.0f} GWh<extra></extra>'))
    fig.add_vline(x=0, line_color='#999')
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=50), plot_bgcolor='white',
                      xaxis=dict(title='GWh por debajo (naranja) o por encima (azul) de lo normal para ese mes',
                                 gridcolor='#eee', zeroline=False),
                      title=dict(text=f'Centrales hidráulicas principales en {mes_txt(m)}', font=dict(size=13)))
    return guia(fig)

def fig_versiones(var, mes):
    x = vint[(vint.variable == var) & (vint.mes == pd.Timestamp(mes))].sort_values('fecha_publicacion')
    unidad = x.unidad.iloc[0] if len(x) else ''
    fig = go.Figure(go.Scatter(x=x.fecha_publicacion, y=x.valor, mode='lines+markers', line=dict(color=AZUL, shape='hv'),
                               marker=dict(size=9), customdata=np.stack([x.fecha_publicacion.apply(fecha_txt), x.archivo], axis=1)
                               if len(x) else None,
                               hovertemplate='Publicado el %{customdata[0]}<br>Valor: %{y} ' + unidad +
                                             '<br>Informe: %{customdata[1]}<extra></extra>'))
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=40), plot_bgcolor='white',
                      title=dict(text=f'Valor publicado para {mes_txt(pd.Timestamp(mes))} en cada informe sucesivo',
                                 font=dict(size=13)),
                      xaxis=dict(title='Fecha de publicación del informe', gridcolor='#f0f0f0'),
                      yaxis=dict(title=unidad, gridcolor='#eee'))
    if len(x):
        ini = x.fecha_publicacion.min() - pd.Timedelta(days=20); fin = x.fecha_publicacion.max() + pd.Timedelta(days=20)
        eje_meses(fig, ini, fin, cada=2)
    return guia(fig)

def tabla_sensibilidad():
    if sens is None:
        return html.P('Ejecute src/sensibilidad.py para ver esta vista.')
    x = sens[(sens.ventana_meses == 6)].groupby(['metodo', 'escenario']).agg(
        configuraciones=('eventos_detectados', 'size'), eventos_mediana=('eventos_detectados', 'median'),
        eventos_min=('eventos_detectados', 'min'), eventos_max=('eventos_detectados', 'max'),
        falsas_mediana=('tasa_falsas_alarmas', 'median')).reset_index()
    x['orden'] = x.metodo.map({'stl': 0, 'base': 1, 'iforest': 2, 'lof': 3})
    x = x.sort_values(['orden', 'escenario'], ascending=[True, False]).drop(columns='orden')
    x['metodo'] = x.metodo.map(METODOS)
    x['escenario'] = x.escenario.map({'publicacion': 'Fecha de publicación', 'fin_de_mes': 'Cierre del mes'})
    x['eventos_mediana'] = x.eventos_mediana.astype(int)
    x['falsas_mediana'] = (x.falsas_mediana * 100).round(0).astype(int).astype(str) + ' %'
    cab = ['Método', 'Fecha de referencia', 'Configuraciones probadas', 'Racionamientos anticipados (mediana, de 3)',
           'Mínimo', 'Máximo', 'Meses sin racionamiento con falsa alarma (mediana)']
    estilo = {'padding': '6px 10px', 'borderBottom': '1px solid #eee', 'textAlign': 'left'}
    return html.Table([html.Tr([html.Th(c, style=estilo) for c in cab])] +
                      [html.Tr([html.Td(v, style=estilo) for v in r]) for r in x.itertuples(index=False)],
                      style={'borderCollapse': 'collapse', 'fontSize': '14px'})

def ayuda(pregunta, lectura):
    return html.Div([html.P([html.B('Qué responde: '), pregunta], style={'margin': '2px 0'}),
                     html.P([html.B('Cómo leerla: '), lectura], style={'margin': '2px 0'})],
                    style={'color': '#444', 'fontSize': '14px', 'background': '#f7f7f7', 'padding': '8px 12px',
                           'borderRadius': '6px', 'marginBottom': '6px'})


# ---------------------------------------------------------------- Vigilancia (capturas del portal de CENACE)
_tipo = D / 'sisdat_sni_por_tipo_gwh.csv'
SISDAT_TIPO = pd.read_csv(_tipo, parse_dates=['mes'], index_col='mes') if _tipo.exists() else None
MENSUAL = sit.mensual_historico(panel, comp, SISDAT_TIPO)
CAMBIO_DETECTADO = sit.detectar_regimenes(MENSUAL['cuota_hidraulica'])
sit.CAMBIOS_REGIMEN = [sit.regimen_desde(CAMBIO_DETECTADO)] if CAMBIO_DETECTADO is not None else []
COMPOSICION = sit.composicion_mensual(panel, comp, SISDAT_TIPO)
COLOR_FUENTE = {'Hidráulica': '#257de0', 'Térmica': '#f47230', 'No convencional': '#00b894', 'Importación': '#6a4ce2'}
ESTADO = {'verde': ('#0aac23', '✓', '#ffffff'), 'ambar': ('#fbb315', '▲', '#0b0b0b'),
          'rojo': ('#dc3c3d', '✕', '#ffffff'), 'gris': ('#9c9c9c', '–', '#ffffff')}
LINEA_AMBAR, LINEA_ROJO = '#c98a00', '#dc3c3d'

def num_es(x, dec=1):
    return f'{x:,.{dec}f}'.replace(',', ' ').replace('.', ',').replace('-', '−')

def chip(estado, texto=None):
    color, icono, tinta = ESTADO[estado]
    return html.Span(f'{icono} {texto or sit.ESTADOS[estado]}', style={
        'background': color, 'color': tinta, 'padding': '2px 10px', 'borderRadius': '12px',
        'fontSize': '13px', 'fontWeight': '600', 'whiteSpace': 'nowrap'})

def datos_portal():
    t = sit.leer_capturas(PORTAL)
    e = sit.energias_diarias(t['resumen']) if len(t['resumen']) else pd.DataFrame()
    return t, e

def frase_estado(var, fila, escala):
    nombre, direccion = sit.VARIABLES[var]
    periodo = 'de los últimos 7 días' if escala == 'diaria' else 'del mes'
    mes = sit.MES_ES[fila.name.month - 1]
    if fila.estado == 'gris':
        return f'{nombre} {periodo}: {num_es(fila.valor)} %. Aún no hay referencia histórica para comparar.'
    lado = 'por debajo' if direccion < 0 else 'por encima'
    if fila.estado == 'verde':
        return f'{nombre} {periodo}: {num_es(fila.valor)} %, dentro de lo habitual para {mes}.'
    limite = 'del mínimo' if direccion < 0 else 'del máximo'
    if fila.estado == 'rojo':
        return f'{nombre} {periodo}: {num_es(fila.valor)} %, {lado} {limite} de todos los {mes} anteriores.'
    return f'{nombre} {periodo}: {num_es(fila.valor)} %, {lado} de lo habitual para {mes}.'

COLOR_BARRA = {'verde': '#c4ccd6', 'ambar': '#fbb315', 'rojo': '#dc3c3d', 'gris': '#e7e7e7'}

def titulo_senal(var, escala, s):
    """Título que dice el mensaje: cómo está el último dato frente a lo habitual."""
    nombre, direccion = sit.VARIABLES[var]
    u = s.dropna(subset=['desvio']).iloc[-1]
    f = u.name
    cuando = (f'{mes_txt(f)}' if escala == 'mensual' else f'Los 7 días hasta el {fecha_txt(f)}')
    if escala == 'mensual' and u.get('en_curso', False):
        cuando += f' (del 1 al {s.attrs.get("dias")})'
    d = u.desvio
    if abs(d) < 0.05:
        return f'{cuando}: {nombre.lower()} en su nivel habitual'
    lado = 'por debajo' if d < 0 else 'por encima'
    return f'{cuando}: {nombre.lower()} {num_es(abs(d))} puntos {lado} de lo habitual'

CLAVE_COLORES = {   # qué significa cada color, en palabras (prueba piloto: nadie lo dedujo solo del gráfico)
    'cuota_hidraulica': [('verde', 'Normal', 'dentro de lo que suele pasar en ese mes'),
                         ('ambar', 'Atención', 'más baja que en 3 de cada 4 años'),
                         ('rojo', 'Alerta', 'más baja que en cualquier otro año')],
    'cuota_importacion': [('verde', 'Normal', 'dentro de lo que suele pasar'),
                          ('ambar', 'Atención', 'más alta que 9 de cada 10 meses'),
                          ('rojo', 'Alerta', 'más alta que 95 de cada 100 meses')]}

def ejemplo_lectura(var):
    """Ejemplo real para explicar los «puntos»: el mes con la mayor desviación de la serie."""
    s = sit.senal(MENSUAL, var, 'mensual').dropna(subset=['valor', 'mediana'])
    if sit.CAMBIOS_REGIMEN:   # el ejemplo, del sistema actual (el que se vigila hoy)
        s = s[s.index >= sit.CAMBIOS_REGIMEN[-1]]
    d = s['valor'] - s['mediana']
    f = d.idxmin() if sit.VARIABLES[var][1] < 0 else d.idxmax()
    return f, s.loc[f, 'valor'], s.loc[f, 'mediana'], d.loc[f]

def como_leer(var):
    """Recuadro fijo sobre la gráfica: qué es «lo habitual», un cálculo de ejemplo y qué significa cada color."""
    nombre = sit.VARIABLES[var][0]
    f, v, m, d = ejemplo_lectura(var)
    mes = f'{sit.MES_ES[f.month - 1]} de {f.year}'
    habitual = (f'lo que suele aportar la {nombre.lower()} en ese mismo mes en los demás años (la mediana)'
                if var == 'cuota_hidraulica' else
                'lo que se suele importar en los demás meses del sistema actual (casi siempre 0 %)')
    caja_color = lambda e: html.Span(style={'display': 'inline-block', 'width': '14px', 'height': '14px',
                                            'background': COLOR_BARRA[e], 'borderRadius': '3px',
                                            'verticalAlign': 'middle', 'marginRight': '6px'})
    return html.Div(style={'background': '#f4f7fb', 'border': '1px solid #dbe5f0', 'borderRadius': '10px',
                           'padding': '10px 16px', 'margin': '12px 0 6px', 'fontSize': '14px', 'color': '#333'},
                    children=[
        html.Div([html.B('Cómo leer la gráfica. '),
                  f'Cada barra compara un periodo con lo habitual, es decir, con {habitual}. '
                  'La línea del cero es lo habitual.'], style={'marginBottom': '6px'}),
        html.Div([html.B('Ejemplo: '), f'en {mes} la {nombre.lower()} fue el {num_es(v)} % de la energía; '
                  f'lo habitual en {sit.MES_ES[f.month - 1]} es {num_es(m)} %. ',
                  html.Span(f'{num_es(v)} − {num_es(m)} = {num_es(d)} puntos', style={
                      'fontWeight': '700', 'background': '#fff', 'padding': '1px 6px', 'borderRadius': '4px'}),
                  f', así que la barra {"baja" if d < 0 else "sube"} {num_es(abs(d))} desde el cero.'],
                 style={'marginBottom': '8px'}),
        html.Div([html.Span([caja_color(e), html.B(t + ': '), x], style={'marginRight': '22px', 'whiteSpace': 'nowrap'})
                  for e, t, x in CLAVE_COLORES[var]], style={'display': 'flex', 'flexWrap': 'wrap', 'rowGap': '4px'}),
        html.Div('Pase el ratón sobre cualquier mes para ver su cálculo.',
                 style={'fontSize': '13px', 'color': '#666', 'marginTop': '6px'})])

def detalle_hover(texto, nombre, f, v, m, d, e, escala):
    """Texto al pasar el ratón: el mismo cálculo del recuadro, con los números de ese periodo."""
    periodo = 'Este mes' if escala == 'mensual' else 'Últimos 7 días'
    return (f'<b>{texto}</b><br>{periodo}: {num_es(v)} % {nombre.lower()}<br>'
            f'Lo habitual en {sit.MES_ES[f.month - 1]}: {num_es(m)} %<br>'
            f'Diferencia: {num_es(v)} − {num_es(m)} = <b>{num_es(d)} puntos</b><br><b>{sit.ESTADOS[e]}</b>')

def eje_mensual(x0, x1):
    """Eje de dos niveles: el nombre abreviado del mes bajo cada barra (ene, feb, mar…) y el año en una segunda
    línea (ver anotar_anios). Con más de 3 años visibles los nombres se giran en vertical; con más de 8 años no caben y
    queda una marca por mes, con el año debajo."""
    x0, x1 = pd.Timestamp(x0), pd.Timestamp(x1)
    meses = (x1.year - x0.year) * 12 + x1.month - x0.month
    marcas = list(pd.date_range(x0.to_period('M').start_time, x1, freq='MS'))
    if meses > 96:   # periodo largo: como en «Fuentes de energía», un rótulo por trimestre con el año en enero
        trim = [m for m in marcas if m.month in (1, 4, 7, 10)]
        return dict(range=[x0, x1], tickmode='array', tickvals=trim, tickangle=-90, ticks='outside', ticklen=3,
                    tickcolor='#bbb', showgrid=False, ticklabelmode='instant', tickfont=dict(size=10, color='#555'),
                    ticktext=[f'<b>{MES_ES[m.month - 1][:3]} {m.year}</b>' if m.month == 1 else MES_ES[m.month - 1][:3]
                              for m in trim], minor=dict(ticks='outside', ticklen=2, tickcolor='#ddd', dtick='M1'))
    vertical = meses > 36
    return dict(range=[x0, x1], tickmode='array', tickvals=marcas, ticktext=[MES_ES[m.month - 1][:3] for m in marcas],
                ticks='', showgrid=False, tickangle=-90 if vertical else 0,
                tickfont=dict(size=11 if vertical else 12, color='#555'), ticklabelmode='instant', minor=dict(ticks=''))

def rango_inicial(fechas):
    """Al abrir se ven los últimos 4 años (2023-2026: las crisis y el presente); «Todo» muestra desde 2020."""
    fin = fechas.max() + pd.DateOffset(days=20)
    return [max(fechas.min() - pd.DateOffset(days=20), fin - pd.DateOffset(years=4)), fin]

def texto_anio(anio, anios_visibles):
    """Año bajo sus meses. Con más de 8 años a la vista el año ya va en el propio eje («ene 2005»), así que esta
    segunda línea se deja vacía para no repetirlo."""
    return f'<b>{anio}</b>' if anios_visibles <= 8.5 else ''

def anotar_anios(fig, x0, x1, visible=None):
    """Segunda línea del eje: el año centrado bajo sus meses y una raya entre diciembre y enero.
    Van en coordenadas de datos, así que acompañan al zoom; el texto se adapta a cuántos años se ven."""
    v0, v1 = (pd.Timestamp(visible[0]), pd.Timestamp(visible[1])) if visible else (pd.Timestamp(x0), pd.Timestamp(x1))
    n_vis = (v1 - v0).days / 365.25
    for anio in range((pd.Timestamp(x0) + pd.Timedelta(days=25)).year, pd.Timestamp(x1).year + 1):
        ini, fin = pd.Timestamp(f'{anio}-01-01'), pd.Timestamp(f'{anio}-12-01')
        centro = max(ini, pd.Timestamp(x0)) + (min(fin, pd.Timestamp(x1)) - max(ini, pd.Timestamp(x0))) / 2
        fig.add_annotation(x=centro, xref='x', yref='paper', y=0, yshift=-44, text=texto_anio(anio, n_vis),
                           name=f'anio{anio}', showarrow=False, font=dict(size=13, color='#191919'))
        fig.add_shape(type='line', xref='x', yref='paper', x0=ini - pd.Timedelta(days=15), x1=ini - pd.Timedelta(days=15),
                      y0=0, y1=-0.15 if n_vis <= 8.5 else 0, name=f'sep{anio}', line=dict(color='#bbb', width=1))

def patch_anios(fig_json, patch, rango):
    """Actualiza en el navegador el texto de los años según el periodo visible (sin redibujar la gráfica)."""
    n_vis = (pd.Timestamp(rango[1]) - pd.Timestamp(rango[0])).days / 365.25
    for k, ann in enumerate((fig_json or {}).get('layout', {}).get('annotations', [])):
        nombre = ann.get('name') or ''
        if nombre.startswith('anio'):
            patch['layout']['annotations'][k]['text'] = texto_anio(int(nombre[4:]), n_vis)
    for k, sh in enumerate((fig_json or {}).get('layout', {}).get('shapes', [])):
        if (sh.get('name') or '').startswith('sep'):   # la raya entre años solo cuando el año va en segunda línea
            patch['layout']['shapes'][k]['y1'] = -0.15 if n_vis <= 8.5 else 0

def mes_en_curso(t):
    """Cuotas del mes en curso según la pestaña mensual del portal (días transcurridos), si aún no hay informe."""
    m = sit.ultima(t['resumen'], 'mensual') if len(t['resumen']) else pd.DataFrame()
    if not len(m):
        return None
    f = m.fecha_referencia.iloc[0]
    if f.to_period('M').start_time in MENSUAL.dropna(subset=['cuota_hidraulica']).index:
        return None
    return {'fecha': f, **sit.balance(m)}

def fig_senal(var, escala, energias, actual=None):
    """Diferencia con lo habitual (mediana del mismo mes en años anteriores), en puntos porcentuales.
    Restar lo habitual quita la estacionalidad: la referencia es siempre la línea del cero. Solo se colorean los
    periodos que cruzan un umbral; el resto queda en gris para que destaque lo importante."""
    s = sit.senal(MENSUAL, var, escala, energias).dropna(subset=['valor'])
    nombre, direccion = sit.VARIABLES[var]
    fig = go.Figure()
    s = s.assign(desvio=s['valor'] - s['mediana'], en_curso=False).dropna(subset=['mediana'])
    if escala == 'mensual' and actual is not None:
        inicio = actual['fecha'].to_period('M').start_time
        u = sit.umbrales(MENSUAL, var, pd.DatetimeIndex([inicio])).iloc[0]
        v = actual[var] * 100
        s.loc[inicio] = {**u.to_dict(), 'valor': v, 'dato': v, 'estado': sit.clasificar(v, u.ambar, u.rojo, direccion),
                         'desvio': v - u.mediana, 'en_curso': True}
        s.attrs['dias'] = actual['fecha'].day
    if not len(s):
        fig.add_annotation(text='Todavía no hay datos para comparar', showarrow=False, font=dict(size=16, color='#666'))
        return fig.update_layout(height=420, plot_bgcolor='white', xaxis_visible=False, yaxis_visible=False)
    texto_f = [(mes_txt(f) + (f' (1-{s.attrs.get("dias")}, en curso)' if c else '')) if escala == 'mensual'
               else fecha_txt(f) for f, c in zip(s.index, s.en_curso)]
    detalle = [detalle_hover(t, nombre, f, v, m, d, e, escala)
               for t, f, v, m, d, e in zip(texto_f, s.index, s.valor, s.mediana, s.desvio, s.estado)]
    clave = {e: f'{t}: {x}' for e, t, x in CLAVE_COLORES[var]}
    for est in ['verde', 'ambar', 'rojo']:
        g = s.estado == est
        nombre_leyenda = clave[est]
        fig.add_trace(go.Bar(x=s.index[g], y=s.desvio[g], name=nombre_leyenda, marker_color=COLOR_BARRA[est],
                             width=(0.65 * 86400000) if escala == 'diaria' else None,
                             marker_line_width=0, hovertext=[d for d, k in zip(detalle, g) if k],
                             marker_pattern=dict(shape=['/' if c else '' for c in s.en_curso[g]], fgcolor='white',
                                                 size=6, solidity=0.3),
                             hoverinfo='text', showlegend=bool(g.any())))
    if escala == 'mensual':   # hueco del cambio de sistema: años sin referencia
        idx = s.index.sort_values()
        saltos = [(a, b) for a, b in zip(idx[:-1], idx[1:]) if (b - a).days > 400]
        for a, b in saltos:
            fig.add_annotation(x=a + (b - a) / 2, y=0, yanchor='bottom', yshift=6, showarrow=False,
                               text='sistema nuevo:<br>aún sin años<br>de referencia', font=dict(size=11, color='#888'))
    if s.en_curso.any():
        cerrados = s.index[~s.en_curso]
        for hueco in pd.date_range(cerrados.max() + pd.DateOffset(months=1), s.index[s.en_curso][0] - pd.DateOffset(days=1), freq='MS'):
            fig.add_annotation(x=hueco, y=0, text='sin<br>informe', showarrow=False, yanchor='bottom', yshift=4,
                               font=dict(size=10, color='#888'))
        f = s.index[s.en_curso][0]
        fig.add_annotation(x=f, y=s.loc[f, 'desvio'], text=f'{MES_ES[f.month - 1]}<br>en curso', showarrow=False,
                           yanchor='top' if s.loc[f, 'desvio'] < 0 else 'bottom', yshift=-4 if s.loc[f, 'desvio'] < 0 else 4,
                           font=dict(size=11, color='#444'))
    fig.add_hline(y=0, line=dict(color='#191919', width=1.2))
    fig.add_annotation(xref='paper', x=1.005, y=0, text='0 = lo<br>habitual', showarrow=False, xanchor='left',
                       align='left', font=dict(size=12, color='#191919'))
    if escala == 'mensual':
        for k, (n, i, f) in enumerate(RAC_TODOS):
            fig.add_vrect(x0=i, x1=f, fillcolor='#f0f0f0', line_width=0, layer='below')
            fig.add_annotation(x=pd.Timestamp(i) + (pd.Timestamp(f) - pd.Timestamp(i)) / 2, yref='paper', y=1.0,
                               text=n, showarrow=False, yanchor='bottom', yshift=14 if n == 'R2' else 0,
                               font=dict(size=11, color='#666'))
        fig.update_xaxes(rangeselector=dict(buttons=[dict(count=1, label='1 año', step='year', stepmode='backward'),
                                                     dict(count=4, label='4 años', step='year', stepmode='backward'),
                                                     dict(label='Todo', step='all')],
                                            x=1, xanchor='right', y=1.22, font=dict(size=12), bgcolor='#f3f3f3',
                                            activecolor='#d6e6fa'))
        # una etiqueta por año (en enero) y una marca pequeña por mes: todas las barras son meses consecutivos
        x0, x1 = s.index[0] - pd.DateOffset(days=20), s.index[-1] + pd.DateOffset(days=20)
        fig.update_xaxes(**eje_mensual(*rango_inicial(s.index)))
        anotar_anios(fig, x0, x1, rango_inicial(s.index))
        bargap = 0.35
    else:
        margen = pd.Timedelta(days=1 if len(s) > 7 else 4)
        marcas = pd.date_range(s.index[0], s.index[-1], periods=min(len(s), 8)).normalize().unique()
        fig.update_xaxes(range=[s.index[0] - margen, s.index[-1] + margen], tickvals=marcas, showgrid=False,
                         ticktext=[f'{m.day} {MES_ES[m.month - 1]}' for m in marcas])
        bargap = 0.35
    fig.update_yaxes(title='Diferencia con lo habitual (puntos)', zeroline=False, gridcolor='#eeeeee', tickformat='+d')
    fig.update_layout(
        title=dict(text=titulo_senal(var, escala, s), x=0, xref='paper', xanchor='left', font=dict(size=19, color='#191919'),
                   subtitle=dict(text=('Cada barra es un mes' if escala == 'mensual' else
                                       'Cada barra son los últimos 7 días hasta esa fecha') +
                                 '. Barra hacia abajo: menos que lo habitual; hacia arriba: más.',
                                 font=dict(size=13, color='#666'))),
        height=620, margin=dict(l=75, r=140, t=150, b=90), plot_bgcolor='white', paper_bgcolor='white',
        barmode='relative', bargap=bargap, barcornerradius=3, hoverlabel=dict(bgcolor='white', font_size=13),
        # hovermode 'x': basta con poner el ratón en la columna del mes, no sobre la barra (barras finas en la prueba)
        hovermode='x', hoverdistance=-1,
        legend=dict(orientation='h', y=-0.2, x=0, font=dict(size=13), traceorder='normal'), dragmode='zoom')
    return guia(fig)

def fig_calendario(var, actual=None):
    """Calendario año × mes: filas = años, columnas = meses. Los nombres de los meses se leen en horizontal y cada
    columna compara el mismo mes entre años, que es justo la comparación con «lo habitual»."""
    nombre, direccion = sit.VARIABLES[var]
    s = sit.senal(MENSUAL, var, 'mensual').dropna(subset=['valor'])
    s = s.assign(desvio=s['valor'] - s['mediana'], en_curso=False)
    if actual is not None:
        inicio = actual['fecha'].to_period('M').start_time
        u = sit.umbrales(MENSUAL, var, pd.DatetimeIndex([inicio])).iloc[0]
        v = actual[var] * 100
        s.loc[inicio] = {**u.to_dict(), 'valor': v, 'dato': v, 'estado': sit.clasificar(v, u.ambar, u.rojo, direccion),
                         'desvio': v - u.mediana, 'en_curso': True}
    s = s.dropna(subset=['mediana'])
    anios = list(range(s.index.year.min(), s.index.year.max() + 1))
    codigo = {'verde': 0, 'ambar': 1, 'rojo': 2}
    z, texto, hover = [], [], []
    for a in anios:
        fz, ft, fh = [], [], []
        for m in range(1, 13):
            f = pd.Timestamp(a, m, 1)
            if f in s.index:
                r = s.loc[f]
                fz.append(codigo.get(r.estado, None))
                d = round(r.desvio)
                ft.append(('0' if d == 0 else f'{d:+d}'.replace('-', '−')) + ('*' if r.en_curso else ''))
                fh.append(detalle_hover(f'{MES_ES[m - 1]} {a}' + (' (en curso)' if r.en_curso else ''), nombre, f,
                                        r.valor, r.mediana, r.desvio, r.estado, 'mensual'))
            else:
                fz.append(None)
                ft.append('')
                fh.append(f'{MES_ES[m - 1]} {a}: sin dato')
        z.append(fz)
        texto.append(ft)
        hover.append(fh)
    escala = [[0, COLOR_BARRA['verde']], [0.33, COLOR_BARRA['verde']], [0.34, COLOR_BARRA['ambar']],
              [0.66, COLOR_BARRA['ambar']], [0.67, COLOR_BARRA['rojo']], [1, COLOR_BARRA['rojo']]]
    meses = [m[:3] for m in MES_ES]
    fig = go.Figure(go.Heatmap(z=z, x=meses, y=[str(a) for a in anios], zmin=0, zmax=2, colorscale=escala,
                               showscale=False, xgap=5, ygap=5, text=texto, texttemplate='%{text}',
                               textfont=dict(size=13 if len(anios) <= 10 else 11), hovertext=hover, hoverinfo='text'))
    # racionamientos: borde negro en los meses afectados
    for n, i, f in RAC_TODOS:
        for mes in pd.date_range(pd.Timestamp(i).to_period('M').start_time, f, freq='MS'):
            if mes.year in anios:
                fila, col = anios.index(mes.year), mes.month - 1
                fig.add_shape(type='rect', x0=col - 0.5, x1=col + 0.5, y0=fila - 0.5, y1=fila + 0.5,
                              line=dict(color='#191919', width=2.5))
    if s.en_curso.any():   # meses cerrados cuyo informe aún no se publica
        cerrados = s.index[~s.en_curso]
        for hueco in pd.date_range(cerrados.max() + pd.DateOffset(months=1), s.index[s.en_curso][0] - pd.DateOffset(days=1), freq='MS'):
            fig.add_annotation(x=hueco.month - 1, y=anios.index(hueco.year), text='sin<br>informe', showarrow=False,
                               font=dict(size=11, color='#888'))
    # años del sistema nuevo que aún no tienen referencia (filas vacías tras el cambio de régimen)
    vacios = [a for a in anios if not any(pd.Timestamp(a, m, 1) in s.index for m in range(1, 13))]
    if vacios and CAMBIO_DETECTADO is not None:
        fila = (anios.index(vacios[0]) + anios.index(vacios[-1])) / 2
        fig.add_annotation(x=5.5, y=fila, text=f'{vacios[0]}-{vacios[-1]}: el sistema cambió en '
                           f'{MES_ES[CAMBIO_DETECTADO.month - 1]} de {CAMBIO_DETECTADO.year} (entran las grandes '
                           f'hidroeléctricas).<br>Estos años aún no tienen años anteriores del mismo sistema con los que '
                           f'compararse.', showarrow=False, font=dict(size=12, color='#666'))
    s.attrs['dias'] = actual['fecha'].day if actual is not None else None
    fig.update_xaxes(type='category', side='top', tickfont=dict(size=14), showgrid=False)
    fig.update_yaxes(type='category', autorange='reversed', tickfont=dict(size=14, color='#191919'), showgrid=False)
    fig.update_layout(
        title=dict(text=titulo_senal(var, 'mensual', s), x=0, xref='paper', xanchor='left',
                   font=dict(size=19, color='#191919'),
                   subtitle=dict(text='Filas: años. Columnas: meses. El número es la diferencia con lo habitual, en '
                                      'puntos (−10 = 10 puntos menos).  Borde negro: racionamiento  ·  * mes en curso',
                                 font=dict(size=13, color='#666'))),
        height=140 + (56 if len(anios) <= 10 else 40) * len(anios), margin=dict(l=75, r=140, t=130, b=30), plot_bgcolor='white',
        paper_bgcolor='white', hoverlabel=dict(bgcolor='white', font_size=13))
    return guia(fig, y=True)

def fig_fuentes(escala, energias, actual=None, rango=None):
    """De dónde vino la energía: barras al 100 % por fuente. Comparte el eje temporal con la señal."""
    if escala == 'mensual':
        c = COMPOSICION.copy()
        if actual is not None:
            inicio = actual['fecha'].to_period('M').start_time
            tot = actual['total']
            c.loc[inicio] = {'Hidráulica': actual['hidraulica'] / tot * 100, 'Térmica': actual['termica'] / tot * 100,
                             'No convencional': actual['no_convencional'] / tot * 100,
                             'Importación': actual['importacion'] / tot * 100, 'fuente': 'portal (en curso)'}
        inicio_senal = MENSUAL['cuota_hidraulica'].dropna().index.min() + pd.DateOffset(years=sit.MIN_ANIOS)
        c = c[c.index >= inicio_senal].sort_index()
        etiqueta = [mes_txt(f) for f in c.index]
    else:
        if energias is None or not len(energias):
            return go.Figure().update_layout(height=60, xaxis_visible=False, yaxis_visible=False, plot_bgcolor='white')
        c = sit.composicion_diaria(energias).dropna(how='all')
        c['fuente'] = 'portal'
        etiqueta = [fecha_txt(f) for f in c.index]
    fig = go.Figure()
    fuentes = ['Hidráulica', 'Térmica', 'No convencional', 'Importación']
    for f in fuentes:
        fig.add_trace(go.Bar(x=c.index, y=c[f], name=f, marker_color=COLOR_FUENTE[f], marker_line_width=0,
                             width=(0.65 * 86400000) if escala == 'diaria' else None,
                             customdata=list(zip(etiqueta, c['fuente'])),
                             hovertemplate=f'%{{customdata[0]}}<br>{f}: %{{y:.1f}} %<br>'
                                           f'<span style="color:#888">fuente: %{{customdata[1]}}</span><extra></extra>'))
    if escala == 'mensual':
        x0, x1 = c.index[0] - pd.DateOffset(days=20), c.index[-1] + pd.DateOffset(days=20)
        fig.update_xaxes(**eje_mensual(*(rango or rango_inicial(c.index))))
        anotar_anios(fig, x0, x1, rango or rango_inicial(c.index))
        sub = 'Cada barra es un mes y suma 100 %. Cuando falta agua, la térmica y la importación ocupan su lugar.'
    else:
        margen = pd.Timedelta(days=1 if len(c) > 7 else 4)
        marcas = pd.date_range(c.index[0], c.index[-1], periods=min(len(c), 8)).normalize().unique()
        fig.update_xaxes(range=rango or [c.index[0] - margen, c.index[-1] + margen], tickvals=marcas,
                         ticktext=[f'{m.day} {MES_ES[m.month - 1]}' for m in marcas])
        sub = 'Cada barra es un día y suma 100 %.'
    fig.update_yaxes(range=[0, 100], ticksuffix=' %', dtick=25, gridcolor='#eeeeee', title='% de la energía')
    fig.update_xaxes(hoverformat='%m/%Y' if escala == 'mensual' else '%d/%m/%Y')
    fig.update_layout(
        title=dict(text='¿De dónde vino la energía?', x=0, xref='paper', xanchor='left',
                   font=dict(size=17, color='#191919'), subtitle=dict(text=sub, font=dict(size=13, color='#666'))),
        barmode='stack', bargap=0.35 if escala == 'mensual' else 0.4, height=520,
        margin=dict(l=75, r=140, t=110, b=95), plot_bgcolor='white', paper_bgcolor='white', showlegend=True,
        legend=dict(orientation='h', x=0, y=-0.25, font=dict(size=13), traceorder='normal'),
        hovermode='x unified', hoverlabel=dict(bgcolor='white', font_size=13))
    return guia(fig)

def tabla_bitacora(escala, energias):
    b = sit.estados_por_fecha(MENSUAL, escala, energias).sort_index(ascending=False)
    filas = []
    for f, r in b.iterrows():
        color, icono, _ = ESTADO[r.estado]
        filas.append({'Fecha': fecha_txt(f) if escala == 'diaria' else mes_txt(f),
                      'Estado': f'{icono} {sit.ESTADOS[r.estado]}', 'estado': r.estado,
                      **{sit.VARIABLES[v][0]: (num_es(r[v]) + ' %' if pd.notna(r[v]) else '') for v in sit.VARIABLES}})
    columnas = ['Fecha', 'Estado'] + [sit.VARIABLES[v][0] for v in sit.VARIABLES]
    if escala == 'diaria' and len(b):   # prueba piloto: «solo sale el 3 de diciembre» → decir por qué no llega a hoy
        nota = (f'Una fila por día completo, del más reciente al más antiguo. El último es el {fecha_txt(b.index.max())}: '
                'CENACE publica cada día completo con 2 o 3 días de retraso, por eso la tabla no llega a hoy. '
                'Lo de hoy está en las tarjetas de arriba.')
    else:
        nota = 'Una fila por mes, del más reciente al más antiguo.'
    nota += ' Para ver solo las alertas, escriba Alerta bajo «Estado».'
    return html.Div([html.P(nota, style={'fontSize': '13px', 'color': '#666', 'margin': '0 0 6px'}), dash_table.DataTable(
        data=filas, columns=[{'name': c, 'id': c} for c in columnas], page_size=10, sort_action='native',
        filter_action='native', filter_options={'placeholder_text': 'filtrar…', 'case': 'insensitive'},
        style_as_list_view=True,
        style_cell={'fontFamily': 'sans-serif', 'fontSize': '14px', 'padding': '6px 10px', 'textAlign': 'left'},
        style_header={'fontWeight': '600', 'background': '#f7f7f7'},
        style_data_conditional=[{'if': {'filter_query': f'{{estado}} = "{e}"', 'column_id': 'Estado'},
                                 'backgroundColor': fondo, 'color': tinta, 'fontWeight': '600'}
                                for e, fondo, tinta in [('rojo', '#fbe3e3', '#a11d1e'), ('ambar', '#fff3cf', '#7a5300'),
                                                        ('verde', 'white', '#006c10'), ('gris', 'white', '#666')]])])

def panel_calidad(t):
    icono = {'ok': ('✓', '#006c10'), 'aviso': ('▲', '#9a6700'), 'error': ('✕', '#dc3c3d'), 'pendiente': ('…', '#666')}
    return html.Ul([html.Li([html.Span(icono[e][0] + ' ', style={'color': icono[e][1], 'fontWeight': '700'}),
                             html.B(nombre + ': '), detalle], style={'margin': '6px 0'})
                    for e, nombre, detalle in sit.comprobaciones(t)], style={'listStyle': 'none', 'paddingLeft': '4px'})

def banner():
    t, e = datos_portal()
    escala = 'diaria' if len(e) else 'mensual'
    b = sit.estados_por_fecha(MENSUAL, escala, e)
    ultima_f = b.index.max()
    fila_gen = b.loc[ultima_f]
    color, icono, tinta = ESTADO[fila_gen.estado]
    titulo = {'verde': 'Todo normal', 'ambar': 'Atención', 'rojo': 'Alerta', 'gris': 'Sin referencia'}[fila_gen.estado]
    frases = [frase_estado(v, sit.senal(MENSUAL, v, escala, e).loc[ultima_f], escala) for v in sit.VARIABLES]
    peor = [f for v, f in zip(sit.VARIABLES, frases) if fila_gen[f'estado_{v}'] == fila_gen.estado]
    otras = [f for f in frases if f not in peor]
    captura = ''
    if len(t['resumen']):
        c = t['resumen'].fecha_captura.max().tz_convert('America/Guayaquil')
        captura = f' · Última captura: {fecha_txt(c)}, {c:%H:%M}'
    return html.Div(style={'borderLeft': f'10px solid {color}', 'background': '#fff', 'borderRadius': '10px',
                           'padding': '14px 20px', 'boxShadow': '0 1px 3px rgba(0,0,0,0.08)'}, children=[
        html.Div([html.Span(f'{icono} {titulo}', style={'background': color, 'color': tinta, 'padding': '4px 14px',
                                                        'borderRadius': '14px', 'fontSize': '20px', 'fontWeight': '700'}),
                  html.Span(f'  Datos al {fecha_txt(ultima_f)}{captura}', style={'color': '#666', 'fontSize': '14px'})]),
        html.P(peor[0] if peor else frases[0], style={'fontSize': '18px', 'margin': '12px 0 4px', 'color': '#191919'}),
        html.P(' '.join(peor[1:] + otras), style={'fontSize': '14px', 'margin': '0', 'color': '#555'})])

def resumen_visita(desde):
    t, e = datos_portal()
    escala = 'diaria' if len(e) else 'mensual'
    b = sit.estados_por_fecha(MENSUAL, escala, e)
    ultima_f = b.index.max()
    unidad = ('día', 'días') if escala == 'diaria' else ('mes', 'meses')
    if desde is None:
        desde_ts = ultima_f - pd.Timedelta(days=7)
        cab = 'Es tu primera visita. Resumen de la última semana'
    else:
        desde_ts = pd.Timestamp(desde)
        cab = f'Desde tu última visita (datos hasta el {fecha_txt(desde_ts)})'
    r = sit.resumen_desde(b, desde_ts)
    if r['n'] == 0:
        cuerpo = [html.Span('No hay datos nuevos desde entonces. Estado actual: '), chip(b.loc[ultima_f, 'estado'])]
    else:
        cuerpo = [html.Span(f"{r['n']} {unidad[r['n'] != 1]} nuevos:  "), chip('rojo', f"{r['rojo']} en alerta"), ' ',
                  chip('ambar', f"{r['ambar']} en atención"), ' ', chip('verde', f"{r['verde']} normales")]
        if r['fechas_alerta']:
            cuerpo.append(html.Div('Fechas a revisar: ' + ', '.join(fecha_txt(f) for f in r['fechas_alerta'][-10:]),
                                   style={'fontSize': '13px', 'color': '#555', 'marginTop': '6px'}))
    return html.Div(style={'background': '#fff', 'borderRadius': '10px', 'padding': '10px 16px', 'marginTop': '12px',
                           'border': '1px solid #e7e7e7'},
                    children=[html.Div(cab, style={'fontWeight': '600', 'marginBottom': '6px'})] + cuerpo), \
        ultima_f.isoformat()

def ahora_mismo():
    """Lo último que publica el portal de CENACE: el día en curso, la demanda y el último día completo."""
    t, _ = datos_portal()
    r = t['resumen']
    if not len(r):
        return html.Div()
    def valor(pestana, variable):
        d = sit.ultima(r, pestana)
        v = d[d.variable == variable].valor
        return (float(v.iloc[0]) if len(v) else np.nan), (d.fecha_referencia.iloc[0] if len(d) else None)
    tarjetas = []
    hoy = sit.ultima(r, 'tiempo_real')
    if len(hoy):
        b = sit.balance(hoy)
        c = hoy.fecha_captura.iloc[0].tz_convert('America/Guayaquil')
        tarjetas.append(tarjeta_dato(f"{num_es(b['total'] / 1000, 1)} GWh",
                                     f"producidos hoy hasta las {c:%H:%M}; el {num_es(b['cuota_hidraulica'] * 100, 0)} % "
                                     f"hidráulica (día aún en curso)", COLOR_FUENTE['Hidráulica']))
    dem, _ = valor('demanda', 'demanda_total')
    ant, _ = valor('demanda', 'anterior')
    if not np.isnan(dem):
        dif = (dem / ant - 1) * 100 if ant and not np.isnan(ant) else np.nan
        tarjetas.append(tarjeta_dato(f"{num_es(dem, 0)} MW", 'de demanda en el último registro' +
                                     ('' if np.isnan(dif) else f" ({num_es(dif, 1)} % frente al día anterior)"),
                                     '#9c9c9c'))
    dia = sit.ultima(r, 'diaria')
    if len(dia):
        b = sit.balance(dia)
        tarjetas.append(tarjeta_dato(f"{num_es(b['total'] / 1000, 1)} GWh",
                                     f"el {fecha_txt(dia.fecha_referencia.iloc[0])}, último día completo: "
                                     f"{num_es(b['cuota_hidraulica'] * 100, 1)} % hidráulica, "
                                     f"{num_es(b['termica'] / b['total'] * 100, 1)} % térmica, "
                                     f"{num_es(b['cuota_importacion'] * 100, 1)} % importación", COLOR_FUENTE['Térmica']))
    n_dias = int(sit.energias_diarias(r)['produccion_total'].notna().sum())
    return html.Div(style={'marginTop': '16px'}, children=[
        html.H3('Ahora mismo en el sistema', style={'margin': '0 0 4px'}),
        html.P(f'Portal de Información Operativa de CENACE, capturado dos veces al día ({n_dias} días acumulados).',
               style={'fontSize': '13px', 'color': '#666', 'margin': '0 0 8px'}),
        html.Div(tarjetas, style={'display': 'flex', 'gap': '14px', 'flexWrap': 'wrap'})])

CAJA_SELECTOR = {'background': '#fff', 'border': '1px solid #e2e2e2', 'borderRadius': '10px', 'padding': '8px 14px'}
TITULO_SELECTOR = {'fontSize': '13px', 'fontWeight': '600', 'color': '#555', 'marginBottom': '4px'}

def pestana_vigilancia():
    t, e = datos_portal()
    return html.Div(style={'paddingTop': '12px'}, children=[
        html.Div(id='banner', children=banner()),
        html.Div(id='ahora', children=ahora_mismo()),
        html.Div(id='desde_visita'),
        html.H3('¿Cómo está frente a lo habitual?', style={'margin': '28px 0 6px'}),
        html.Div(style={'display': 'flex', 'gap': '16px', 'flexWrap': 'wrap', 'fontSize': '15px'}, children=[
            # dos preguntas separadas: qué variable y de qué forma (cada una con su propia opción marcada)
            html.Div(style=CAJA_SELECTOR, children=[
                html.Div('1. ¿Qué quieres ver?', style=TITULO_SELECTOR),
                dcc.RadioItems(id='v_var', value='cuota_hidraulica', inline=True,
                               inputStyle={'marginRight': '5px', 'marginLeft': '4px'},
                               labelStyle={'marginRight': '14px'},
                               options=[{'label': n, 'value': v} for v, (n, _) in sit.VARIABLES.items()])]),
            html.Div(style=CAJA_SELECTOR, children=[
                html.Div('2. ¿Cómo quieres verlo?', style=TITULO_SELECTOR),
                dcc.RadioItems(id='v_escala', value='diaria' if len(e) else 'mensual', inline=True,
                               inputStyle={'marginRight': '5px', 'marginLeft': '4px'},
                               labelStyle={'marginRight': '14px'},
                               options=[{'label': 'Día a día (portal)', 'value': 'diaria', 'disabled': not len(e)},
                                        {'label': 'Mes a mes (barras)', 'value': 'mensual'},
                                        {'label': 'Calendario (año × mes)', 'value': 'calendario'}])])]),
        html.Div(id='v_leer', children=como_leer('cuota_hidraulica')),
        dcc.Graph(id='v_senal', config={'displaylogo': False}, style={'marginBottom': '28px'}),
        dcc.Graph(id='v_comp', config={'displaylogo': False}, style={'marginBottom': '28px'}),
        html.H3('Bitácora: el estado de cada día', style={'margin': '22px 0 6px'}),
        html.Div(id='v_bitacora'),
        html.Details(style={'marginTop': '24px'}, children=[
            html.Summary('¿Son correctos los datos? Comprobaciones automáticas',
                         style={'fontSize': '17px', 'fontWeight': '600', 'cursor': 'pointer'}),
            html.Div(id='v_calidad', children=panel_calidad(t))]),
        dcc.Store(id='visita', storage_type='local'),
        dcc.Location(id='url'),
        dcc.Interval(id='refresco', interval=10 * 60 * 1000)])

# ---------------------------------------------------------------- Fuentes de energía (SISDAT, 2001 en adelante)
FUENTES_M = sit.fuentes_mensual(SISDAT_TIPO) if SISDAT_TIPO is not None else pd.DataFrame()
FUENTES_A = sit.fuentes_anual(FUENTES_M) if len(FUENTES_M) else pd.DataFrame()

def tarjeta_dato(cifra, texto, color):
    return html.Div(style={'flex': '1', 'minWidth': '220px', 'background': '#fff', 'borderRadius': '10px',
                           'borderTop': f'5px solid {color}', 'padding': '12px 16px',
                           'boxShadow': '0 1px 3px rgba(0,0,0,0.08)'}, children=[
        html.Div(cifra, style={'fontSize': '28px', 'fontWeight': '700', 'color': '#191919'}),
        html.Div(texto, style={'fontSize': '14px', 'color': '#444', 'marginTop': '4px'})])

def datos_clave():
    a, m = FUENTES_A, FUENTES_M
    ultimo, completo = a.index.max(), a.index.max() - 1
    pct = a[sit.FUENTES].div(a[sit.FUENTES].sum(axis=1), axis=0) * 100
    fin = m.index.max()
    hasta = f'enero-{MES_ES[fin.month - 1][:3]} {ultimo}'
    t_ult, t_prev = a.loc[ultimo, 'Térmica'], a.loc[completo, 'Térmica']
    return html.Div(style={'display': 'flex', 'gap': '14px', 'flexWrap': 'wrap', 'margin': '6px 0 10px'}, children=[
        tarjeta_dato(f"{num_es(pct.loc[completo, 'Hidráulica'], 0)} %",
                     f'de la energía de {completo} fue hidráulica (en {a.index.min()}, el '
                     f"{num_es(pct.loc[a.index.min(), 'Hidráulica'], 0)} %)", COLOR_FUENTE['Hidráulica']),
        tarjeta_dato(f"{num_es(t_ult, 0)} GWh",
                     f'de energía térmica en {hasta}: ' + ('ya más que en todo ' if t_ult > t_prev else 'frente a ') +
                     f'{completo} ({num_es(t_prev, 0)} GWh)', COLOR_FUENTE['Térmica']),
        tarjeta_dato(f"{num_es(pct.loc[ultimo, 'Importación'], 1)} %",
                     f'de la energía de {hasta} se importó de Colombia y Perú (en 2024, el '
                     f"{num_es(pct.loc[2024, 'Importación'], 1)} %)", COLOR_FUENTE['Importación']),
        tarjeta_dato(f"{num_es(a.loc[completo, sit.FUENTES].sum() / a.loc[a.index.min(), sit.FUENTES].sum(), 1)} veces",
                     f'más energía produce el país en {completo} que en {a.index.min()}', '#9c9c9c')])

def fig_fuentes_anual(modo):
    a = FUENTES_A
    ultimo, parcial = a.index.max(), a.loc[a.index.max(), 'meses'] < 12
    fin = FUENTES_M.index.max()
    datos = a[sit.FUENTES] / 1000 if modo == 'gwh' else a[sit.FUENTES].div(a[sit.FUENTES].sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for f in sit.FUENTES:
        fig.add_trace(go.Bar(x=datos.index, y=datos[f], name=f, marker_color=COLOR_FUENTE[f],
                             marker_line=dict(color='white', width=1),
                             marker_pattern=dict(shape=['/' if (parcial and x == ultimo) else '' for x in datos.index],
                                                 fgcolor='white', size=6, solidity=0.3),
                             hovertemplate=f'<b>%{{x}}</b><br>{f}: ' +
                             ('%{y:.1f} mil GWh' if modo == 'gwh' else '%{y:.1f} %') + '<extra></extra>'))
    if modo == 'gwh':
        tot = datos.sum(axis=1)
        fig.add_trace(go.Scatter(x=tot.index, y=tot + 0.8, mode='text', text=[num_es(v, 0) for v in tot],
                                 textfont=dict(size=11, color='#666'), hoverinfo='skip', showlegend=False))
    por_anio = {}
    for n, i, f in RAC_TODOS:
        por_anio.setdefault(pd.Timestamp(i).year, []).append(n)
    for anio, ns in por_anio.items():
        fig.add_annotation(x=anio, y=0, yref='paper', yshift=-56, text=f"<b>{' '.join(ns)}</b>", showarrow=False,
                           font=dict(size=11, color='#b02a2b'))
    fig.add_vline(x=2016.5, line=dict(color='#666', width=1, dash='dot'))
    fig.add_annotation(x=2016.4, y=1, yref='paper', xanchor='right', yanchor='top', showarrow=False, align='right',
                       text='Desde 2016-2017:<br>grandes hidroeléctricas nuevas', font=dict(size=11, color='#444'),
                       bgcolor='rgba(255,255,255,0.88)', borderpad=3)
    titulo = ('¿Cuánta energía produce el país y de qué fuente?' if modo == 'gwh'
              else '¿Qué parte de la energía viene de cada fuente?')
    sub = (f'Energía producida cada año, en miles de GWh. {ultimo}: solo enero-{MES_ES[fin.month - 1][:3]} (rayado). '
           'En rojo, bajo el año, los racionamientos.' if modo == 'gwh' else
           'Cada barra es un año y suma 100 %. En rojo, bajo el año, los racionamientos.')
    fig.update_layout(barmode='stack', bargap=0.35, height=620, plot_bgcolor='white', paper_bgcolor='white',
                      margin=dict(l=70, r=30, t=95, b=110), hovermode='x unified',
                      title=dict(text=titulo, x=0, xref='paper', font=dict(size=18, color='#191919'),
                                 subtitle=dict(text=sub, font=dict(size=13, color='#666'))),
                      legend=dict(orientation='h', x=0, y=-0.3, yanchor='top', font=dict(size=13),
                                  traceorder='normal'), hoverlabel=dict(bgcolor='white', font_size=13))
    fig.update_xaxes(dtick=1, tickangle=-90, tickfont=dict(size=11), showgrid=False,
                     range=[a.index.min() - 0.6, a.index.max() + 0.6])
    fig.update_yaxes(title='miles de GWh por año' if modo == 'gwh' else '% de la energía', gridcolor='#eeeeee',
                     ticksuffix='' if modo == 'gwh' else ' %', range=None if modo == 'gwh' else [0, 100])
    return guia(fig)

def fig_fuentes_mensual():
    m = FUENTES_M
    media = m.rolling(12, min_periods=12).mean()
    titulos = {'Hidráulica': 'Hidráulica: sostiene el sistema; creció con las centrales nuevas desde 2016',
               'Térmica': 'Térmica: bajó con las hidroeléctricas nuevas y vuelve a subir cuando falta agua',
               'No convencional': 'No convencional (biomasa, eólica, solar, biogás): pequeña; sube con la zafra de la caña',
               'Importación': 'Importación (Colombia y Perú): alta en 2003-2007, casi nula desde 2016, vuelve en 2023-2024'}
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=[titulos[f] for f in sit.FUENTES])
    pct = m[sit.FUENTES].div(m[sit.FUENTES].sum(axis=1), axis=0) * 100
    for k, f in enumerate(sit.FUENTES, start=1):
        ley = 'legend' if k == 1 else f'legend{k}'   # una leyenda por fila, junto a su gráfica
        fig.add_trace(go.Scatter(x=m.index, y=m[f], mode='lines', line=dict(color=COLOR_FUENTE[f], width=1),
                                 opacity=0.45, name='Energía de cada mes', legend=ley,
                                 customdata=[[f'{MES_ES[d.month - 1]} {d.year}', p] for d, p in zip(m.index, pct[f])],
                                 hovertemplate=f'<b>%{{customdata[0]}}</b> · {f}: %{{y:,.0f}} GWh '
                                               f'(%{{customdata[1]:.1f}} % de la energía del mes)<extra></extra>'),
                      row=k, col=1)
        fig.add_trace(go.Scatter(x=media.index, y=media[f], mode='lines', line=dict(color=COLOR_FUENTE[f], width=2.5),
                                 name='Promedio de los últimos 12 meses', legend=ley,
                                 hovertemplate=f'Promedio 12 meses: %{{y:,.0f}} GWh<extra></extra>'), row=k, col=1)
        fig.update_yaxes(title_text='GWh/mes', title_font=dict(size=11), gridcolor='#eeeeee', rangemode='tozero',
                         row=k, col=1)
        fig.add_trace(go.Scatter(x=[m.index[-1]], y=[m[f].iloc[-1]], mode='markers', legend=ley,
                                 marker=dict(size=8, color=COLOR_FUENTE[f]),
                                 name=f'Último dato ({MES_ES[m.index[-1].month - 1][:3]} {m.index[-1].year}): '
                                      f'{num_es(m[f].iloc[-1], 0)} GWh', hoverinfo='skip'), row=k, col=1)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', legend=ley, name='Racionamiento',
                                 marker=dict(size=12, symbol='square', color='#e6e6e6'), hoverinfo='skip'),
                      row=k, col=1)
        for n, i, fi in RAC_TODOS:
            fig.add_vrect(x0=i, x1=fi, fillcolor='#e6e6e6', line_width=0, layer='below', row=k, col=1)
    for ann in fig.layout.annotations:
        ann.update(x=0, xanchor='left', font=dict(size=13, color='#191919'))
    trim = pd.date_range(f'{m.index.min().year}-01-01', m.index.max(), freq='QS')
    fig.update_xaxes(hoverformat='%m/%Y', showgrid=False, showticklabels=True, tickmode='array', tickvals=list(trim), tickangle=-90, tickfont=dict(size=10),
                     ticktext=[f'<b>{MES_ES[d.month - 1][:3]} {d.year}</b>' if d.month == 1 else MES_ES[d.month - 1][:3]
                               for d in trim])
    fig.update_xaxes(rangeselector=dict(buttons=[dict(count=5, label='5 años', step='year', stepmode='backward'),
                                                 dict(count=10, label='10 años', step='year', stepmode='backward'),
                                                 dict(label='Todo', step='all')], x=1, xanchor='right', y=1.06,
                                        bgcolor='#f3f3f3', activecolor='#d6e6fa'), row=1, col=1)
    for k in range(1, 5):   # cada leyenda arriba a la izquierda de su fila
        dominio = fig.layout[f'yaxis{"" if k == 1 else k}'].domain
        fig.update_layout({('legend' if k == 1 else f'legend{k}'): dict(
            x=0.005, y=dominio[1], xanchor='left', yanchor='top', orientation='h', bgcolor='rgba(255,255,255,0.85)',
            font=dict(size=11))})
    fig.update_layout(height=1560, plot_bgcolor='white', paper_bgcolor='white', hovermode='x unified',
                      margin=dict(l=70, r=30, t=110, b=80), hoverlabel=dict(bgcolor='white', font_size=13),
                      title=dict(text='¿Cómo cambió cada fuente desde 2001?', x=0, xref='paper', font=dict(size=18, color='#191919'),
                                 subtitle=dict(text='Línea fina: energía de cada mes. Línea gruesa: promedio de los '
                                               'últimos 12 meses. Cada fila tiene su propia escala. Gris: racionamientos.',
                                               font=dict(size=13, color='#666'))))
    return guia(fig)

def pestana_fuentes():
    if not len(FUENTES_M):
        return html.P('Faltan los datos de SISDAT (data/procesado/sisdat_sni_por_tipo_gwh.csv).')
    fin = FUENTES_M.index.max()
    return html.Div(style={'paddingTop': '12px'}, children=[
        html.P(f'Energía producida en el Sistema Nacional Interconectado desde {FUENTES_M.index.min().year} hasta '
               f'{MES_ES[fin.month - 1]} de {fin.year}, según ARCONEL (SISDAT).', style={'color': '#444'}),
        datos_clave(),
        # índice: en la prueba piloto no encontraban dónde estaba cada dato de esta pestaña
        html.Div(style={**CAJA_SELECTOR, 'margin': '16px 0 4px', 'fontSize': '15px'}, children=[
            html.Div('En esta pestaña hay dos gráficos', style=TITULO_SELECTOR),
            html.Div([html.A('① Cada año', href='#f_anual_sec', style={'fontWeight': '600'}),
                      ': cuánta energía produjo el país y de qué fuente; en energía o en porcentaje.']),
            html.Div([html.A('② Cada fuente, mes a mes', href='#f_mensual_sec', style={'fontWeight': '600'}),
                      ': hidráulica, térmica, no convencional e importación desde 2001. '
                      'Pase el ratón por un mes para ver sus GWh y su % del total.'])]),
        html.H3('① Cada año', id='f_anual_sec', style={'margin': '26px 0 6px'}),
        html.Div(style={**CAJA_SELECTOR, 'display': 'inline-block'}, children=[
            html.Div('¿Cómo quieres verlo?', style=TITULO_SELECTOR),
            dcc.RadioItems(id='f_modo', value='gwh', inline=True,
                           inputStyle={'marginRight': '5px', 'marginLeft': '4px'}, labelStyle={'marginRight': '14px'},
                           options=[{'label': 'Energía producida (miles de GWh)', 'value': 'gwh'},
                                    {'label': 'Porcentaje de cada fuente (suma 100 %)', 'value': 'pct'}])]),
        dcc.Graph(id='f_anual', config={'displaylogo': False}, style={'marginTop': '10px'}),
        html.P('Pulse una fuente en la leyenda para ocultarla; doble clic para verla sola.',
               style={'fontSize': '13px', 'color': '#666', 'margin': '0 0 20px'}),
        html.H3('② Cada fuente, mes a mes', id='f_mensual_sec', style={'margin': '26px 0 6px'}),
        dcc.Graph(figure=fig_fuentes_mensual(), config={'displaylogo': False})])

ESTILO_H = {'marginTop': '36px', 'marginBottom': '6px'}
app = Dash(__name__, title='Anomalías del SNI')
app.layout = html.Div(style={'fontFamily': 'sans-serif', 'maxWidth': '1100px', 'margin': 'auto', 'paddingBottom': '40px', 'background': '#fafafa', 'padding': '0 16px 40px'}, children=[
  html.H2('Vigilancia del sistema eléctrico ecuatoriano', style={'marginBottom': '4px', 'paddingTop': '12px'}),
  html.P('Datos de CENACE y ARCONEL. Se actualiza dos veces al día.', style={'color': '#666', 'marginTop': '0'}),
  dcc.Tabs(value='vigilancia', children=[
   dcc.Tab(label='Vigilancia', value='vigilancia', children=pestana_vigilancia()),
   dcc.Tab(label='Fuentes de energía', value='fuentes', children=pestana_fuentes()),
   dcc.Tab(label='Estudio 2017-2026 (detalle técnico)', value='estudio', children=html.Div(children=[
    html.P('Análisis retrospectivo con los informes mensuales. Las franjas grises son los racionamientos: '
           'R1 (27 oct - 16 dic 2023), R2 (16 - 30 abr 2024) y R3 (23 sep - 20 dic 2024).', style={'color': '#444'}),

    html.H3('1. ¿Cuándo hubo alertas y llegaron a tiempo?', style=ESTILO_H),
    ayuda('si los métodos señalaron meses atípicos antes de cada racionamiento, y en qué fecha se pudo saber.',
          'cada punto es un mes señalado como atípico por un método (una fila por método). Con "fecha de publicación", '
          'el punto se sitúa el día en que CENACE publicó el informe con ese mes: si cae antes de la franja gris, '
          'la alerta llegó a tiempo. Con "cierre del mes", el punto se sitúa al final del mes del dato: la distancia '
          'entre ambas posiciones es el retraso de publicación. Pase el ratón por un punto para ver el detalle.'),
    dcc.RadioItems(id='ref', value='publicacion', inline=True, inputStyle={'marginRight': '4px', 'marginLeft': '12px'},
                   options=[{'label': 'Fecha de publicación del informe', 'value': 'publicacion'},
                            {'label': 'Cierre del mes del dato', 'value': 'fin_de_mes'}]),
    dcc.Graph(id='cronologia', config={'displaylogo': False}),

    html.H3('2. ¿Por qué ese mes es atípico?', style=ESTILO_H),
    ayuda('cómo evolucionó cada variable de alerta y qué meses fueron atípicos.',
          'la línea azul es el valor de cada mes; los puntos naranjas son los meses que STL señaló como atípicos '
          'con la información disponible en su momento. La estacionalidad (lluvias y estiaje) es normal; '
          'lo atípico es apartarse de lo esperado para esa época del año.'),
    html.Div([html.Label('Variable: '),
              dcc.Dropdown(id='var', value='cuota_hidraulica', clearable=False,
                           options=[{'label': SERIES[v][0], 'value': v} for v in SERIES])], style={'width': '520px'}),
    dcc.Graph(id='serie', config={'displaylogo': False}),

    html.H3('3. ¿Cuánta energía hidráulica y térmica se produjo cada mes?', style=ESTILO_H),
    ayuda('cómo la producción térmica sustituyó a la hidráulica en los periodos secos.',
          'cada punto de las líneas es el total de un mes, según el informe de CENACE de ese mes.'),
    dcc.Graph(figure=fig_composicion(), config={'displaylogo': False}),

    html.H3('4. ¿Qué centrales explican la caída?', style=ESTILO_H),
    ayuda('qué centrales hidráulicas produjeron menos de lo habitual en un mes concreto.',
          'cada barra compara la producción del mes elegido con lo normal para ese mismo mes del año '
          '(mediana de 2019 a 2022). Naranja = por debajo de lo normal; azul = por encima. Fuente: SISDAT (ARCONEL).'),
    html.Div([html.Label('Mes: '),
              dcc.Dropdown(id='mes_c', value='2024-11-01', clearable=False,
                           options=[{'label': mes_txt(m), 'value': m.strftime('%Y-%m-%d')} for m in hid.index[::-1]])],
             style={'width': '220px'}),
    dcc.Graph(id='centrales', config={'displaylogo': False}),

    html.H3('5. ¿Cuándo se supo un dato y cambió después?', style=ESTILO_H),
    ayuda('si CENACE corrigió un valor en informes posteriores.',
          'cada informe mensual vuelve a publicar los 12 meses anteriores. El gráfico muestra el valor que '
          'recibió el mes elegido en cada informe sucesivo; si la línea sube o baja, el dato fue revisado.'),
    html.Div([html.Div([html.Label('Variable: '),
                        dcc.Dropdown(id='var_v', value='diesel', clearable=False,
                                     options=[{'label': NOMBRE_VAR.get(v, v), 'value': v} for v in sorted(vint.variable.unique(), key=lambda v: NOMBRE_VAR.get(v, v))])],
                       style={'width': '420px'}),
              html.Div([html.Label('Mes del dato: '),
                        dcc.Dropdown(id='mes_v', value='2022-04-01', clearable=False,
                                     options=[{'label': mes_txt(m), 'value': m.strftime('%Y-%m-%d')}
                                              for m in sorted(vint.mes.unique())[::-1]])], style={'width': '220px'})],
             style={'display': 'flex', 'gap': '16px'}),
    dcc.Graph(id='versiones', config={'displaylogo': False}),

    html.H3('6. ¿El resultado depende de los parámetros?', style=ESTILO_H),
    ayuda('si las conclusiones se mantienen al cambiar umbrales y parámetros de los métodos.',
          'cada fila resume decenas de configuraciones distintas. Se anticipa un racionamiento si hubo una alerta '
          'publicada en los 6 meses previos a su inicio.'),
    tabla_sensibilidad(),
   ]))])])

@app.callback(Output('v_senal', 'figure'), Output('v_comp', 'figure'), Output('v_bitacora', 'children'),
              Output('v_comp', 'style'), Output('v_leer', 'children'),
              Input('v_var', 'value'), Input('v_escala', 'value'), Input('refresco', 'n_intervals'))
def _senal(var, escala, _):
    t, e = datos_portal()
    actual = mes_en_curso(t)
    if escala == 'calendario':   # la composición se oculta: no tiene un eje temporal con el que alinearse
        return (fig_calendario(var, actual), no_update, tabla_bitacora('mensual', e), {'display': 'none'},
                como_leer(var))
    return (fig_senal(var, escala, e, actual), fig_fuentes(escala, e, actual), tabla_bitacora(escala, e), {},
            como_leer(var))

@app.callback(Output('v_comp', 'figure', allow_duplicate=True), Output('v_senal', 'figure', allow_duplicate=True),
              Input('v_senal', 'relayoutData'), State('v_escala', 'value'), State('v_senal', 'figure'),
              State('v_comp', 'figure'), prevent_initial_call=True)
def _sincronizar(rel, escala, fig_s, fig_c):
    """Vistas coordinadas: al acercar o cambiar el periodo en la señal, la composición muestra el mismo periodo,
    y las dos gráficas rotulan meses o años según cuánto tiempo se ve."""
    if not rel or escala != 'mensual':
        return no_update, no_update
    if 'xaxis.range[0]' in rel:
        rango = [rel['xaxis.range[0]'], rel['xaxis.range[1]']]
    elif 'xaxis.range' in rel:
        rango = rel['xaxis.range']
    elif rel.get('xaxis.autorange'):
        xs = [x for tr in fig_s['data'] for x in (tr.get('x') or [])]
        rango = [pd.Timestamp(min(xs)) - pd.DateOffset(days=20), pd.Timestamp(max(xs)) + pd.DateOffset(days=20)]
    else:
        return no_update, no_update
    eje = {k: v for k, v in eje_mensual(*rango).items()}
    p_comp, p_senal = Patch(), Patch()
    for k, v in eje.items():
        p_comp['layout']['xaxis'][k] = v
        if k != 'range':
            p_senal['layout']['xaxis'][k] = v
    patch_anios(fig_s, p_senal, rango)
    patch_anios(fig_c, p_comp, rango)
    return p_comp, p_senal

@app.callback(Output('f_anual', 'figure'), Input('f_modo', 'value'))
def _fuentes(modo):
    return fig_fuentes_anual(modo)

@app.callback(Output('banner', 'children'), Output('v_calidad', 'children'), Output('ahora', 'children'),
              Input('refresco', 'n_intervals'), prevent_initial_call=True)
def _banner(_):
    t, _e = datos_portal()
    return banner(), panel_calidad(t), ahora_mismo()

@app.callback(Output('desde_visita', 'children'), Output('visita', 'data'), Input('url', 'pathname'),
              State('visita', 'data'))
def _visita(_, desde):
    return resumen_visita(desde)

@app.callback(Output('cronologia', 'figure'), Input('ref', 'value'))
def _c(ref): return fig_cronologia(ref)

@app.callback(Output('serie', 'figure'), Input('var', 'value'))
def _s(var): return fig_serie(var)

@app.callback(Output('centrales', 'figure'), Input('mes_c', 'value'))
def _ce(mes): return fig_centrales(mes)

@app.callback(Output('versiones', 'figure'), Input('var_v', 'value'), Input('mes_v', 'value'))
def _v(var, mes): return fig_versiones(var, mes)

if __name__ == '__main__':
    app.run(debug=False)
