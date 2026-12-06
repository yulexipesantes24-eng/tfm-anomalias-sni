"""Dashboard (Plotly Dash) orientado a las tareas de evaluación del TFM.

Ejecutar desde la carpeta del proyecto:  python src/app.py data   ->  http://127.0.0.1:8050
Todas las series son mensuales. Cada vista indica qué pregunta responde y cómo se lee."""
import sys, pathlib
import pandas as pd, numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from detectar import RACIONAMIENTOS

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
    return fig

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
    return fig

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
    return fig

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
    return fig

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
    return fig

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

ESTILO_H = {'marginTop': '36px', 'marginBottom': '6px'}
app = Dash(__name__, title='Anomalías del SNI')
app.layout = html.Div(style={'fontFamily': 'sans-serif', 'maxWidth': '1100px', 'margin': 'auto', 'paddingBottom': '40px'}, children=[
    html.H2('Anomalías operativas del Sistema Nacional Interconectado (abril 2017 - octubre 2026)'),
    html.P('Datos mensuales de los Informes Ejecutivos de Gestión de CENACE y del sistema SISDAT de ARCONEL. '
           'Las franjas grises son los racionamientos: R1 (27 oct - 16 dic 2023), R2 (16 - 30 abr 2024) y '
           'R3 (23 sep - 20 dic 2024).', style={'color': '#444'}),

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
])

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
