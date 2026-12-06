"""Figuras de resultados para la memoria (PNG 200 ppp)."""
import sys, pathlib
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from detectar import RACIONAMIENTOS

D, F = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
AZUL, NARANJA, TXT, TXT2, GRIS = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#bbbbbb',
                     'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.spines.top': False, 'axes.spines.right': False})
p = pd.read_csv(D / 'panel_consolidado.csv', parse_dates=['mes'], index_col='mes')
rt = pd.read_csv(D / 'alertas_tiempo_real.csv', parse_dates=['mes', 'fecha_publicacion'])

def sombrear(ax, etiqueta=False):
    for n, i, f in RACIONAMIENTOS:
        ax.axvspan(pd.Timestamp(i), pd.Timestamp(f), color=GRIS, zorder=0, lw=0)
        if etiqueta:
            ax.text(pd.Timestamp(i), 1.02, n, transform=ax.get_xaxis_transform(), fontsize=8, color=TXT2)

# Figura 1: variables de alerta con alertas STL en tiempo real
vars_ = [('cuota_hidraulica', 'Cuota hidráulica de la producción (%)', 100, 'cuota_hidraulica'),
         ('cuota_importacion', 'Importación / (producción + importación) (%)', 100, 'cuota_importacion'),
         ('liquidos_dia', 'Combustibles líquidos (Mgal por mes de 30 días)', None, 'liquidos_dia'),
         ('produccion_dia', 'Producción neta (GWh/día)', None, 'produccion_dia')]
fig, axs = plt.subplots(4, 1, figsize=(8, 8.6), sharex=True)
for ax, (v, titulo, esc, clave) in zip(axs, vars_):
    y = p[v]
    if v == 'liquidos_dia': y = np.expm1(y)
    if v == 'produccion_dia': y = np.exp(y)
    if esc: y = y * esc
    sombrear(ax, etiqueta=(ax is axs[0]))
    ax.plot(y.index, y, color=AZUL, lw=1.6)
    al = rt[rt.stl_variables.fillna('').str.contains(clave)]
    ax.scatter(al.mes, y.reindex(al.mes), s=36, color=NARANJA, edgecolor='white', lw=1.2, zorder=3,
               label='Alerta STL en tiempo real (mes del dato)')
    ax.set_title(titulo, loc='left', fontsize=9.5, color=TXT)
    ax.grid(axis='y', color='#eeeeee', lw=0.8)
axs[0].legend(loc='lower left', frameon=False, fontsize=8)
axs[-1].xaxis.set_major_locator(mdates.YearLocator()); axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
fig.text(0.01, 0.005, 'Sombreado: periodos de racionamiento. Fuente: elaboración propia a partir de 117 Informes Ejecutivos '
         'de Gestión de CENACE (2017-2026).', fontsize=7.5, color=TXT2)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(F / 'fig1_variables_alertas.png', dpi=200); plt.close(fig)

# Figura 2: efecto del retraso de publicación (mes del dato vs fecha de publicación) 2022-10 a 2025-01
r = rt[(rt.mes >= '2022-09-01') & (rt.mes <= '2025-01-01')]
fig, ax = plt.subplots(figsize=(8, 2.8))
sombrear(ax, etiqueta=True)
fin = r.mes + pd.offsets.MonthEnd(0)
a = r[r.stl]
for (_, x), f in zip(a.iterrows(), fin[r.stl]):
    ax.plot([f, x.fecha_publicacion], [1, 0], color='#bbbbbb', lw=1, zorder=1)
ax.scatter(fin[r.stl], np.ones(r.stl.sum()), s=40, color=AZUL, edgecolor='white', lw=1.2, zorder=3,
           label='Cierre del mes con señal')
ax.scatter(a.fecha_publicacion, np.zeros(len(a)), s=40, color=NARANJA, edgecolor='white', lw=1.2, zorder=3,
           label='Publicación del informe que la contiene')
ax.set_yticks([0, 1], ['Publicación', 'Cierre del mes']); ax.set_ylim(-0.6, 1.6)
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.legend(loc='upper left', frameon=False, fontsize=8, ncol=2, bbox_to_anchor=(0, 1.32))
ax.spines['left'].set_visible(False)
fig.text(0.01, 0.01, 'Alertas STL (configuración principal). Sombreado: racionamientos. Fuente: elaboración propia.',
         fontsize=7.5, color=TXT2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(F / 'fig2_retraso_publicacion.png', dpi=200); plt.close(fig)

# Figura 3: revisiones entre versiones publicadas
v = pd.read_csv(D / 'vintages.csv', parse_dates=['mes'])
rv = v.dropna(subset=['revision_pct'])
rv = rv[rv.valor_previo.abs() > 0.5]
t = (rv.assign(rev=rv.revision_pct.abs() > 0.5).groupby('variable').rev.mean().sort_values() * 100)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(t.index, t.values, color=AZUL, height=0.6)
for i, val in enumerate(t.values):
    ax.text(val + 0.3, i, f'{val:.1f} %', va='center', fontsize=8, color=TXT)
ax.set_xlabel('% de versiones que cambian más de 0,5 % respecto a la versión anterior')
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
fig.tight_layout(); fig.savefig(F / 'fig3_revisiones.png', dpi=200); plt.close(fig)
print('ok')
