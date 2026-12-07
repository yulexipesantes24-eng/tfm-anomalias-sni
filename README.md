# Detección y exploración visual de anomalías operativas del Sistema Nacional Interconectado del Ecuador

Trabajo Fin de Máster · Máster en Análisis y Visualización de Datos Masivos · Yulexi Pesantes

El proyecto responde a una pregunta: **¿los datos públicos del sector eléctrico ecuatoriano podían avisar a tiempo de la crisis de 2023-2024?** Tiene dos partes:

1. **Estudio retrospectivo (2017-2026).** Usa los informes mensuales de CENACE con todas sus versiones publicadas y los datos por central de ARCONEL. Evalúa sin información futura si las anomalías se detectaron antes de los racionamientos.
2. **Vigilancia diaria.** Descarga automáticamente el portal de Información Operativa de CENACE, va construyendo el histórico diario que no existe públicamente y avisa cuando detecta una señal atípica.

## Estructura

```
src/
  extraer.py          PDF de CENACE -> tabla larga (mes deducido del informe, formato numérico detectado por informe)
  normalizar.py       nombres canónicos + tabla de versiones (vintages) con fecha de publicación y revisiones
  composicion.py      composición de la producción de cada informe (hidráulica, térmica, no convencional)
  sisdat.py           exportaciones de SISDAT (ARCONEL) por unidad + contraste con CENACE
  detectar.py         detección retrospectiva y en tiempo real + evaluación por evento
  sensibilidad.py     evaluación con distintas configuraciones de parámetros
  figuras.py          figuras de la memoria
  figura_evolucion.py figura 4: evolución de la energía hidráulica frente a lo habitual (2020-2026)
  figura_fuentes.py   figuras 5 y 6: energía por fuente, anual y mes a mes (2001-2026)
  evaluacion_final.py evaluación final sin información futura (OE3): 4 racionamientos, permutación y sensibilidad
  app.py              dashboard (Plotly Dash)
  portal_cenace.py    descarga y lectura del portal de Información Operativa
  situacion.py        señal, umbrales, bitácora y comprobaciones de datos de la pestaña Vigilancia
  vigilancia.py       vigilancia diaria con p-valores conformes (versión inicial)
tests/                pruebas automáticas (pytest)
data/
  crudo/              originales (no se suben; ver data/crudo/README.md)
  procesado/          resultados del estudio retrospectivo
  portal/AAAA-MM/     capturas del portal guardadas automáticamente
docs/figuras/         figuras de resultados
materiales_evaluacion/  materiales de la evaluación con usuarios
.github/workflows/    captura automática del portal y pruebas
```

## Cómo reproducir

```bash
pip install -r requirements.txt

# Estudio retrospectivo
python src/extraer.py      data/crudo/informes_cenace data/procesado/crudo.csv
python src/normalizar.py   data/procesado/crudo.csv data/procesado/vintages.csv
python src/composicion.py  data/crudo/informes_cenace data/procesado/composicion.csv
python src/sisdat.py       data/crudo/sisdat_arconel data/procesado
python src/detectar.py     data/procesado
python src/sensibilidad.py data/procesado
python src/figuras.py      data/procesado docs/figuras
python src/figura_evolucion.py data/procesado data/portal docs/figuras
python src/figura_fuentes.py   data/procesado docs/figuras
python src/evaluacion_final.py data/procesado

# Dashboard
python src/app.py data/procesado data/portal   # http://127.0.0.1:8050

# Vigilancia diaria (también la ejecuta GitHub Actions dos veces al día)
python src/portal_cenace.py data/portal
python src/vigilancia.py    data/portal

# Pruebas
pytest -q tests
```

## Fuentes de datos

| Fuente | Qué aporta | Resolución | Fecha de publicación |
|---|---|---|---|
| CENACE, Informes Ejecutivos de Gestión | Producción, importación, combustibles, demanda; 13 meses por informe | Mensual, abril 2017 - octubre 2026 | Sí (portada o metadatos del PDF) |
| ARCONEL, SISDAT BI ("Energía Producida") | Producción por unidad y central | Mensual, enero 2017 - septiembre 2026 | No (datos ya revisados) |
| CENACE, portal de Información Operativa | Producción por tipo y central, curva cada 30 min, demanda por distribuidora | Diaria, desde el inicio de las capturas | Sí (fecha de captura) |

## Decisiones metodológicas principales

1. **El mes de cada valor** se deduce del mes del informe (cada informe cubre de M-12 a M); la cabecera del PDF solo se usa para comprobar.
2. **Formato numérico**: unos informes usan el formato inglés (2,038 / 20.89) y otros el español; se detecta en cada informe.
3. **Fecha de publicación**: se toma de la portada; si falta, de los metadatos del PDF (se declara como limitación).
4. **Tiempo real**: en cada fecha solo se usa lo publicado hasta ese día. El residuo es el error de predicción a un paso, y la escala se calcula con errores anteriores.
5. **SISDAT**: el archivo exportado no trae el año, que se toma del nombre del archivo y se verifica con CENACE. Se usa solo en el análisis retrospectivo y la validación.
6. **Portal**: no ofrece histórico, así que cada captura se guarda con su fecha y hora UTC. Se hacen dos capturas al día, identificándose como proyecto académico; el `robots.txt` del sitio no restringe esta sección.
7. **Racionamientos de referencia**: R1 del 27-10 al 16-12-2023, R2 del 16 al 30-04-2024 y R3 del 23-09 al 20-12-2024. Hay un escenario alternativo con R3 desde el primer apagón nacional, el 18-09-2024.

## Licencia

Código bajo licencia MIT. Los datos pertenecen a sus fuentes (CENACE, ARCONEL) y se usan con fines académicos.
