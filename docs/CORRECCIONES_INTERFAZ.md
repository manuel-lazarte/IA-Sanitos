# Correcciones de interfaz y presentación de IA-Sanitos

Base: `dd77822dc7b0073bcb80ea5b56729307802f4d94`.

- BUG-001 a 004: tema claro en `.streamlit/config.toml`, eliminación de fondos globales CSS que competían con el tema nativo. Los usuarios pueden cambiar el tema sin que el CSS fuerce un fondo claro.
- BUG-005: comentarios y mensajes de disponibilidad coherentes con BERTopic implementado.
- BUG-006 y 007: confirmación según los métodos ejecutados y resumen BERTopic con temas, atípicos, cobertura y diversidad.
- BUG-008 y 009: etiquetas de tema sin palabras duplicadas, texto ajustable en varias líneas.
- BUG-010: NPMI comparable solo para LDA/NMF, pendiente para BERTopic; diversidad no equivale a precisión.
- BUG-011: descripción de representantes según el modelo, no distancia a un centro ficticio.
- BUG-012: lectura de semilla efectiva de UMAP o configuración solicitada (con compatibilidad con formato anterior).
- BUG-013 y 014: selectores CSV/TXT antes del botón; permanecen visibles si se pulsa sin archivo.
- BUG-015: textos coherentes con la selección de modelos.

Además: tarjetas BERTopic excluyen atípicos del tema cero, selección por ID real de tema, gráfico etiqueta -1 como sin grupo y se ofrece lista filtrada de atípicos. Se mantiene la selección de parámetros al navegar; el reanálisis conserva los modelos del análisis vigente. La carga TXT rechaza nombres duplicados para evitar sobreescrituras accidentales. No se modifican los algoritmos, corpus ni dependencias.

## Verificación antes de integrar

En el entorno virtual original (Python 3.11 y dependencias instaladas):

```bash
python -m pytest -q
RUN_BERTOPIC_INTEGRATION=1 python -m pytest -q
python -m streamlit run app.py
```

Pruebas manuales: iniciar sin `--theme.base light`, comprobar tema claro y oscuro; seleccionar CSV y TXT y pulsar Cargar sin archivo; cargar demo, CSV y TXT válidos; analizar con y sin BERTopic; verificar los textos, métricas y semilla; aplicar filtros, seleccionar temas y comprobar atípicos; volver a analizar con otro K y usar Nuevo análisis. Con corpus real, comprobar que los conteos de grupos más atípicos suman el total.

Limitaciones de la comprobación en el entorno de preparación: no dispone de Streamlit, es_core_news_sm ni pila BERTopic instalada; no se pudieron instalar allí. Las pruebas parciales ejecutan funciones puras y simulan los controles de la UI, no un navegador real. Las pruebas completas e integración semántica deben ejecutarse en el entorno original. No se implementa una nueva métrica NPMI de BERTopic, dado que es trabajo metodológico independiente.
