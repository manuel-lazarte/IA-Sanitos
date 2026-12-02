"""Regresiones de los bugs de interfaz: no descargan modelos ni entrenan IA.

Los controles se simulan de forma explícita para comprobar el orden y los
mensajes. La comprobación visual real se realiza con Streamlit/navegador.
"""
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
import pytest

import app
from ui import adaptadores, estilos


class Archivo(BytesIO):
    def __init__(self, nombre, datos):
        super().__init__(datos)
        self.name = nombre


class Pantalla:
    def __init__(self, fuente="Archivo CSV", archivos=None, pulsado=True, incluir=True):
        self.fuente = fuente
        self.archivos = archivos
        self.pulsado = pulsado
        self.incluir = incluir
        self.session_state = {}
        self.eventos = []

    def radio(self, *args, **kwargs):
        return self.fuente

    def file_uploader(self, *args, **kwargs):
        self.eventos.append(("selector", kwargs["key"]))
        return self.archivos

    def button(self, texto, **kwargs):
        self.eventos.append(("boton", texto))
        return self.pulsado and kwargs.get("key") in ("btn_cargar", "btn_analizar")

    def spinner(self, *args, **kwargs):
        return nullcontext()

    def expander(self, *args, **kwargs):
        return nullcontext()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def columns(self, n, **kwargs):
        return [self] * (n if isinstance(n, int) else len(n))

    def slider(self, *args, **kwargs):
        return kwargs["value"]

    def checkbox(self, *args, **kwargs):
        return self.incluir

    def selectbox(self, label, options, **kwargs):
        return options[0]

    def text_input(self, *args, **kwargs):
        return ""

    def __getattr__(self, nombre):
        def registrar(*args, **kwargs):
            self.eventos.append((nombre, *args))
        return registrar


@pytest.mark.parametrize("fuente,archivos,clave", [
    ("Archivo CSV", None, "archivo_csv"), ("Archivos TXT", [], "archivos_txt")])
def test_selector_se_muestra_antes_de_cargar_y_no_desaparece(monkeypatch, fuente, archivos, clave):
    pantalla = Pantalla(fuente, archivos)
    monkeypatch.setattr(app, "st", pantalla)
    app.paso_cargar()
    assert pantalla.eventos.index(("selector", clave)) < pantalla.eventos.index(("boton", "Cargar"))
    assert any(e[0] == "warning" and "Primero selecciona" in e[1] for e in pantalla.eventos)
    assert "df" not in pantalla.session_state


@pytest.mark.parametrize("fuente", ["Archivo CSV", "Archivos TXT", "Corpus demo (sintético)"])
def test_carga_desde_los_tres_origenes(monkeypatch, fuente):
    if fuente == "Archivo CSV":
        archivos = Archivo("noticia.csv", b"titulo,medio,fecha,url,contenido\nA,M,2026-01-01,,Un texto con varias palabras utiles\n")
    elif fuente == "Archivos TXT":
        archivos = [Archivo("noticia.txt", b"Un texto con varias palabras utiles")]
    else:
        archivos = None
    pantalla = Pantalla(fuente, archivos)
    monkeypatch.setattr(app, "st", pantalla)
    app.paso_cargar()
    assert len(pantalla.session_state["df"]) == (30 if fuente.startswith("Corpus") else 1)
    assert any(e[0] == "success" for e in pantalla.eventos)


def test_semilla_efectiva_y_compatibilidad():
    assert app.semilla_bertopic({"configuracion": {"solicitada": {"semilla": 42}, "umap": {"random_state": 17}}}) == 17
    assert app.semilla_bertopic({"configuracion": {"solicitada": {"semilla": 42}}}) == 42
    assert app.semilla_bertopic({"configuracion": {"semilla": 0}}) == 0
    assert app.semilla_bertopic({}) is None


def test_ids_no_contiguos_y_atipicos():
    temas = [{"tema": 0}, {"tema": 4}]
    assert app.tema_activo(temas, 4) == temas[1]
    assert app.tema_activo(temas, 1) == temas[0]
    assert app.etiquetas_temas({-1: 2, 4: 1}) == ["Sin grupo (-1)", "T5"]
    assert adaptadores.conteo_por_tema(np.array([[1,0],[0,0],[0,1]]), np.arange(3), [0,-1,1]) == [1,1]


def pipeline_mini(incluir):
    df = pd.DataFrame({"titulo": ["A", "B", "C"], "medio": ["M"]*3,
                       "fecha": ["2026-01-01"]*3, "url": [""]*3,
                       "contenido": ["texto uno", "texto dos", "texto tres"]})
    resumen = {"n_temas": 2, "temas": [{"tema": 0}], "coherencia": .2, "diversidad": 1.0}
    resultado = {"df": df, "textos_procesados": ["uno", "dos", "tres"],
                 "resumenes": {"LDA": resumen, "NMF": resumen}}
    if incluir:
        resultado["resumenes"]["BERTopic"] = {
            "n_documentos": 3, "n_temas": 1, "temas": [{"tema": 4, "palabras": ["agua", "riego"], "coherencia": None,
                         "pesos_ctfidf": [.4,.3], "representativos": [1], "doc_ids": [1,2]}],
            "coherencia": None, "diversidad": 1., "atipicos": {"cantidad": 1, "doc_ids": [0]},
            "asignaciones": [-1,4,4], "distribucion": {-1:1,4:2},
            "configuracion": {"solicitada": {"semilla": 42}, "umap": {"random_state": 42}}}
    return resultado


@pytest.mark.parametrize("incluir", [False, True])
def test_mensaje_y_resumen_modelos(monkeypatch, incluir):
    pantalla = Pantalla(incluir=incluir)
    resultado = pipeline_mini(incluir)
    pantalla.session_state["df"] = resultado["df"]
    monkeypatch.setattr(app, "st", pantalla)
    monkeypatch.setattr(app, "ejecutar_pipeline", lambda *a, **k: resultado)
    app.paso_analizar()
    exito = next(e[1] for e in pantalla.eventos if e[0] == "success")
    assert ("BERTopic" in exito) is incluir
    assert (("metric", "Temas descubiertos", 1) in pantalla.eventos) is incluir
    assert (("metric", "Noticias sin grupo", 1) in pantalla.eventos) is incluir
    assert (("metric", "Cobertura", "66.67%") in pantalla.eventos) is incluir
    if incluir:
        assert app.tabla_comparativa(resultado).loc["Semilla", "BERTopic"] == "42"


def test_explorar_bertopic_ids_reales_y_conteos(monkeypatch):
    pantalla = Pantalla(pulsado=False)
    pantalla.session_state.update(pipeline=pipeline_mini(True), metodo="BERTopic", tema_sel=4)
    monkeypatch.setattr(app, "st", pantalla)
    monkeypatch.setattr(app, "_detalles_metodologicos", lambda *a: None)
    app.paso_explorar()
    botones = [e[1] for e in pantalla.eventos if e[0] == "boton"]
    assert "✓ T5 · agua, riego · 2 noticias" in botones
    assert any(e[0] == "caption" and "sin probabilidades inventadas" in e[1] for e in pantalla.eventos)
    assert any(e[0] == "dataframe" and list(e[1]["titulo"]) == ["A"] for e in pantalla.eventos)


def test_configuracion_tema_y_css():
    ruta = Path(app.__file__).parent / ".streamlit" / "config.toml"
    config = tomllib.loads(ruta.read_text())
    assert config["theme"]["base"] == "light"
    assert ".stApp { background:" not in estilos.CSS
    assert "white-space: normal" in estilos.CSS
