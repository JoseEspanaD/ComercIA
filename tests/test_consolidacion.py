import os
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_openai import ChatOpenAI

import buscar
from extraer import extraer_paginas


class ConsolidacionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "prueba", "MLFLOW_TRACKING_URI": ""}):
            from agente import agente
            from api import app
        cls.agente = agente
        cls.tipo_modelo = ChatOpenAI
        cls.app = app

    def test_variantes_exactas_se_resuelven_sin_modelo_y_quedan_en_memoria(self):
        sesion = uuid4().hex
        with patch.object(self.tipo_modelo, "_generate", side_effect=AssertionError("Llamada al modelo")):
            with TestClient(self.app) as cliente:
                respuesta = cliente.post("/preguntar", json={"texto": "Short Rib", "session_id": sesion})

        self.assertEqual(respuesta.status_code, 200)
        resultado = respuesta.json()
        self.assertEqual(len(resultado["opciones"]), 3)
        estado = self.agente.get_state({"configurable": {"thread_id": sesion}})
        self.assertEqual(len(estado.values["opciones_pendientes"]), 3)
        self.assertFalse(estado.values["intentos"])
        self.assertIn("Prime (congelado)", estado.values["salida"]["respuesta"])

    def test_fallo_del_modelo_se_limita_a_un_intento_y_permite_otra_consulta(self):
        sesion = uuid4().hex
        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "prueba"}),
            patch.object(self.tipo_modelo, "_generate", side_effect=TimeoutError) as modelo,
            TestClient(self.app) as cliente,
        ):
            fallo = cliente.post("/preguntar", json={"texto": "¿Cuál es el calibre de la tilapia?", "session_id": sesion})
            self.assertEqual(fallo.status_code, 200)
            self.assertIn("No pude verificar ese dato", fallo.json()["respuesta"])
            self.assertFalse(any(fuente["extracto"] for fuente in fallo.json()["evidencias"]))
            respuesta = cliente.post("/preguntar", json={"texto": "¿Y cuánto pesa la caja?", "session_id": sesion})
        self.assertEqual(respuesta.status_code, 200)
        self.assertIn("10 lb netas", respuesta.json()["respuesta"])
        modelo.assert_called_once()

    def test_tarima_sin_datos_con_ficha_seleccionada_se_resuelve_sin_modelo(self):
        datos = {
            "texto": "¿Cuánto pesa en total en libras una tarima completa de este producto?",
            "id_producto": "panamei_tilapia",
            "session_id": uuid4().hex,
        }
        with patch.object(self.tipo_modelo, "_generate", side_effect=AssertionError("Llamada al modelo")):
            with TestClient(self.app) as cliente:
                respuesta = cliente.post("/preguntar", json=datos)

        self.assertEqual(respuesta.status_code, 200)
        resultado = respuesta.json()
        self.assertIn("no indica cuántas cajas contiene", resultado["respuesta"])
        self.assertIn("10 lb netas por caja", resultado["respuesta"])
        self.assertEqual(resultado["herramientas"], ["obtener_ficha"])
        self.assertEqual(resultado["evidencias"][0]["pagina"], 1)

    def test_el_cache_se_invalida_si_se_reemplaza_el_pdf(self):
        with TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "ficha.pdf"
            copyfile("fichas/panamei_tilapia_filete.pdf", ruta)
            paginas = extraer_paginas(ruta)
            self.assertIn("Net case weight: 10 LB", paginas[0])
            paginas.clear()
            self.assertIn("Net case weight: 10 LB", extraer_paginas(ruta)[0])
            copyfile("fichas/panamei_swai_filete.pdf", ruta)
            self.assertIn("Net case weight: 15 LB", extraer_paginas(ruta)[0])

    def test_nombre_o_id_exacto_distingue_variantes_en_catalogo_ampliado(self):
        fichas = [{
            "id": f"merluza_lote_{lote:03}", "producto": f"Merluza austral lote {lote:03}",
            "sinonimos": ["merluza"], "proveedor": "Ejemplo",
        } for lote in range(100)]
        with patch.object(buscar, "catalogo", fichas):
            for consulta in ("Merluza austral lote 083", "merluza_lote_083"):
                with self.subTest(consulta=consulta):
                    resultado = buscar.buscar_producto(consulta)
                    self.assertEqual(resultado["estado"], "encontrado")
                    self.assertEqual(resultado["candidatos"][0]["id"], "merluza_lote_083")
            self.assertEqual(buscar.buscar_producto("merluza")["estado"], "ambiguo")
