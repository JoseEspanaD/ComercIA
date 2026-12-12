import os
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI


def llamada_del_modelo(nombre, argumentos):
    mensaje = AIMessage(content="", tool_calls=[{
        "name": nombre, "args": argumentos, "id": uuid4().hex,
    }])
    return ChatResult(generations=[ChatGeneration(message=mensaje)])


class ContratoApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "prueba", "MLFLOW_TRACKING_URI": ""}):
            from api import app
        cls.app = app

    def setUp(self):
        self.modelo = self.enterContext(patch.object(
            ChatOpenAI, "_generate", side_effect=AssertionError("Llamada inesperada al modelo"),
        ))
        self.transcribir = self.enterContext(patch(
            "api.transcribir", side_effect=AssertionError("Transcripción no simulada"),
        ))
        self.cliente = self.enterContext(TestClient(self.app))

    def test_listado_de_pescado_entrega_un_enlace_al_pdf(self):
        respuesta = self.cliente.get("/productos", params={"categoria": "pescado"})
        self.assertEqual(respuesta.status_code, 200)
        productos = respuesta.json()
        self.assertEqual({producto["categoria"] for producto in productos}, {"pescado"})
        tilapia = next(producto for producto in productos if producto["id"] == "panamei_tilapia")
        ficha = self.cliente.get(urlsplit(tilapia["url_pdf"]).path)
        self.assertEqual(ficha.status_code, 200)
        self.assertEqual(ficha.headers["content-type"], "application/pdf")
        self.assertTrue(ficha.content.startswith(b"%PDF-"))

    def test_saludo_devuelve_el_contrato_de_chat_sin_llamar_al_modelo(self):
        respuesta = self.cliente.post("/preguntar", json={"texto": "Hola", "session_id": uuid4().hex})
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        self.assertIn("¡Hola!", datos["respuesta"])
        self.assertEqual(datos["herramientas"], [])
        self.assertEqual(datos["evidencias"], [])
        self.assertEqual(datos["opciones"], [])
        self.assertIsNone(datos["transcripcion"])
        self.assertRegex(respuesta.headers["Server-Timing"], r"^agente;dur=\d+\.\d$")
        self.modelo.assert_not_called()

    def test_seleccion_explicita_y_evidencia_de_seguimiento_por_sesion(self):
        from agente import PRODUCTOS, link_pdf
        from evidencia import leer_ficha

        producto = PRODUCTOS["swift_brisket"]
        _, ficha = leer_ficha(producto, link_pdf(producto))

        def respuesta_documentada(texto, etiqueta):
            pagina, renglon = next(
                (pagina, renglon)
                for pagina, lineas in enumerate(ficha["paginas"], 1)
                for renglon, linea in enumerate(lineas, 1)
                if linea.startswith(etiqueta)
            )
            return llamada_del_modelo("RespuestaDocumentada", {
                "respuesta": texto,
                "referencias": [{
                    "id_producto": producto["id"],
                    "pagina": pagina,
                    "linea_inicio": renglon,
                    "linea_fin": renglon,
                }],
            })

        self.modelo.side_effect = [
            llamada_del_modelo("obtener_ficha", {"id_producto": producto["id"]}),
            respuesta_documentada("Contiene cuatro piezas por caja.", "Whole Pieces/Box:"),
            respuesta_documentada("El peso promedio por caja es 60 lb.", "Avg Wgt/Box"),
            llamada_del_modelo("RespuestaDocumentada", {"respuesta": "¿De qué producto necesitas esa información?"}),
        ]
        sesion = uuid4().hex
        pregunta = "¿Cuántas piezas trae cada caja?"
        inicial = self.cliente.post("/preguntar", json={
            "texto": pregunta, "session_id": sesion, "id_producto": producto["id"],
        })
        self.assertEqual(inicial.status_code, 200)
        self.assertIn("Whole Pieces/Box: 4", inicial.json()["evidencias"][0]["extracto"])
        entrada = self.modelo.call_args_list[0].args[0]
        self.assertTrue(any(
            isinstance(m, SystemMessage) and "id=swift_brisket" in m.content for m in entrada
        ))

        seguimiento = {"texto": "¿Y cuánto pesa cada caja?", "session_id": sesion}
        continuacion = self.cliente.post("/preguntar", json=seguimiento)
        self.assertEqual(continuacion.status_code, 200)
        resultado = continuacion.json()
        self.assertEqual(resultado["herramientas"], [])
        fuente, = resultado["evidencias"]
        self.assertIn("Avg Wgt/Box (lbs): 60", fuente["extracto"])
        self.assertEqual(fuente["url_pdf"], f"/fichas/{producto['archivo']}#page={fuente['pagina']}")

        nueva_sesion = self.cliente.post("/preguntar", json={**seguimiento, "session_id": uuid4().hex})
        self.assertEqual(nueva_sesion.status_code, 200)
        self.assertEqual(nueva_sesion.json()["evidencias"], [])
        entrada = self.modelo.call_args.args[0]
        self.assertEqual([m.content for m in entrada if isinstance(m, HumanMessage)], [seguimiento["texto"]])

    def test_audio_transcrito_consulta_el_producto_seleccionado(self):
        from api import consultar

        nota = b"nota de prueba"
        pregunta = "¿Cuánto pesa en total en libras una tarima completa de este producto?"
        sesion = uuid4().hex

        def transcripcion_local(ruta):
            self.assertEqual(ruta.suffix, ".webm")
            self.assertEqual(ruta.read_bytes(), nota)
            return pregunta

        self.transcribir.side_effect = transcripcion_local
        with patch("api.consultar", wraps=consultar) as consulta:
            respuesta = self.cliente.post(
                "/audio", data={"session_id": sesion, "id_producto": "panamei_tilapia"},
                files={"archivo": ("nota.webm", nota, "audio/webm")},
            )
        self.assertEqual(respuesta.status_code, 200)
        datos = respuesta.json()
        self.assertEqual(datos["transcripcion"], pregunta)
        self.assertIn("no indica cuántas cajas contiene", datos["respuesta"])
        self.assertEqual(datos["evidencias"][0]["id_producto"], "panamei_tilapia")
        self.assertRegex(respuesta.headers["Server-Timing"], r"^transcripcion;dur=\d+\.\d, agente;dur=\d+\.\d$")
        self.transcribir.assert_called_once()
        self.assertFalse(self.transcribir.call_args.args[0].exists())
        consulta.assert_called_once_with(pregunta, sesion, id_producto="panamei_tilapia")
        self.modelo.assert_not_called()

    def test_rechaza_producto_desconocido_antes_de_procesar_texto_o_audio(self):
        texto = self.cliente.post("/preguntar", json={"texto": "Hola", "id_producto": "inexistente"})
        audio = self.cliente.post(
            "/audio", data={"id_producto": "inexistente"},
            files={"archivo": ("nota.webm", b"nota", "audio/webm")},
        )
        self.assertEqual(texto.status_code, 404)
        self.assertEqual(audio.status_code, 404)
        self.transcribir.assert_not_called()
        self.modelo.assert_not_called()

    def test_comparacion_entrega_dos_fichas_en_el_orden_solicitado(self):
        ids = ["panamei_swai", "panamei_tilapia"]
        respuesta = self.cliente.post("/comparar", json={"ids": ids})
        self.assertEqual(respuesta.status_code, 200)
        fichas = respuesta.json()
        self.assertEqual([ficha["id"] for ficha in fichas], ids)
        for ficha in fichas:
            with self.subTest(producto=ficha["id"]):
                peso = next(campo for campo in ficha["campos"] if campo["titulo"] == "Peso declarado")
                fuente = peso["datos"][0]["fuente"]
                self.assertEqual(fuente["id_producto"], ficha["id"])
                self.assertEqual(urlsplit(fuente["url_pdf"]).path, urlsplit(ficha["url_pdf"]).path)
                self.assertEqual(urlsplit(fuente["url_pdf"]).fragment, f"page={fuente['pagina']}")
        self.assertEqual(self.cliente.post("/comparar", json={"ids": [ids[0], ids[0]]}).status_code, 422)
        self.assertEqual(self.cliente.post("/comparar", json={"ids": [ids[0], "inexistente"]}).status_code, 404)
