import os
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns
from unittest.mock import Mock, patch
from uuid import uuid4

import mlflow
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from mlflow.tracking import MlflowClient

from bitacora import EXPERIMENTO, huella, resumir_texto
from flujo_consulta import InterpretacionConsulta, crear_flujo, ejecutar_flujo


class BitacoraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        carpeta = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.enterClassContext(patch.dict(os.environ, {
            "OPENROUTER_API_KEY": "credencial-no-publicable",
            "MLFLOW_TRACKING_URI": f"sqlite:///{carpeta / 'bitacora.db'}",
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "false",
        }))
        from api import app

        cls.app = app
        cls.id_experimento = MlflowClient().create_experiment(
            EXPERIMENTO, artifact_location=(carpeta / "artefactos").as_uri(),
        )

    @classmethod
    def buscar_trazas(cls):
        return mlflow.search_traces(locations=[cls.id_experimento], return_type="list", flush=True)

    def setUp(self):
        self.modelo = self.enterContext(patch.object(
            ChatOpenAI, "_generate", side_effect=AssertionError("Llamada al modelo sin simular"),
        ))
        self.cliente = self.enterContext(TestClient(self.app, raise_server_exceptions=False))
        self.preexistentes = {traza.info.trace_id for traza in self.buscar_trazas()}

    def trazas_nuevas(self):
        return [traza for traza in self.buscar_trazas() if traza.info.trace_id not in self.preexistentes]

    def traza_unica(self, nombres):
        traza, = self.trazas_nuevas()
        self.assertRegex(traza.info.tags["comercia.solicitud"], r"^[0-9a-f]{32}$")
        spans = traza.data.spans
        self.assertEqual([span.name for span in spans], nombres)
        raiz = spans[0]
        self.assertIsNone(raiz.parent_id)
        for span in spans:
            self.assertGreater(span.start_time_ns, 0)
            self.assertGreaterEqual(span.end_time_ns, span.start_time_ns)
            self.assertIsInstance(span.inputs, dict)
            self.assertIsInstance(span.outputs, dict)
            self.assertIsInstance(span.attributes["herramientas"], list)
            self.assertTrue(span.attributes["estado"])
            if span != raiz:
                self.assertEqual(span.parent_id, raiz.span_id)
                self.assertGreaterEqual(span.start_time_ns, raiz.start_time_ns)
                self.assertLessEqual(span.end_time_ns, raiz.end_time_ns)
        return traza

    def test_grafo_local_persiste_una_traza_con_tres_roles_y_la_respuesta(self):
        inferir = Mock(side_effect=AssertionError("La ruta local no llama al modelo"))
        texto = "¿Cuánto pesa la caja de tilapia?"
        sesion = "sesion-no-publicable"
        with patch("bitacora.time_ns", wraps=time_ns) as reloj_de_pared:
            estado = ejecutar_flujo(crear_flujo(inferir=inferir), {"texto": texto}, session_id=sesion)
        reloj_de_pared.assert_called_once()
        traza = self.traza_unica(["consulta", "recepcion", "evidencia", "respuesta"])
        raiz, recepcion, evidencia, respuesta = traza.data.spans
        self.assertEqual(traza.info.trace_metadata["mlflow.trace.session"], huella(sesion))
        self.assertEqual(raiz.inputs["consulta"], resumir_texto(texto))
        self.assertEqual(recepcion.outputs["decision"], "buscar")
        self.assertEqual(evidencia.attributes["herramientas"], ["buscar_producto", "obtener_ficha"])
        self.assertEqual(respuesta.outputs["decision"]["accion"], "cita")
        self.assertEqual(respuesta.outputs["respuesta"], resumir_texto(estado["salida"]["respuesta"]))
        self.assertEqual(raiz.outputs["respuesta"], respuesta.outputs["respuesta"])
        self.assertEqual(raiz.outputs["intentos"], [])
        for privado in (texto, sesion, "Net case weight", "panamei_tilapia", estado["salida"]["respuesta"]):
            self.assertNotIn(privado, traza.to_json())
        inferir.assert_not_called()

    def test_registra_solo_los_intentos_del_rol_y_tokens_disponibles(self):
        def inferir(esquema, instrucciones, entrada):
            if esquema is InterpretacionConsulta:
                return {"accion": "producto", "mencion": "tilapya"}
            pagina, inicio, fin = map(int, re.search(r"página (\d+), líneas (\d+)-(\d+) \| Size:", entrada).groups())
            return {
                "raw": AIMessage(
                    content="contenido-crudo-del-modelo",
                    usage_metadata={"input_tokens": 25, "output_tokens": 3, "total_tokens": 28},
                ),
                "parsed": {"referencias": [{
                    "id_producto": "panamei_tilapia", "pagina": pagina, "linea_inicio": inicio, "linea_fin": fin,
                }]},
            }

        ejecutar_flujo(
            crear_flujo(inferir=inferir), {"texto": "¿Cuál es el calibre de la tilapya?"}, session_id=uuid4().hex,
        )
        traza = self.traza_unica(["consulta", "recepcion", "evidencia", "respuesta"])
        raiz, recepcion, evidencia, respuesta = traza.data.spans
        self.assertEqual(recepcion.outputs["decision_inicial"], "interpretar")
        self.assertEqual(recepcion.outputs["intentos"], [{"tipo": "interpretacion", "estado": "ok"}])
        self.assertEqual(recepcion.attributes["herramientas"], ["modelo_estructurado"])
        self.assertEqual(respuesta.outputs["intentos"], [{
            "tipo": "sintesis", "estado": "ok", "tokens_entrada": 25, "tokens_salida": 3,
        }])
        self.assertEqual(raiz.outputs["intentos"], recepcion.outputs["intentos"] + respuesta.outputs["intentos"])
        self.assertNotIn("contenido-crudo-del-modelo", traza.to_json())
        self.assertNotIn("Size: 5 - 7 oz", traza.to_json())

    def test_correlaciona_aclaracion_y_rechazo_por_sesion_con_solicitudes_distintas(self):
        flujo = crear_flujo()
        sesion = "sesion-compartida-privada"
        ejecutar_flujo(flujo, {"texto": "Short Rib"}, session_id=sesion)
        ejecutar_flujo(flujo, {"texto": "Dime el precio de la tilapia"}, session_id=sesion)
        trazas = self.trazas_nuevas()
        self.assertEqual(len(trazas), 2)
        self.assertEqual({t.info.trace_metadata["mlflow.trace.session"] for t in trazas}, {huella(sesion)})
        self.assertEqual(len({t.info.tags["comercia.solicitud"] for t in trazas}), 2)
        por_accion = {t.data.spans[0].outputs["decision"]["accion"]: t.data.spans for t in trazas}
        self.assertEqual(por_accion["aclarar"][2].attributes["estado"], "ambigua")
        self.assertEqual(por_accion["aclarar"][2].attributes["herramientas"], ["buscar_producto"])
        self.assertEqual([s.name for s in por_accion["abstener"]], ["consulta", "recepcion", "respuesta"])
        self.assertEqual(por_accion["abstener"][1].attributes["estado"], "rechazada")

    def test_fallo_del_proveedor_queda_en_el_rol_aunque_el_turno_responda(self):
        estado = ejecutar_flujo(
            crear_flujo(inferir=Mock(side_effect=TimeoutError("mensaje-privado-del-proveedor"))),
            {"texto": "¿Cuál es el calibre de la tilapia?"}, session_id=uuid4().hex,
        )
        traza = self.traza_unica(["consulta", "recepcion", "evidencia", "respuesta"])
        respuesta = traza.data.spans[-1]
        self.assertEqual(respuesta.status.status_code.value, "ERROR")
        self.assertEqual(respuesta.outputs["decision"]["accion"], "abstener")
        self.assertEqual(respuesta.outputs["intentos"], [{"tipo": "sintesis", "estado": "error_proveedor"}])
        self.assertIn("No pude verificar", estado["salida"]["respuesta"])
        self.assertNotIn("mensaje-privado-del-proveedor", traza.to_json())

    def test_http_legado_y_grafo_comparten_una_sola_traza_por_solicitud(self):
        sesion = uuid4().hex
        datos = {"texto": "hola", "session_id": sesion}
        legado = self.cliente.post("/preguntar", json=datos)
        flujo = crear_flujo()

        def consultar_grafo(texto, session_id, *, id_producto):
            return ejecutar_flujo(flujo, {"texto": texto, "id_producto": id_producto}, session_id=session_id)["salida"]

        with patch("api.consultar", side_effect=consultar_grafo):
            grafo = self.cliente.post("/preguntar", json=datos)
        self.assertEqual(legado.status_code, 200)
        self.assertEqual(grafo.json(), legado.json())
        trazas = self.trazas_nuevas()
        self.assertEqual(len(trazas), 2)
        self.assertEqual({tuple(s.name for s in t.data.spans) for t in trazas}, {
            ("preguntar", "agente_anterior"), ("preguntar", "recepcion", "respuesta"),
        })
        for traza in trazas:
            self.assertEqual(traza.data.spans[0].outputs["codigo_http"], 200)
            self.assertEqual(traza.data.spans[0].outputs["respuesta"], resumir_texto(grafo.json()["respuesta"]))
            self.assertEqual(traza.info.trace_metadata["mlflow.trace.session"], huella(sesion))
        self.modelo.assert_not_called()

    def test_audio_registra_carga_transcripcion_y_respuesta_sin_datos_crudos(self):
        nota = b"contenido-privado-del-audio"
        texto = "transcripcion-privada"
        respuesta = "respuesta-privada"
        with patch("api.transcribir", return_value=texto), patch("api.consultar", return_value={
            "respuesta": respuesta, "herramientas": [], "evidencias": [],
        }):
            resultado = self.cliente.post("/audio", files={"archivo": ("nombre-privado.wav", nota, "audio/wav")})
        self.assertEqual(resultado.status_code, 200)
        traza = self.traza_unica(["audio", "carga_audio", "transcripcion"])
        raiz, carga, transcripcion = traza.data.spans
        self.assertEqual(carga.attributes["herramientas"], ["leer_archivo_audio"])
        self.assertEqual(transcripcion.attributes["herramientas"], ["transcribir"])
        self.assertEqual(transcripcion.outputs["transcripcion"], resumir_texto(resultado.json()["transcripcion"]))
        self.assertEqual(raiz.outputs["respuesta"], resumir_texto(resultado.json()["respuesta"]))
        for privado in (nota.decode(), texto, respuesta, "nombre-privado.wav", os.environ["OPENROUTER_API_KEY"]):
            self.assertNotIn(privado, traza.to_json())

    def test_audio_registra_errores_de_validacion_carga_y_transcripcion(self):
        archivo = {"archivo": ("nota.wav", b"nota", "audio/wav")}
        with patch("api.Path.write_bytes", side_effect=OSError("ruta-privada-de-audio")):
            carga = self.cliente.post("/audio", files=archivo)
        with patch("api.transcribir", side_effect=TimeoutError("token-privado-del-proveedor")):
            transcripcion = self.cliente.post("/audio", files=archivo)
        invalido = self.cliente.post("/audio", data={"session_id": "no-publicable"})
        self.assertEqual((carga.status_code, transcripcion.status_code, invalido.status_code), (500, 500, 422))
        trazas = {tuple(s.name for s in t.data.spans): t for t in self.trazas_nuevas()}
        self.assertEqual(set(trazas), {("audio",), ("audio", "carga_audio"), ("audio", "carga_audio", "transcripcion")})
        self.assertEqual(trazas[("audio",)].data.spans[0].outputs["etapa"], "carga_audio")
        for traza in trazas.values():
            self.assertEqual(traza.data.spans[-1].status.status_code.value, "ERROR")
            for privado in ("ruta-privada-de-audio", "token-privado-del-proveedor", "no-publicable"):
                self.assertNotIn(privado, traza.to_json())

    def test_comparacion_y_exportacion_solo_registran_metadatos(self):
        fichas = self.cliente.post("/comparar", json={"ids": ["panamei_tilapia", "swift_brisket"]})
        pdf = self.cliente.post("/resumen-tecnico/pdf", json={
            "titulo": "titulo-confidencial",
            "bloques": [{"tipo": "respuesta", "titulo": "respuesta", "texto": "texto-confidencial"}],
        })
        self.assertEqual((fichas.status_code, pdf.status_code), (200, 200))
        trazas = {t.data.spans[0].name: t for t in self.trazas_nuevas()}
        self.assertEqual(set(trazas), {"comparar", "exportar_resumen"})
        comparar = trazas["comparar"].data.spans[0]
        exportar = trazas["exportar_resumen"].data.spans[0]
        self.assertEqual(comparar.outputs["fichas"], 2)
        self.assertEqual(comparar.attributes["herramientas"], ["ficha_comparable"])
        self.assertEqual(exportar.outputs["bytes_pdf"], len(pdf.content))
        self.assertEqual(exportar.attributes["herramientas"], ["generar_pdf"])
        self.assertNotIn("confidencial", trazas["exportar_resumen"].to_json())

    def test_fallo_de_mlflow_se_advierte_y_conserva_la_respuesta_http(self):
        with patch("bitacora.mlflow.start_span_no_context", side_effect=OSError("detalle-secreto-de-mlflow")):
            with self.assertLogs("bitacora", level="WARNING") as avisos:
                resultado = self.cliente.post("/preguntar", json={"texto": "hola"})
        self.assertEqual(resultado.status_code, 200)
        self.assertIn("¡Hola!", resultado.json()["respuesta"])
        self.assertRegex(avisos.output[0], r"No se pudo guardar la bitácora de la solicitud [0-9a-f]{32}")
        self.assertNotIn("detalle-secreto-de-mlflow", avisos.output[0])
        self.assertEqual(self.trazas_nuevas(), [])
