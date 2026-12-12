import re
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from flujo_consulta import InterpretacionConsulta, crear_flujo
from modelo_consulta import MODELO, inferir_openrouter
from respuesta_consulta import SeleccionPasajes


def seleccionar_calibre(esquema, instrucciones, entrada):
    """Imita un modelo que selecciona el renglón de calibre por su coordenada."""
    assert esquema is SeleccionPasajes
    pagina, inicio, fin = map(int, re.search(r"página (\d+), líneas (\d+)-(\d+) \| Size:", entrada).groups())
    return {"referencias": [{
        "id_producto": "panamei_tilapia", "pagina": pagina, "linea_inicio": inicio, "linea_fin": fin,
    }]}


class RespuestaConsultaTest(unittest.TestCase):
    def setUp(self):
        self.inferir = Mock(side_effect=AssertionError("Llamada al modelo fuera de ruta"))
        checkpointer = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=[]))
        self.flujo = crear_flujo(inferir=self.inferir, checkpointer=checkpointer)

    def consultar(self, texto, *, id_producto=None, sesion="vendedor"):
        return self.flujo.invoke(
            {"consulta": {"texto": texto, "id_producto": id_producto}},
            {"configurable": {"thread_id": sesion}},
        )

    def test_resuelve_cortesia_catalogo_variante_y_rechazo_sin_inferencia(self):
        saludo = self.consultar("hola")
        self.assertIn("Hola", saludo["salida"]["respuesta"])
        catalogo = self.consultar("¿Qué mariscos hay?")
        self.assertIn("Tilapia", catalogo["salida"]["respuesta"])
        self.assertEqual(catalogo["salida"]["herramientas"], ["listar_productos"])
        variante = self.consultar("Short Rib")
        self.assertEqual(len(variante["salida"]["opciones"]), 3)
        self.assertFalse(variante["salida"]["evidencias"])
        rechazo = self.consultar("¿Cuál es el precio de la tilapia?")
        self.assertEqual(rechazo["decision_respuesta"]["accion"], "abstener")
        self.assertFalse(rechazo["salida"]["herramientas"])
        self.inferir.assert_not_called()

    def test_valida_peso_neto_y_rangos_antes_de_calcular(self):
        neto = self.consultar("¿Cuánto pesa la caja de tilapia?")
        self.assertIn("10 lb netas por caja", neto["salida"]["respuesta"])
        self.assertIn("Net case weight: 10 LB", neto["salida"]["evidencias"][0]["extracto"])
        rango = self.consultar("¿Cuánto pesan 3 cajas de entraña?")
        self.assertIn("Peso estimado", rango["salida"]["respuesta"])
        self.assertIn("75 a 90 lb", rango["salida"]["respuesta"])
        self.assertIn("25 a 30 libras", rango["salida"]["evidencias"][0]["extracto"])
        convertido = self.consultar("¿Cuántos kilos pesa una caja de brisket?")
        self.assertIn("aproximadamente 27.22 kg", convertido["salida"]["respuesta"])
        no_es_neto = self.consultar("¿Cuál es el peso neto por caja de brisket?")
        self.assertEqual(no_es_neto["decision_respuesta"]["accion"], "abstener")
        self.assertNotIn("60 lb", no_es_neto["salida"]["respuesta"])
        self.inferir.assert_not_called()

    def test_calcula_tarima_con_cajas_documentadas_o_aportadas_en_su_sesion(self):
        rango = self.consultar("¿Cuánto pesa una tarima de entraña?")
        self.assertIn("56 cajas", rango["salida"]["respuesta"])
        self.assertIn("1400 a 1680 lb", rango["salida"]["respuesta"])
        peso, cajas = rango["salida"]["evidencias"]
        self.assertIn("Peso promedio por caja", peso["extracto"])
        self.assertIn("Cajas por palet: 56", cajas["extracto"])
        ti_hi = self.consultar("¿Cuántas cajas por tarima trae el brisket?")
        self.assertIn("28 cajas", ti_hi["salida"]["respuesta"])
        self.assertIn("4 TI 7 HI", ti_hi["salida"]["evidencias"][0]["extracto"])

        insuficiente = self.consultar("¿Cuánto pesa una tarima de tilapia?")
        self.assertIn("¿Cuántas cajas", insuficiente["salida"]["respuesta"])
        self.assertIn("10 lb netas por caja", insuficiente["salida"]["respuesta"])
        self.assertNotIn("400 lb", insuficiente["salida"]["respuesta"])
        aporte = self.consultar("40 cajas")
        self.assertIn("400 lb", aporte["salida"]["respuesta"])
        self.assertIn("la cantidad de cajas que indicaste", aporte["salida"]["respuesta"])
        otra_sesion = self.consultar("40 cajas", sesion="otra")
        self.assertNotIn("400 lb", otra_sesion["salida"]["respuesta"])
        invalida = self.consultar("¿Cuánto pesan -4 cajas de tilapia?")
        self.assertEqual(invalida["decision_respuesta"]["accion"], "aclarar")
        self.inferir.assert_not_called()

    def test_respeta_temperatura_y_variante_en_preguntas_de_seguimiento(self):
        self.consultar("Short Rib Prime congelado")
        duracion = self.consultar("¿Y cuánto dura?")
        self.assertIn("12 meses a <5 °F", duracion["salida"]["respuesta"])
        self.assertIn("35 días a <34 °F", duracion["salida"]["respuesta"])
        self.assertNotIn("Ficha completa", duracion["salida"]["respuesta"])
        correccion = self.consultar("¿No eran 2 años?")
        self.assertIn("12 meses", correccion["salida"]["respuesta"])
        piezas = self.consultar("¿Cuántas piezas por caja trae el coulotte de 2 piezas?")
        self.assertIn("Piezas por caja · 20", piezas["salida"]["respuesta"])
        self.assertEqual(piezas["salida"]["evidencias"][0]["extracto"], "Whole Pieces/Box: 20")
        self.inferir.assert_not_called()

    def test_reproduce_literal_y_se_abstiene_de_explicar_termino_no_definido(self):
        resultado = self.consultar("¿Qué dice exactamente del tratamiento de tilapia?")
        fuente, = resultado["salida"]["evidencias"]
        self.assertIn(fuente["extracto"], resultado["salida"]["respuesta"])
        self.assertRegex(fuente["extracto"], r"CO treated, IVP, chem[\s\S]+free")
        self.assertTrue(fuente["url_pdf"].endswith("#page=1"))
        definicion = self.consultar("¿Qué significa Trim D en el salmón Blumar?")
        self.assertIn("no pude verificar su definición", definicion["salida"]["respuesta"])
        self.assertEqual(definicion["decision_respuesta"]["accion"], "abstener")
        self.inferir.assert_not_called()

    def test_ficha_sin_paginas_no_genera_cifras_ni_paginas_imaginarias(self):
        with patch("evidencia.extraer_paginas", side_effect=FileNotFoundError):
            resultado = self.consultar("¿Cuánto pesa la caja de tilapia?")
        self.assertIn("No tengo páginas", resultado["salida"]["respuesta"])
        self.assertFalse(resultado["salida"]["evidencias"])
        self.inferir.assert_not_called()

    def test_sintesis_usa_un_intento_y_solo_pasajes_de_la_ficha_confirmada(self):
        def inferir(esquema, instrucciones, entrada):
            seleccion = seleccionar_calibre(esquema, instrucciones, entrada)
            return {
                "raw": AIMessage(
                    content="Un calibre inventado de 99 kg",
                    usage_metadata={"input_tokens": 21, "output_tokens": 8, "total_tokens": 29},
                ),
                "parsed": seleccion,
                "parsing_error": None,
            }

        self.inferir.side_effect = inferir
        resultado = self.consultar("¿Cuál es el calibre de la tilapia?")
        self.assertIn("Size: 5 - 7 oz", resultado["salida"]["respuesta"])
        self.assertNotIn("99 kg", resultado["salida"]["respuesta"])
        fuente, = resultado["salida"]["evidencias"]
        self.assertEqual(fuente["extracto"], "Size: 5 - 7 oz")
        self.assertEqual(resultado["intentos"], [
            {"tipo": "sintesis", "estado": "ok", "tokens_entrada": 21, "tokens_salida": 8},
        ])
        self.assertNotIn("Net case weight", self.inferir.call_args.args[2])
        self.inferir.assert_called_once()

    def test_interpretacion_y_sintesis_comparten_un_maximo_de_dos_intentos(self):
        def inferir(esquema, instrucciones, entrada):
            if esquema is InterpretacionConsulta:
                return {"accion": "producto", "mencion": "tilapya"}
            return seleccionar_calibre(esquema, instrucciones, entrada)

        self.inferir.side_effect = inferir
        resultado = self.consultar("¿Cuál es el calibre de la tilapya?")
        self.assertIn("Size: 5 - 7 oz", resultado["salida"]["respuesta"])
        self.assertEqual(self.inferir.call_count, 2)
        self.assertEqual([i["tipo"] for i in resultado["intentos"]], ["interpretacion", "sintesis"])
        siguiente = self.consultar("¿Y cuánto pesa la caja?")
        self.assertEqual(siguiente["intentos"], [])
        self.assertEqual(self.inferir.call_count, 2)

    def test_interpretacion_no_sustituye_la_mencion_por_un_producto_no_solicitado(self):
        self.inferir.side_effect = None
        self.inferir.return_value = {"accion": "producto", "mencion": "tilapia"}
        with patch("flujo_consulta.leer_ficha", side_effect=AssertionError("Ficha ajena a la consulta")):
            resultado = self.consultar("¿Qué calibre tiene el chorizo?", id_producto="panamei_tilapia")
        self.assertIsNone(resultado["documental"])
        self.assertEqual(resultado["decision_respuesta"]["accion"], "aclarar")
        self.inferir.assert_called_once()

    def test_sintesis_rechaza_coordenadas_de_otra_ficha_o_fuera_del_pasaje(self):
        for id_producto, renglon in (("panamei_swai", 53), ("panamei_tilapia", 14)):
            with self.subTest(id_producto=id_producto, renglon=renglon):
                self.inferir.reset_mock(side_effect=True)
                self.inferir.return_value = {"referencias": [{
                    "id_producto": id_producto, "pagina": 1, "linea_inicio": renglon, "linea_fin": renglon,
                }]}
                resultado = self.consultar("¿Cuál es el calibre de la tilapia?")
                self.assertEqual(resultado["decision_respuesta"]["accion"], "abstener")
                self.assertNotIn("10 LB", resultado["salida"]["respuesta"])
                self.assertFalse(any(fuente["extracto"] for fuente in resultado["salida"]["evidencias"]))
                self.inferir.assert_called_once()

    def test_salida_malformada_y_fallo_del_proveedor_terminan_sin_reintentos(self):
        self.inferir.side_effect = [TimeoutError, {"referencias": [{"pagina": "desconocida"}]}]
        for estado in ("error_proveedor", "salida_invalida"):
            with self.subTest(estado=estado):
                self.inferir.reset_mock()
                resultado = self.consultar("¿Cuál es el calibre de la tilapia?")
                self.assertEqual(resultado["intentos"], [{"tipo": "sintesis", "estado": estado}])
                self.assertIn("No pude verificar", resultado["salida"]["respuesta"])
                self.inferir.assert_called_once()

    def test_cliente_estructurado_sin_reintentos_y_con_limites(self):
        with patch("modelo_consulta.load_dotenv"), patch("modelo_consulta.crear_cliente") as cliente:
            inferir_openrouter(SeleccionPasajes, "instrucciones", "entrada")
        cliente.assert_called_once_with(modelo=MODELO, max_retries=0, timeout=15, max_tokens=400)
        cliente.return_value.with_structured_output.assert_called_once_with(
            SeleccionPasajes, method="function_calling", include_raw=True,
        )
        cliente.return_value.with_structured_output.return_value.invoke.assert_called_once()
