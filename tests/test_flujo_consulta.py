import unittest
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from flujo_consulta import PRODUCTOS, consultar_documentos, crear_flujo


class FlujoConsultaTest(unittest.TestCase):
    def setUp(self):
        checkpointer = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=[]))
        self.flujo = crear_flujo(base_url="https://comercia.example", checkpointer=checkpointer)

    def consultar(self, texto, *, id_producto=None, sesion="vendedor"):
        return self.flujo.invoke(
            {"consulta": {"texto": texto, "id_producto": id_producto}},
            {"configurable": {"thread_id": sesion}},
        )

    def test_variante_ambigua_pide_confirmacion_sin_leer_fichas(self):
        with patch("flujo_consulta.leer_ficha", side_effect=AssertionError("Lectura prematura")):
            primero = self.consultar("Short Rib")
            self.assertEqual(primero["documental"]["estado"], "ambigua")
            self.assertEqual(len(primero["opciones_pendientes"]), 3)
            self.assertIsNone(primero["id_confirmado"])

            atributo = self.consultar("¿Y cuánto pesa?")
            self.assertEqual(atributo["recepcion"]["accion"], "aclarar")
            self.assertIsNone(atributo["documental"])
            self.assertEqual(atributo["opciones_pendientes"], primero["opciones_pendientes"])

            prime = self.consultar("Prime")
            self.assertEqual(prime["documental"]["estado"], "ambigua")
            self.assertEqual({opcion["id"] for opcion in prime["opciones_pendientes"]}, {
                "swift_short_rib_prime_fresco", "swift_short_rib_prime_congelado",
            })

        congelado = self.consultar("La congelada")
        self.assertEqual(congelado["documental"]["estado"], "con_paginas")
        self.assertEqual(congelado["id_confirmado"], "swift_short_rib_prime_congelado")
        self.assertEqual(congelado["opciones_pendientes"], [])

    def test_nombre_o_id_exacto_entrega_documento_con_procedencia(self):
        for consulta in ("Short Rib Swift Prime (fresco)", "swift_short_rib_prime_fresco"):
            with self.subTest(consulta=consulta):
                resultado = self.consultar(consulta)
                documento = resultado["documental"]
                self.assertEqual(documento["estado"], "con_paginas")
                self.assertEqual(documento["herramientas"], ["buscar_producto", "obtener_ficha"])
                self.assertEqual(documento["ficha"]["id_producto"], "swift_short_rib_prime_fresco")
                self.assertEqual(documento["ficha"]["url_local"], "/fichas/swift_short_rib_prime_red_fresco.pdf")
                self.assertEqual(
                    documento["ficha"]["url_pdf"], "https://comercia.example" + documento["ficha"]["url_local"],
                )
                self.assertIn("PÁGINA 1", documento["texto_fuente"])

    def test_consulta_tecnica_reutiliza_la_seleccion_solo_en_su_sesion(self):
        primero = self.consultar("¿Cuántas piezas trae cada caja?", id_producto="swift_brisket")
        self.assertEqual(primero["id_confirmado"], "swift_brisket")
        self.assertEqual(primero["documental"]["herramientas"], ["obtener_ficha"])
        self.assertIn("Whole Pieces/Box: 4", primero["documental"]["texto_fuente"])

        continuacion = self.consultar("¿Y cuánto pesa cada caja?")
        self.assertEqual(continuacion["documental"]["ficha"]["id_producto"], "swift_brisket")
        self.assertIn("Avg Wgt/Box (lbs): 60", continuacion["documental"]["texto_fuente"])

        otra_sesion = self.consultar("¿Y cuánto pesa cada caja?", sesion="otro-vendedor")
        self.assertEqual(otra_sesion["recepcion"]["accion"], "aclarar")
        self.assertIsNone(otra_sesion["documental"])

    def test_entrada_publica_solo_acepta_la_consulta_y_no_el_estado_guardado(self):
        resultado = self.flujo.invoke(
            {"consulta": {"texto": "¿Cuánto pesa?"}, "id_confirmado": "swift_brisket"},
            {"configurable": {"thread_id": "vendedor"}},
        )
        self.assertEqual(resultado["recepcion"]["accion"], "aclarar")
        self.assertIsNone(resultado["documental"])

    def test_producto_mencionado_explicitamente_prevalece_sobre_la_seleccion(self):
        resultado = self.consultar("¿Cuánto pesa la caja de tilapia?", id_producto="swift_brisket")
        self.assertEqual(resultado["id_confirmado"], "panamei_tilapia")
        self.assertIn("Net case weight: 10 LB", resultado["documental"]["texto_fuente"])
        siguiente = self.consultar("¿Y cuántas libras pesa?")
        self.assertEqual(siguiente["documental"]["ficha"]["id_producto"], "panamei_tilapia")

    def test_catalogo_con_categoria_y_cortesia_sin_lectura(self):
        with patch("flujo_consulta.leer_ficha", side_effect=AssertionError("Lectura fuera de la ruta")):
            catalogo = self.consultar("¿Qué mariscos hay?")
            saludo = self.consultar("hola")
        documento = catalogo["documental"]
        self.assertEqual(documento["estado"], "catalogo")
        self.assertEqual(documento["herramientas"], ["listar_productos"])
        self.assertEqual({opcion["id"] for opcion in documento["opciones"]}, {
            "blumar_salmon_filete", "blumar_salmon_porciones", "panamei_swai", "panamei_tilapia",
        })
        self.assertEqual(saludo["recepcion"]["accion"], "local")
        self.assertIsNone(saludo["documental"])

    def test_recepcion_rechaza_fuera_de_alcance_y_deriva_una_referencia_desconocida(self):
        with patch("flujo_consulta.leer_ficha", side_effect=AssertionError("Lectura fuera de la ruta")):
            for consulta in ("¿Cuánto es 15+6?", "¿Cuál es el precio de la tilapia?"):
                with self.subTest(consulta=consulta):
                    resultado = self.consultar(consulta, id_producto="panamei_tilapia")
                    self.assertEqual(resultado["recepcion"]["accion"], "rechazar")
                    self.assertIsNone(resultado["documental"])

            dudosa = self.consultar("¿Cuánto pesa la caja de chorizo?", id_producto="panamei_tilapia")
        self.assertEqual(dudosa["recepcion"]["accion"], "interpretar")
        self.assertIsNone(dudosa["documental"])

    def test_documental_rechaza_acciones_ajenas_y_un_id_inexistente(self):
        with patch("flujo_consulta.leer_ficha", side_effect=AssertionError("Lectura fuera de la ruta")):
            rechazada = consultar_documentos({"recepcion": {"accion": "interpretar"}}, "https://comercia.example")
            inexistente = self.consultar("¿Cuánto pesa?", id_producto="inexistente")
            busqueda = self.consultar("Dame la ficha de chorizo")
        self.assertEqual(rechazada["documental"]["estado"], "rechazada")
        self.assertEqual(inexistente["documental"]["estado"], "no_encontrado")
        self.assertEqual(busqueda["documental"]["estado"], "no_encontrado")

    def test_pdf_ausente_reutiliza_respaldo_sin_afirmar_que_tiene_paginas(self):
        with patch("evidencia.extraer_paginas", side_effect=FileNotFoundError):
            resultado = self.consultar("¿Cuánto pesa la caja de tilapia?")
        documento = resultado["documental"]
        self.assertEqual(documento["estado"], "sin_paginas")
        self.assertEqual(documento["ficha"]["paginas"], [])
        self.assertIn("Texto sin referencias de página", documento["texto_fuente"])
        self.assertIn("Net case weight: 10 LB", documento["texto_fuente"])

    def test_ficha_sin_archivo_ni_respaldo_informa_ausencia_de_texto(self):
        id_producto = "panamei_tilapia"
        producto = {**PRODUCTOS[id_producto], "archivo": "ficha_inexistente_prueba.pdf"}
        with patch.dict(PRODUCTOS, {id_producto: producto}):
            resultado = self.consultar("¿Cuánto pesa?", id_producto=id_producto)
        documento = resultado["documental"]
        self.assertEqual(documento["estado"], "sin_texto")
        self.assertEqual(documento["ficha"]["paginas"], [])
