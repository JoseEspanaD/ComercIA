import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from api import app


class CalculosTest(unittest.TestCase):
    def test_solicita_dato_de_tarima_y_acepta_una_cantidad_del_vendedor(self):
        pregunta = "¿Cuánto pesa en total en libras una tarima completa de tilapia Panamei?"
        sesion = uuid4().hex
        with patch("modelo_consulta.crear_cliente", side_effect=AssertionError("Consulta local")), TestClient(app) as api:
            respuesta = api.post("/preguntar", json={"texto": pregunta, "session_id": sesion})
            negativa = api.post("/preguntar", json={"texto": "-4 cajas", "session_id": sesion})
            api.post("/preguntar", json={"texto": pregunta, "session_id": sesion})
            estimacion = api.post("/preguntar", json={"texto": "Cuatro cajas", "session_id": sesion})

        self.assertEqual(respuesta.status_code, 200)
        resultado = respuesta.json()
        self.assertIn("La ficha no indica cuántas cajas contiene una tarima", resultado["respuesta"])
        self.assertIn("10 lb netas por caja", resultado["respuesta"])
        self.assertNotIn("400", resultado["respuesta"])
        self.assertNotIn("40 lb", negativa.json()["respuesta"])
        self.assertIn("40 lb", estimacion.json()["respuesta"])
        fuente, = resultado["evidencias"]
        self.assertEqual(fuente["extracto"], "Net case weight: 10 LB")
        self.assertEqual(fuente["url_pdf"], "/fichas/panamei_tilapia_filete.pdf#page=1")

    def test_conserva_el_rango_al_multiplicar_una_cantidad_en_letras(self):
        with patch("modelo_consulta.crear_cliente", side_effect=AssertionError("Consulta local")), TestClient(app) as api:
            respuesta = api.post("/preguntar", json={"texto": "¿Cuánto pesan dos cajas de Entraña Gold?"})
        self.assertEqual(respuesta.status_code, 200)
        self.assertIn("50 a 60 lb", respuesta.json()["respuesta"])
        self.assertIn("Peso estimado", respuesta.json()["respuesta"])
