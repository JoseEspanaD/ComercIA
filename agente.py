"""Punto de entrada del chat para la API, la consola y la evaluación."""

import os
from functools import partial

from dotenv import load_dotenv

from evidencia import url_ficha
from flujo_consulta import crear_flujo, ejecutar_flujo
from modelo_consulta import MODELO, inferir_openrouter
from respuesta_consulta import RespuestaConsulta


load_dotenv()
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")


def link_pdf(producto):
    return url_ficha(producto, BASE_URL)


def crear_agente(modelo=MODELO):
    return crear_flujo(base_url=BASE_URL, inferir=partial(inferir_openrouter, modelo=modelo))


agente = crear_agente()


def consultar(texto, session_id="consola", *, id_producto=None, agente_a_usar=None) -> RespuestaConsulta:
    """Consulta el grafo con memoria independiente por sesión."""
    flujo = agente_a_usar if agente_a_usar is not None else agente
    estado = ejecutar_flujo(flujo, {"texto": texto, "id_producto": id_producto}, session_id=session_id)
    return estado["salida"]


def consola():
    from transcribir import transcribir

    print("Escribe tu pregunta, o 'audio ruta/al/archivo' para mandar una nota de voz.")
    while True:
        texto = input("\nVendedor (Enter vacío para salir): ")
        if not texto:
            break
        if texto.startswith("audio "):
            texto = transcribir(texto[len("audio "):].strip())
            print(f"   🎤 Entendí: {texto}")
        resultado = consultar(texto)
        for herramienta in resultado["herramientas"]:
            print(f"   🔧 {herramienta}")
        print("\n" + resultado["respuesta"])


if __name__ == "__main__":
    consola()
