"""Acceso al chat de fichas desde el script de consulta."""

from agente import consola, consultar


def responder(pregunta):
    return consultar(pregunta)["respuesta"]


if __name__ == "__main__":
    consola()