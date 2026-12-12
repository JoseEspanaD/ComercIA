"""Recepción y evidencia documental para el flujo local de LangGraph."""

import re
from typing import Literal, NotRequired, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from buscar import buscar_producto, candidatos_ambiguos, catalogo, normalizar, productos_de_categoria
from evidencia import FichaLeida, leer_ficha, url_ficha


PRODUCTOS = {producto["id"]: producto for producto in catalogo}
CORTESIAS = {
    "hola": "¡Hola! ¿Qué producto necesitas consultar?",
    "buenas": "¡Hola! ¿Qué producto necesitas consultar?",
    "buenos dias": "¡Buenos días! ¿Qué producto necesitas consultar?",
    "buenas tardes": "¡Buenas tardes! ¿Qué producto necesitas consultar?",
    "buenas noches": "¡Buenas noches! ¿Qué producto necesitas consultar?",
    "hey": "¡Hola! ¿Qué producto necesitas consultar?",
    "que tal": "¡Hola! ¿Qué producto necesitas consultar?",
    "gracias": "¡Con gusto! ¿Necesitas consultar otro producto?",
    "muchas gracias": "¡Con gusto! ¿Necesitas consultar otro producto?",
    "ok": "Perfecto. ¿Necesitas consultar otro producto?",
}

CATEGORIAS = {
    "carne": "res", "carnes": "res", "res": "res",
    "pescado": "pescado", "pescados": "pescado", "marisco": "pescado", "mariscos": "pescado",
}
SOLICITUD_CATALOGO = re.compile(
    r"^(?:y )?(?:que (productos|carnes?|pescados?|mariscos?) (?:hay|tienes|tienen)|"
    r"que (?:tienes|tienen)|listalos|catalogo|(?:dame|muestrame) (?:el catalogo|la lista))$"
)
ATRIBUTO = re.compile(
    r"\b(?:peso|pesa[n]?|piezas?|paquetes?|bolsas?|cajas?|empaque|presentacion|conservacion|temperatura|"
    r"vida util|dura|duracion|vence|vencimiento|origen|pais|grado|tratamiento|tarimas?|palets?|pallets?)\b"
)
SOLICITUD_FICHA = re.compile(r"^(?:(?:dame|muestrame|quiero) )?(?:la )?ficha (?:de|del) (.+)$")
SEPARADOR_REFERENCIA = re.compile(r"\b(?:de|del) ")
REFERENCIA_GENERICA = re.compile(
    r"^(?:\d+\b|(?:este|ese|esta|esa|estos|esos)\b|(?:caja|bolsa|paquete|pieza|tarima|palet|pallet|producto)s?\b)"
)
FUERA_DE_ALCANCE = re.compile(
    r"^(?:(?:cual es el )?precio|cuanto cuesta[n]?|hay (?:stock|existencias)|"
    r"(?:dame el |consulta el )?inventario|(?:quiero )?hacer un pedido|(?:que tiempo|como esta el clima))\b"
)
ARITMETICA_AJENA = re.compile(r"[¿?\s]*(?:cu[aá]nto es\s+)?[\d.,]+\s*[-+*/×÷]\s*[\d.,]+[?\s]*", re.I)
NOMBRES = sorted(
    {normalizar(nombre) for p in catalogo for nombre in [p["id"], p["producto"], *p["sinonimos"]]},
    key=lambda nombre: (-len(nombre), nombre),
)
PROVEEDORES = {normalizar(p["proveedor"]) for p in catalogo}


class Consulta(TypedDict):
    texto: str
    id_producto: NotRequired[str | None]


class EntradaConsulta(TypedDict):
    consulta: Consulta


class Opcion(TypedDict):
    id: str
    producto: str


class DecisionRecepcion(TypedDict):
    accion: Literal["local", "aclarar", "rechazar", "interpretar", "catalogo", "buscar", "leer"]
    respuesta: NotRequired[str]
    categoria: NotRequired[str]
    mencion: NotRequired[str]
    solo_pendientes: NotRequired[bool]
    id_producto: NotRequired[str]


class ResultadoDocumental(TypedDict):
    estado: Literal["catalogo", "ambigua", "no_encontrado", "con_paginas", "sin_paginas", "sin_texto", "rechazada"]
    herramientas: list[str]
    opciones: NotRequired[list[Opcion]]
    ficha: NotRequired[FichaLeida]
    texto_fuente: NotRequired[str]


class EstadoConsulta(TypedDict, total=False):
    consulta: Consulta
    recepcion: DecisionRecepcion
    documental: ResultadoDocumental | None
    id_confirmado: str | None
    opciones_pendientes: list[Opcion]


def menciones_de_producto(texto: str) -> list[str]:
    menciones = []
    for nombre in NOMBRES:
        # «Pieza» sola es un alias. En una pregunta de empaque suele ser una unidad.
        if nombre == "pieza" and texto != nombre:
            continue
        coincidencia = re.search(rf"\b{re.escape(nombre)}(?: (?:prime|choice|fresco|congelado|gold))*\b", texto)
        if coincidencia and not any(f" {nombre} " in f" {mencion} " for mencion in menciones):
            menciones.append(coincidencia.group())
    return menciones


def quitar_articulo(texto: str) -> str:
    return re.sub(r"^(?:la|el|las|los|un|una) ", "", texto)


def clasificar_consulta(estado: EstadoConsulta) -> DecisionRecepcion:
    consulta = estado["consulta"]
    texto = normalizar(consulta["texto"])
    if texto in CORTESIAS:
        return {"accion": "local", "respuesta": CORTESIAS[texto]}
    if not texto:
        return {"accion": "aclarar", "respuesta": "¿Qué producto necesitas consultar?"}
    if FUERA_DE_ALCANCE.search(texto) or ARITMETICA_AJENA.fullmatch(consulta["texto"]):
        return {"accion": "rechazar", "respuesta": "Solo puedo ayudarte con las fichas técnicas del catálogo."}
    if texto in CATEGORIAS:
        return {"accion": "catalogo", "categoria": CATEGORIAS[texto]}
    if solicitud := SOLICITUD_CATALOGO.fullmatch(texto):
        return {"accion": "catalogo", "categoria": CATEGORIAS.get(solicitud[1], "")}

    menciones = menciones_de_producto(texto)
    if len(menciones) > 1:
        return {"accion": "interpretar"}
    if menciones:
        return {"accion": "buscar", "mencion": menciones[0]}
    if solicitud := SOLICITUD_FICHA.fullmatch(texto):
        return {"accion": "buscar", "mencion": quitar_articulo(solicitud[1])}
    if texto in PROVEEDORES:
        return {"accion": "buscar", "mencion": texto}

    seleccion = consulta.get("id_producto")
    pendientes = estado.get("opciones_pendientes", [])
    if pendientes and not seleccion:
        variante = quitar_articulo(texto)
        variante = re.sub(r"\b(fresc|congelad)a\b", r"\1o", variante)
        if any(f" {variante} " in f" {normalizar(opcion['producto'])} " for opcion in pendientes):
            return {"accion": "buscar", "mencion": variante, "solo_pendientes": True}
        if ATRIBUTO.search(texto):
            return {"accion": "aclarar", "respuesta": "¿Cuál de las variantes necesitas consultar?"}

    if ATRIBUTO.search(texto):
        referencias = SEPARADOR_REFERENCIA.split(texto)
        if len(referencias) > 1 and not REFERENCIA_GENERICA.match(quitar_articulo(referencias[-1])):
            return {"accion": "interpretar"}
        producto = seleccion or estado.get("id_confirmado")
        if producto:
            return {"accion": "leer", "id_producto": producto}
        return {"accion": "aclarar", "respuesta": "¿De qué producto necesitas esa información?"}
    return {"accion": "interpretar"}


def recibir_consulta(estado: EstadoConsulta) -> EstadoConsulta:
    return {"recepcion": clasificar_consulta(estado), "documental": None}


def consultar_documentos(estado: EstadoConsulta, base_url: str) -> EstadoConsulta:
    decision = estado["recepcion"]
    accion = decision["accion"]
    if accion == "catalogo":
        productos = productos_de_categoria(decision["categoria"])
        return {"documental": {
            "estado": "catalogo", "herramientas": ["listar_productos"],
            "opciones": [{"id": p["id"], "producto": p["producto"]} for p in productos],
        }}
    if accion not in {"buscar", "leer"}:
        return {"documental": {"estado": "rechazada", "herramientas": []}}

    herramientas = []
    if accion == "buscar":
        herramientas.append("buscar_producto")
        productos = catalogo
        if decision.get("solo_pendientes"):
            productos = [PRODUCTOS[opcion["id"]] for opcion in estado.get("opciones_pendientes", [])]
        resultado = buscar_producto(decision["mencion"], top=len(productos), productos=productos)
        if resultado["estado"] == "ambiguo":
            opciones = [{"id": c["id"], "producto": c["producto"]} for c in candidatos_ambiguos(resultado)]
            return {
                "id_confirmado": None,
                "opciones_pendientes": opciones,
                "documental": {"estado": "ambigua", "opciones": opciones, "herramientas": herramientas},
            }
        producto = PRODUCTOS[resultado["candidatos"][0]["id"]] if resultado["estado"] == "encontrado" else None
    else:
        producto = PRODUCTOS.get(decision["id_producto"])

    if producto is None:
        return {
            "id_confirmado": None,
            "opciones_pendientes": [],
            "documental": {"estado": "no_encontrado", "herramientas": herramientas},
        }

    herramientas.append("obtener_ficha")
    texto, ficha = leer_ficha(producto, url_ficha(producto, base_url))
    origen = ficha["origen_texto"]
    estado_documental: Literal["con_paginas", "sin_paginas", "sin_texto"] = "sin_texto"
    if origen == "pdf":
        estado_documental = "con_paginas"
    elif origen == "respaldo":
        estado_documental = "sin_paginas"
    return {
        "id_confirmado": producto["id"],
        "opciones_pendientes": [],
        "documental": {
            "estado": estado_documental, "herramientas": herramientas, "texto_fuente": texto, "ficha": ficha,
        },
    }


def ruta_recepcion(estado: EstadoConsulta) -> Literal["evidencia", "fin"]:
    if estado["recepcion"]["accion"] in {"catalogo", "buscar", "leer"}:
        return "evidencia"
    return "fin"


def crear_flujo(*, base_url: str = "http://localhost:8000", checkpointer: BaseCheckpointSaver | None = None):
    """Compila los dos roles locales. La redacción consumirá el estado documental en la siguiente fase."""

    def evidencia_documental(estado: EstadoConsulta) -> EstadoConsulta:
        return consultar_documentos(estado, base_url)

    grafo = StateGraph(EstadoConsulta, input_schema=EntradaConsulta)
    grafo.add_node("recepcion", recibir_consulta)
    grafo.add_node("evidencia", evidencia_documental)
    grafo.add_edge(START, "recepcion")
    grafo.add_conditional_edges("recepcion", ruta_recepcion, {"evidencia": "evidencia", "fin": END})
    grafo.add_edge("evidencia", END)
    return grafo.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
