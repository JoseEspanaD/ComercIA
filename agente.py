import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, ModelCallLimitMiddleware, ModelRequest, before_agent, dynamic_prompt
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import tool
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
import re
from bitacora import herramientas_de_consulta, registrar_consulta, registrar_paso, resumir_respuesta
from buscar import buscar_producto as buscar_fuzzy, candidatos_ambiguos, catalogo, normalizar, productos_de_categoria
from evidencia import RespuestaDocumentada, leer_ficha, resolver_evidencias, url_ficha
from flujo_consulta import CORTESIAS
from fichas_tecnicas import ficha_comparable

from modelo_consulta import MODELO, crear_cliente

load_dotenv()

PRODUCTOS = {p["id"]: p for p in catalogo}

# ---------- HERRAMIENTAS ----------
# El docstring (texto entre """) es lo que el LLM lee para decidir cuándo usar cada herramienta.

BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")


def link_pdf(p):
    """Link al PDF de la ficha: usa url_pdf si es un link real; si no, el que sirve nuestra API."""
    return url_ficha(p, BASE_URL)


def variantes_ambiguas(texto):
    """Detecta un nombre o sinónimo del catálogo que coincide con varias variantes."""
    consulta = normalizar(texto)
    resultado = buscar_fuzzy(consulta, top=len(catalogo))
    candidatos = candidatos_ambiguos(resultado)
    for candidato in candidatos:
        producto = PRODUCTOS[candidato["id"]]
        if any(normalizar(nombre) == consulta for nombre in producto["sinonimos"] + [producto["producto"]]):
            return candidatos
    return []


@tool(response_format="content_and_artifact")
def buscar_producto(consulta: str) -> tuple[str, list[dict]]:
    """Busca un producto ESPECÍFICO por su nombre, marca o código (ej. 'entraña', 'short rib prime').
    NO la uses para preguntas generales como 'qué tienes', 'qué mariscos hay' o 'dame la lista':
    para eso usa listar_productos.
    Devuelve los candidatos más relevantes con su id y un puntaje entre 0 y 100."""
    r = buscar_fuzzy(consulta, top=len(catalogo))
    if r["estado"] == "no_encontrado":
        return "no_encontrado: ningún producto del catálogo se parece a esa consulta.", []
    lineas = [f"{r['estado']}: candidatos (de más a menos parecido):"]
    opciones = candidatos_ambiguos(r)
    if opciones:
        lineas.append("Pide que el vendedor elija una de estas opciones antes de leer la ficha.")
    for c in opciones or r["candidatos"][:3]:
        lineas.append(f"- id={c['id']} | {c['producto']} | puntaje={c['puntaje']}")
    return "\n".join(lineas), opciones


@tool(response_format="content_and_artifact")
def obtener_ficha(id_producto: str) -> tuple[str, dict | None]:
    """Devuelve la ficha técnica por páginas y líneas y su PDF.
    Recibe el id exacto devuelto por buscar_producto o seleccionado por el vendedor."""
    p = PRODUCTOS.get(id_producto)
    if p is None:
        return f"No existe el id '{id_producto}'. Usa buscar_producto primero.", None
    url_pdf = link_pdf(p)
    texto, ficha = leer_ficha(p, url_pdf)
    return (f"PRODUCTO: {p['producto']}\nPROVEEDOR: {p['proveedor']}\n"
            f"LINK_PDF: {url_pdf}\n\nFICHA TÉCNICA:\n{texto}"), ficha

@tool
def listar_productos(categoria: str = "") -> str:
    """Lista los productos del catálogo. Úsala cuando el vendedor pregunta en general
    (ej. 'qué tienes', 'qué pescados hay', 'carne', 'mariscos').
    categoria puede ser 'res', 'pescado', o vacío para listar todo."""
    cat = categoria.lower().strip()
    productos = productos_de_categoria(cat)
    if not productos:
        return f"No hay productos en la categoría '{categoria}'. Categorías disponibles: res, pescado."
    return "\n".join(f"- {p['producto']} ({p['categoria']})" for p in productos)

# ---------- INSTRUCCIONES DEL AGENTE ----------
INSTRUCCIONES = """Eres el asistente de fichas técnicas de una distribuidora de carnes y mariscos.
Ayudas a vendedores que están con clientes y necesitan datos rápido.

Cómo trabajar:
- Si el vendedor saluda o conversa, responde breve y pregúntale qué producto necesita.
- Si el vendedor pregunta qué productos hay, pide la lista o pregunta por una categoría
  (ej. "qué mariscos tienes", "listalos", "qué carnes hay"), usa listar_productos DE INMEDIATO.
  Mostrar el catálogo SÍ es parte de tu trabajo.
- Si el mensaje parece una transcripción de audio sin sentido (palabras incoherentes, símbolos raros),
  no lo busques: responde "No entendí bien el audio, ¿puedes repetirlo?".
- Si la pregunta solo menciona un atributo y todavía no hay producto confirmado en la conversación, ni seleccionado en la interfaz,
  pide el nombre antes de usar herramientas. "¿Y cuántas piezas trae cada caja?" pide el empaque
  de un producto no identificado, no es una búsqueda de "Pieza San Martín".
- Busca por el nombre de producto, marca, proveedor o código que dijo el vendedor, aun si es corto,
  incompleto o tiene errores (ej. "sm", "martin", "short rip"). No uses como nombre de producto un
  atributo como "piezas por caja", "peso" o "vida útil".
- Para un producto nuevo usa buscar_producto y luego obtener_ficha con el id exacto. En un
  seguimiento reutiliza la ficha confirmada y sus líneas si ya están en la conversación.
  Nunca repitas una búsqueda equivalente ni leas dos veces el mismo id durante un turno.
- Si buscar_producto marca la consulta como ambigua, pregunta cuál de esas variantes necesita
  y termina el turno. No añadas marcas, estados o grados para desempatar; si la respuesta del
  vendedor sigue siendo ambigua, vuelve a preguntar. Con no_encontrado pide otro nombre o código.
- Solo ayudas con productos del catálogo. Puedes hacer cálculos SOLO si son sobre un producto
  (ej. libras a kilos, peso de varias cajas, cajas por pallet). Cualquier otro tema o cálculo:
  responde amablemente que solo ayudas con fichas técnicas.

Cómo responder:
- Usa SOLO datos de la ficha. Si un dato no está, di "La ficha no indica ese dato". Nunca inventes.
- Responde en español y de forma breve (la ficha puede estar en inglés).
- La PRIMERA vez que muestras un producto: responde directo (1-2 líneas), luego "Datos clave:"
  con hasta 6 viñetas de empaque, peso, conservación, vida útil u origen, y al final
  "📄 Ficha completa: " seguido del LINK_PDF copiado exacto. Otros datos, como tratamientos o
  alérgenos, inclúyelos cuando se pregunten expresamente.
- Si el vendedor hace una pregunta de SEGUIMIENTO sobre el mismo producto, responde en 1-2 líneas
  y agrega sus citas. No repitas los Datos clave ni el link.
- Si multiplicas un peso promedio por el número de cajas, llama al resultado "peso total estimado".
  Conserva los extremos si la ficha da un rango, sin convertirlo en un peso exacto.
- Conserva los calificadores, negaciones y condiciones de la fuente. Lee las líneas contiguas
  antes de interpretar una descripción partida por saltos de línea. Si se pregunta por un
  tratamiento, cita la descripción literal y sus líneas de continuación. Si en un renglón dice
  "CO treated, IVP, chem" y en otro "free", conserva "CO treated, IVP, chem free".
  No añadas interpretaciones, traducciones de siglas ni afirmaciones sobre procesos que la
  descripción no explica. Si piden una cita literal, referencia el pasaje sin interpretarlo.
- Toda respuesta con datos técnicos, incluido un seguimiento, lleva referencias separadas
  del texto. Por cada referencia indica id_producto, pagina, linea_inicio y linea_fin según
  obtener_ficha. Si el dato ocupa una sola línea, indica el mismo número en inicio y fin.
  Cita tramos de hasta 8 líneas e incluye la condición que acompaña al valor (temperatura,
  promedio o rango). Si la condición figura en otra parte de la ficha, cítala por separado.
  Cita la misma unidad del dato consultado: para piezas por caja, usa el renglón "Whole Pieces/Box"
  si existe. Si calculas piezas a partir de paquetes, cita también las piezas por paquete.
  En cálculos, cita los datos de partida. Prioriza el dato consultado sobre los Datos clave.
  Incluye hasta 6 referencias. Si saludas, pides aclarar una variante o no tienes un dato
  respaldado por la ficha, deja las referencias vacías.
- Escribe el link como texto plano, sin formato [texto](url).
- Cuando un dato no esté en la ficha, di qué SÍ dice la ficha sobre ese tema.
  Ej: "La ficha solo incluye el tamaño 5-7 oz; no menciona otras medidas."
- Si te preguntan qué significa un término (ej. "Trim D", "IQF", "Choice") y la ficha NO lo
  explica, dilo así: "La ficha menciona 'Trim D' pero no explica qué incluye; revisa el PDF
  (puede tener un diagrama) o consulta al proveedor." NUNCA lo expliques con tu conocimiento.

Glosario (las fichas usan términos técnicos y vienen en inglés o español):
- Origen / país / planta = "Country of Origin", "Production Plants", "Est." (número de establecimiento).
- Paletizado / tarima = "Entarimado", "TI/HI" (TI = cajas por capa, HI = capas por pallet;
  cajas por pallet = TI × HI), "Boxes per pallet".
- Vida útil = "Shelf Life", "Product shelf-life".
- Peso por caja = "Avg Wgt/Box", "Net case weight", "Peso promedio por caja".
- Grado / calidad = "Grade", "Label Grade" (USDA Choice, Prime).
- "carne", "carne de res", "res" = categoria "res". "pescado", "mariscos", "marisco" = categoria "pescado".
- Si preguntan qué productos hay, piden la lista o el catálogo, usa listar_productos (no buscar_producto).
"""

# ---------- EL AGENTE ----------

class ContextoConsulta(TypedDict, total=False):
    id_producto: str | None
    respuesta_local: str


@before_agent(can_jump_to=["end"])
def responder_sin_modelo(_state: AgentState, runtime: Runtime[ContextoConsulta]):
    respuesta = (runtime.context or {}).get("respuesta_local")
    if respuesta:
        return {"messages": [AIMessage(content=respuesta)], "jump_to": "end"}
    return None


@dynamic_prompt
def instrucciones_segun_seleccion(request: ModelRequest) -> str:
    contexto = request.runtime.context or {}
    producto = PRODUCTOS.get(contexto.get("id_producto"))
    if producto is None:
        return INSTRUCCIONES
    return (
        INSTRUCCIONES + "\nIMPORTANTE: el vendedor YA seleccionó en la interfaz la ficha de "
        f"{producto['producto']} (id={producto['id']}). Considéralo el producto confirmado: "
        "si la pregunta no nombra otro producto, responde sobre esa ficha usando obtener_ficha "
        "con ese id exacto, sin volver a preguntar cuál producto. "
        "Si nombra otro producto explícitamente, sigue el flujo habitual de búsqueda."
    )

def crear_agente(modelo=MODELO):
    """Crea el agente con el modelo indicado (también lo usa evaluacion.py)."""
    llm = crear_cliente(modelo)
    return create_agent(
        model=llm,
        tools=[buscar_producto, obtener_ficha, listar_productos],
        context_schema=ContextoConsulta,
        middleware=[
            responder_sin_modelo,
            instrucciones_segun_seleccion,
            ModelCallLimitMiddleware(run_limit=12, exit_behavior="error"),
        ],
        checkpointer=InMemorySaver(),   # memoria: recuerda la conversación
        response_format=ToolStrategy(RespuestaDocumentada),
    )


agente = crear_agente()



PREGUNTA_PESO_TARIMA = re.compile(
    r"\b(?:cuanto pesa|peso(?: total| neto)? de)(?: en total)?"
    r"(?: en (?:libras|lb|kilos|kilogramos|kg))? (?:una tarima|un palet|un pallet)"
    r"\b(?: complet[ao])?(?: de (?:este|ese) producto)?"
)

def peso_tarima_sin_datos(consulta, fichas, mensajes):
    """Resuelve la falta de datos en una consulta directa por el peso de una tarima."""
    if len(fichas) != 1 or not PREGUNTA_PESO_TARIMA.search(consulta):
        return None

    # El vendedor puede aportar la cantidad de cajas en la consulta o en un turno anterior.
    if any(re.search(r"\bcajas?\b", normalizar(m.content)) for m in mensajes if m.type == "human"):
        return None

    ficha, = fichas.values()
    paginas = ficha["paginas"]
    if not any(paginas) or any(
        re.search(r"\b(?:pallets?|palets?|tarimas?|entarimado|\d+\s*TI\s+\d+\s*HI)\b", linea, re.I)
        for pagina in paginas for linea in pagina
    ):
        return None

    resumen = ficha_comparable(PRODUCTOS[ficha["id_producto"]], ficha["url_pdf"])
    pesos = [dato for campo in resumen.campos if campo.titulo == "Peso declarado"
             for dato in campo.datos if dato.valor.endswith(" por caja")]
    respuesta = "No se puede calcular el peso de una tarima completa porque la ficha no indica cuántas cajas contiene."
    if pesos:
        respuesta += "\n\nLa ficha indica " + " y ".join(dato.valor for dato in pesos) + "."
    evidencias = [dato.fuente for dato in pesos] or resolver_evidencias([], fichas)
    return respuesta, evidencias


def consultar(texto, session_id="consola", *, id_producto=None, agente_a_usar=None):
    """Manda una pregunta al agente. Cada session_id tiene su propia memoria."""
    with registrar_consulta(texto, session_id, id_producto) as registro:
        with registrar_paso(registro, "agente_anterior", entradas=dict(registro.entradas) if registro else None) as paso:
            resultado = _consultar(texto, session_id, id_producto=id_producto, agente_a_usar=agente_a_usar)
            if paso is not None:
                paso.salidas.update(resumir_respuesta(resultado))
                paso.herramientas.extend(herramientas_de_consulta(resultado["herramientas"]))
                registro.salidas.update(paso.salidas)
            return resultado


def _consultar(texto, session_id, *, id_producto, agente_a_usar):
    config = {"configurable": {"thread_id": session_id}}
    consulta_normalizada = normalizar(texto)
    variantes = variantes_ambiguas(texto)
    respuesta_local = None
    if variantes:
        lista = "\n".join(f"- {opcion['producto']}" for opcion in variantes)
        respuesta_local = {
            "respuesta": "Encontré estas variantes. ¿Cuál necesitas?\n\n" + lista,
            "herramientas": [],
            "evidencias": [],
            "opciones": variantes,
        }
    elif consulta_normalizada in CORTESIAS:
        respuesta_local = {
            "respuesta": CORTESIAS[consulta_normalizada],
            "herramientas": [],
            "evidencias": [],
        }
    elif id_producto in PRODUCTOS and PREGUNTA_PESO_TARIMA.fullmatch(consulta_normalizada):
    # Solo anticipa la respuesta si la pregunta se refiere a la ficha seleccionada.
        historial = (agente_a_usar or agente).get_state(config).values.get("messages", [])
        producto = PRODUCTOS[id_producto]
        _, ficha = leer_ficha(producto, link_pdf(producto))
        peso_sin_datos = peso_tarima_sin_datos(consulta_normalizada, {id_producto: ficha}, historial)
        if peso_sin_datos is not None:
            respuesta, evidencias = peso_sin_datos
            respuesta_local = {"respuesta": respuesta, "herramientas": [], "evidencias": evidencias}

    contexto = {"id_producto": id_producto}
    if respuesta_local is not None:
        contexto["respuesta_local"] = respuesta_local["respuesta"]
    resultado = (agente_a_usar or agente).invoke({"messages": [("user", texto)]}, config, context=contexto)
    if respuesta_local is not None:
        return respuesta_local

    documentada = resultado["structured_response"]
    mensajes = resultado["messages"]
    inicio_turno = next(i for i in reversed(range(len(mensajes))) if mensajes[i].type == "human")
    llamadas = []
    fichas = {}
    opciones_busqueda = []
    for m in mensajes[inicio_turno + 1:]:
        llamadas.extend(
            llamada for llamada in getattr(m, "tool_calls", [])
            if llamada["name"] != RespuestaDocumentada.__name__
        )
        if m.type == "tool" and m.name == "obtener_ficha" and m.artifact:
            fichas[m.artifact["id_producto"]] = m.artifact
        if m.type == "tool" and m.name == "buscar_producto":
            opciones_busqueda = m.artifact or []
    herramientas = [f"{llamada['name']}({llamada['args']})" for llamada in llamadas]
    opciones = opciones_busqueda if not fichas else []
    if opciones:
        lista = "\n".join(f"- {opcion['producto']}" for opcion in opciones)
        return {
            "respuesta": f"Encontré estas variantes. ¿Cuál necesitas?\n\n{lista}",
            "herramientas": herramientas,
            "evidencias": [],
            "opciones": opciones,
        }

    ficha_anterior = next(
        (m.artifact for m in reversed(mensajes[:inicio_turno])
         if m.type == "tool" and m.name == "obtener_ficha" and m.artifact),
        None,
    )
    if ficha_anterior is None and id_producto is None and fichas and consulta_normalizada.startswith("y "):
        # Un seguimiento en una sesión nueva no hereda un producto.
        consulta_completa = f" {consulta_normalizada} "
        if not any(
            f" {normalizar(nombre)} " in consulta_completa
            for id_producto in fichas
            for nombre in PRODUCTOS[id_producto]["sinonimos"] + [PRODUCTOS[id_producto]["producto"], id_producto]
        ):
            return {
                "respuesta": "¿De qué producto necesitas esa información?",
                "herramientas": herramientas,
                "evidencias": [],
            }

    mostrar_ficha_completa = len(fichas) == 1
    if ficha_anterior and documentada.referencias and not fichas and not llamadas:
        fichas[ficha_anterior["id_producto"]] = ficha_anterior

    cita_literal = re.search(r"\b(?:qu[eé] dice exactamente|cita (?:literal|textual)(?:mente)?)\b", texto, re.I)
    evidencias = resolver_evidencias(
        documentada.referencias, fichas, mostrar_ficha_completa=mostrar_ficha_completa,
        lineas_de_continuacion=2 if cita_literal else 0,
    )
    respuesta = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1: \2", documentada.respuesta.strip())
    if cita_literal and fichas:
        extractos = [evidencia.extracto for evidencia in evidencias if evidencia.extracto]
        respuesta = "\n\n".join(extractos) or "No pude verificar un extracto literal en la ficha consultada."
    else:
        peso_sin_datos = peso_tarima_sin_datos(consulta_normalizada, fichas, mensajes)
        if peso_sin_datos is not None:
            respuesta, evidencias = peso_sin_datos
    return {
        "respuesta": respuesta,
        "herramientas": herramientas,
        "evidencias": evidencias,
    }


if __name__ == "__main__":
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
        for h in resultado["herramientas"]:
            print(f"   🔧 {h}")
        print("\n" + resultado["respuesta"])
