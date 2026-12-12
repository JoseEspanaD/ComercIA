from pathlib import Path
from typing import Literal, TypedDict
from urllib.parse import quote

from pdfminer.pdfexceptions import PDFException
from pydantic import BaseModel, Field

from extraer import extraer_paginas


class FichaLeida(TypedDict):
    id_producto: str
    producto: str
    url_pdf: str
    url_local: str
    paginas: list[list[str]]
    origen_texto: Literal["pdf", "respaldo", "sin_texto"]


def url_ficha(producto, base_url):
    if producto["url_pdf"].startswith("http"):
        return producto["url_pdf"]
    return f"{base_url}/fichas/{producto['archivo']}"


class Evidencia(BaseModel):
    id_producto: str
    producto: str
    url_pdf: str
    pagina: int | None = None
    extracto: str | None = None


class ReferenciaFicha(BaseModel):
    """Página y primer y último renglón que respaldan un dato."""

    id_producto: str
    pagina: int
    linea_inicio: int
    linea_fin: int


class RespuestaDocumentada(BaseModel):
    """Respuesta final para el vendedor.
    Si el mensaje es un saludo, conversación, algo fuera de tema, o pides aclarar qué producto
    necesita, responde directo SIN consultar fichas y deja referencias vacías.
    Si la respuesta incluye datos técnicos de un producto, incluye las referencias de la ficha consultada."""

    respuesta: str
    referencias: list[ReferenciaFicha] = Field(
        default_factory=list,
        description="Citas de la ficha consultada. Lista vacía si la respuesta no tiene datos técnicos.",
    )

def leer_ficha(producto, url_pdf) -> tuple[str, FichaLeida]:
    """Prepara el texto numerado y guarda las mismas líneas para validar las citas."""
    ruta = Path("fichas") / producto["archivo"]
    try:
        paginas = [texto.splitlines() for texto in extraer_paginas(ruta)]
    except (OSError, PDFException):
        paginas = []

    origen: Literal["pdf", "respaldo", "sin_texto"] = "sin_texto"
    if any(paginas):
        origen = "pdf"
        secciones = []
        for numero, lineas in enumerate(paginas, 1):
            if lineas:
                cuerpo = "\n".join(f"{linea} | {texto}" for linea, texto in enumerate(lineas, 1))
                secciones.append(f"PÁGINA {numero}\n{cuerpo}")
        texto = "\n\n".join(secciones)
    else:
        respaldo = Path("textos") / ruta.with_suffix(".txt").name
        try:
            texto_respaldo = respaldo.read_text(encoding="utf-8")
            texto = "Texto sin referencias de página:\n" + texto_respaldo
            if texto_respaldo.strip():
                origen = "respaldo"
        except FileNotFoundError:
            texto = "La ficha no tiene texto disponible para consultar."

    ficha: FichaLeida = {
        "id_producto": producto["id"],
        "producto": producto["producto"],
        "url_pdf": url_pdf,
        "url_local": f"/fichas/{quote(producto['archivo'], safe='')}",
        "paginas": paginas,
        "origen_texto": origen,
    }
    return texto, ficha


def resolver_evidencias(
    referencias, fichas, *, mostrar_ficha_completa=True, lineas_de_continuacion=0, incluir_linea_anterior=True,
):
    """Resuelve referencias solo contra las líneas extraídas de las fichas consultadas."""
    evidencias = []
    usadas = set()
    for referencia in referencias:
        id_producto = referencia.id_producto
        ficha = fichas.get(id_producto)
        pagina = referencia.pagina
        inicio, fin = referencia.linea_inicio, referencia.linea_fin
        clave = (id_producto, pagina, inicio, fin)
        if ficha is None or clave in usadas or not 1 <= pagina <= len(ficha["paginas"]):
            continue
        lineas = ficha["paginas"][pagina - 1]
        if not 1 <= inicio <= fin <= len(lineas) or fin - inicio >= 8:
            continue
        desde = inicio - 1
        if inicio == fin and incluir_linea_anterior and not lineas_de_continuacion:
            desde = max(0, desde - 1)
        extracto = "\n".join(lineas[desde:fin + lineas_de_continuacion]).strip()
        if extracto:
            usadas.add(clave)
            evidencias.append(Evidencia(
                id_producto=id_producto,
                producto=ficha["producto"],
                url_pdf=f"{ficha['url_local']}#page={pagina}",
                pagina=pagina,
                extracto=extracto,
            ))
            if len(evidencias) == 6:
                break

    if not evidencias and mostrar_ficha_completa:
        evidencias = [
            Evidencia(id_producto=ficha["id_producto"], producto=ficha["producto"], url_pdf=ficha["url_pdf"])
            for ficha in fichas.values()
        ][:6]
    return evidencias
