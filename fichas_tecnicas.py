import re

from pydantic import BaseModel

from evidencia import Evidencia, ReferenciaFicha, leer_ficha, resolver_evidencias


class OpcionFicha(BaseModel):
    id: str
    producto: str


class DatoFicha(BaseModel):
    valor: str
    fuente: Evidencia


class CampoFicha(BaseModel):
    titulo: str
    datos: list[DatoFicha]


class FichaComparable(OpcionFicha):
    url_pdf: str
    campos: list[CampoFicha]


# Etiquetas que aparecen en las fichas. Las plantillas conservan el alcance y la unidad del dato.
ATRIBUTOS = (
    ("Peso declarado", (
        (r"^Avg Wgt/Box \(lbs\):\s*(\d+(?:\.\d+)?)\b", "{} lb promedio por caja"),
        (r"^Net case weight:\s*(\d+(?:\.\d+)?)\s*lb\b", "{} lb netas por caja"),
        (r"^Peso promedio por caja:\s*(\d+(?:\s+a\s+\d+)?)\s*libras\b", "{} lb promedio por caja"),
        (r"^Peso Neto:\s*(\d+(?:[.,]\d+)?)\s*kg\b", "{} kg netos"),
        (r"^Peso:\s*(\d+(?:[.,]\d+)?)\s*kg\b", "{} kg de peso declarado"),
    )),
    ("Presentación", (
        (r"^PC Per Package:\s*(\d+)\b", "Piezas por paquete · {}"),
        (r"^Packages Per Box:\s*(\d+)\b", "Paquetes por caja · {}"),
        (r"^Whole Pieces/Box:\s*(\d+)\b", "Piezas por caja · {}"),
        (r"^Case pack:\s*(.+)", "Empaque por caja · {}"),
        (r"^Piezas por bolsa:\s*(\d+(?:\s+a\s+\d+)?)\b", "Piezas por bolsa · {}"),
        (r"^Bolsas por caja:\s*(\d+(?:\s+a\s+\d+)?)\b", "Bolsas por caja · {}"),
        (r"^Empaque:\s*(Bolsa sellad[ao] al vac[ií]o)\b", "{}"),
    )),
    ("Conservación", (
        (r"^Fresh Frozen:\s*Fresh$", "Fresco"),
        (r"^Fresh Frozen:\s*Frozen$", "Congelado"),
        (r"^Fresh Frozen:\s*Both$", "Fresco y congelado"),
        (r"^Storage:\s*Keep frozen\s*([-−]?\d+)\s*°?C or below", "Congelado a {} °C o menos"),
        (r"^(Mantener a\s*[-−]\s*\d+\s*°\s*C)\b", "{}"),
        (r"\b((?:Refrigerado|Congelado) a Temperatura[^°]+°\s*C)\b", "{}"),
    )),
    ("Vida útil", (
        (r"^Shelf Life \(([^)]+)\):\s*(\d+) Days?\b", "{1} días a {0}"),
        (r"^Shelf Life \(([^)]+)\):\s*(\d+) Months?\b", "{1} meses a {0}"),
        (r"^(?:Product )?Shelf[- ]life:\s*(\d+) Months?\b", "{} meses"),
        (r"\bVida útil esperada \(([^)]+)\):\s*(\d+\s+(?:días?|mes(?:es)?|años?))\b", "{1} ({0})"),
        (r"^Duración:\s*(\d+) meses\b", "{} meses"),
    )),
    ("Grado indicado", (
        (r"^Label Grade:\s*(.+)", "{}"),
    )),
)


def ficha_comparable(producto, url_pdf):
    """Extrae atributos explícitos con la misma evidencia paginada que usa el chat."""
    _, ficha = leer_ficha(producto, url_pdf)
    return resumen_de_ficha(ficha)


def resumen_de_ficha(ficha, *, incluir_linea_anterior=True):
    """Reutiliza los atributos del comparador cuando el grafo ya tiene la ficha."""
    id_producto = ficha["id_producto"]
    fichas = {id_producto: ficha}
    campos = []
    for titulo, patrones in ATRIBUTOS:
        datos = {}
        for pagina, lineas in enumerate(ficha["paginas"], 1):
            for renglon, linea in enumerate(lineas, 1):
                for patron, plantilla in patrones:
                    coincidencia = re.search(patron, linea.strip(), re.IGNORECASE)
                    if coincidencia is None:
                        continue
                    valor = plantilla.format(*coincidencia.groups()).strip()
                    valor = re.sub(r"(?<=\d) F\b", " °F", valor)
                    if valor not in datos:
                        referencia = ReferenciaFicha(
                            id_producto=id_producto, pagina=pagina, linea_inicio=renglon, linea_fin=renglon,
                        )
                        fuente, = resolver_evidencias(
                            [referencia], fichas, mostrar_ficha_completa=False,
                            incluir_linea_anterior=incluir_linea_anterior,
                        )
                        datos[valor] = DatoFicha(valor=valor, fuente=fuente)
                    break
        campos.append(CampoFicha(titulo=titulo, datos=list(datos.values())))
    return FichaComparable(id=id_producto, producto=ficha["producto"], url_pdf=ficha["url_pdf"], campos=campos)
