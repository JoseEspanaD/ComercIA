"""Bitácora de ejecución con un registro depurado por operación y por agente."""

import hashlib
import hmac
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from secrets import token_bytes
from time import perf_counter_ns, time_ns
from uuid import uuid4

import mlflow
from mlflow.entities.span import NoOpSpan
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


EXPERIMENTO = "agente-fichas"
LOGGER = logging.getLogger(__name__)
_CLAVE_HUELLAS = token_bytes(32)
HERRAMIENTAS_CONSULTA = {"buscar_producto", "listar_productos", "obtener_ficha"}


@dataclass
class Registro:
    nombre: str
    entradas: dict = field(default_factory=dict)
    salidas: dict = field(default_factory=dict)
    herramientas: list[str] = field(default_factory=list)
    estado: str = "ok"
    pasos: list["Registro"] = field(default_factory=list)
    inicio_ns: int = field(init=False)
    fin_ns: int | None = None
    sesion: str | None = None
    _origen_ns: int = field(default_factory=lambda: time_ns() - perf_counter_ns(), repr=False)

    def __post_init__(self):
        self.inicio_ns = self._origen_ns + perf_counter_ns()

    def cerrar(self):
        self.fin_ns = self._origen_ns + perf_counter_ns()


registro_actual: ContextVar[Registro | None] = ContextVar("registro_actual", default=None)


def habilitada():
    return bool(os.getenv("MLFLOW_TRACKING_URI"))


def huella(texto: str):
    return hmac.new(_CLAVE_HUELLAS, texto.encode("utf-8", errors="surrogatepass"), hashlib.sha256).hexdigest()


def resumir_texto(texto: str):
    return {"caracteres": len(texto), "huella": huella(texto)}


def herramientas_de_consulta(herramientas):
    nombres = (herramienta.partition("(")[0] for herramienta in herramientas)
    return [nombre for nombre in nombres if nombre in HERRAMIENTAS_CONSULTA]


def resumir_respuesta(respuesta):
    return {
        "respuesta": resumir_texto(respuesta["respuesta"]),
        "evidencias": len(respuesta.get("evidencias", [])),
        "opciones": len(respuesta.get("opciones", [])),
    }


def anotar_entrada(registro, texto, sesion, id_producto):
    if registro is None:
        return
    registro.sesion = huella(sesion)
    if texto is not None:
        registro.entradas["consulta"] = resumir_texto(texto)
    if id_producto is not None:
        registro.entradas["producto"] = huella(id_producto)


@contextmanager
def registrar_paso(padre, nombre, *, entradas=None, herramientas=()):
    if padre is None:
        yield None
        return
    # Toda la traza usa la misma referencia para resistir ajustes del reloj de pared.
    paso = Registro(nombre, entradas=entradas or {}, herramientas=list(herramientas), _origen_ns=padre._origen_ns)
    padre.pasos.append(paso)
    try:
        yield paso
    except Exception:
        paso.estado = "error"
        raise
    finally:
        paso.cerrar()


@contextmanager
def registrar_consulta(texto, sesion, id_producto):
    actual = registro_actual.get()
    if actual is None and not habilitada():
        yield None
        return
    registro = actual if actual is not None else Registro("consulta")
    anotar_entrada(registro, texto, sesion, id_producto)
    try:
        yield registro
    except Exception:
        registro.estado = "error"
        raise
    finally:
        if actual is None:
            registro.cerrar()
            publicar(registro)


@lru_cache(maxsize=4)
def id_experimento(uri):
    cliente = MlflowClient(tracking_uri=uri)
    experimento = cliente.get_experiment_by_name(EXPERIMENTO)
    if experimento is not None:
        return experimento.experiment_id
    try:
        return cliente.create_experiment(EXPERIMENTO)
    except MlflowException:
        # Dos solicitudes pueden intentar crear el experimento por primera vez.
        experimento = cliente.get_experiment_by_name(EXPERIMENTO)
        if experimento is None:
            raise
        return experimento.experiment_id


def publicar(registro):
    solicitud = uuid4().hex
    try:
        metadatos = {"mlflow.trace.session": registro.sesion} if registro.sesion else None
        span = mlflow.start_span_no_context(
            registro.nombre, span_type="CHAIN", experiment_id=id_experimento(mlflow.get_tracking_uri()),
            tags={"comercia.solicitud": solicitud}, metadata=metadatos, start_time_ns=registro.inicio_ns,
            inputs=registro.entradas,
        )
        if isinstance(span, NoOpSpan):
            raise RuntimeError("MLflow no creó el registro")
        try:
            for paso in registro.pasos:
                hijo = mlflow.start_span_no_context(
                    paso.nombre, parent_span=span, inputs=paso.entradas, start_time_ns=paso.inicio_ns,
                )
                cerrar_span(hijo, paso)
        finally:
            cerrar_span(span, registro)
    except Exception:
        LOGGER.warning("No se pudo guardar la bitácora de la solicitud %s.", solicitud)


def cerrar_span(span, registro):
    span.end(
        outputs=registro.salidas, status="ERROR" if registro.estado == "error" else "OK",
        attributes={"estado": registro.estado, "herramientas": registro.herramientas},
        end_time_ns=registro.fin_ns,
    )
