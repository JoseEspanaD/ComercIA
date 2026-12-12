"""Cliente compartido e invocación estructurada de un solo intento."""

import os
from typing import Callable, Literal, NotRequired, TypedDict

from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import BaseModel


MODELO = "openai/gpt-4.1-mini"
TipoInferencia = Literal["interpretacion", "sintesis"]
Inferir = Callable[[type[BaseModel], str, str], BaseModel | dict]


class IntentoInferencia(TypedDict):
    tipo: TipoInferencia
    estado: Literal["ok", "salida_invalida", "error_proveedor"]
    tokens_entrada: NotRequired[int]
    tokens_salida: NotRequired[int]


def crear_cliente(modelo=MODELO, **opciones):
    clave = os.getenv("OPENROUTER_API_KEY")
    if not clave:
        raise OpenAIError("Falta configurar OPENROUTER_API_KEY")
    return ChatOpenAI(
        model=modelo, base_url="https://openrouter.ai/api/v1",
        api_key=clave, temperature=0, **opciones,
    )


def inferir_openrouter(esquema, instrucciones, entrada, *, modelo=MODELO):
    load_dotenv()
    cliente = crear_cliente(modelo=modelo, max_retries=0, timeout=15, max_tokens=400)
    return cliente.with_structured_output(esquema, method="function_calling", include_raw=True).invoke([
        ("system", instrucciones), ("human", entrada),
    ])


def ejecutar_inferencia(inferir, intentos, tipo: TipoInferencia, esquema, instrucciones, entrada):
    """Devuelve estado serializable y aplica un presupuesto global de dos intentos por turno."""
    if len(intentos) >= 2:
        return None, intentos
    intento: IntentoInferencia = {"tipo": tipo, "estado": "ok"}
    resultado = None
    try:
        salida = inferir(esquema, instrucciones, entrada)
        if isinstance(salida, dict) and "raw" in salida:
            uso = getattr(salida["raw"], "usage_metadata", None) or {}
            if "input_tokens" in uso:
                intento["tokens_entrada"] = uso["input_tokens"]
            if "output_tokens" in uso:
                intento["tokens_salida"] = uso["output_tokens"]
            salida = salida["parsed"]
        resultado = esquema.model_validate(salida)
    except (OpenAIError, TimeoutError, ConnectionError):
        intento["estado"] = "error_proveedor"
    except (ValueError, OutputParserException):
        intento["estado"] = "salida_invalida"
    return resultado, [*intentos, intento]
