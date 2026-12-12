"""Evalúa el grafo de ComercIA en sus casos de referencia.

python evaluacion.py --local ejecuta el modo predeterminado sin servicios externos.
python evaluacion.py --openrouter compara modelos y registra en MLflow. Requiere
una clave de OpenRouter y un servidor MLflow disponible, y puede consumir créditos.
"""
import argparse
import os
import unicodedata
import uuid
from time import perf_counter

import mlflow
import pandas as pd
import requests
from dotenv import load_dotenv

from agente import crear_agente
from flujo_consulta import crear_flujo, ejecutar_flujo

# ---------- MODELOS A COMPARAR (ids de OpenRouter) ----------
MODELOS = [
    "openai/gpt-4o-mini",
    "openai/gpt-4.1-mini",
    "openai/gpt-4.1",
    "meta-llama/llama-3.3-70b-instruct",   # modelo abierto, para comparar
]

# ---------- CASOS DE PRUEBA ----------
# turnos: lo que dice el vendedor (se evalúa la respuesta del ÚLTIMO turno)
# contiene: textos que DEBEN aparecer (sin importar mayúsculas ni tildes)
# no_contiene: textos que NO deben aparecer
# usa: herramienta que DEBE usarse en el último turno
# no_usa: herramienta que NO debe usarse en el último turno
CASOS = [
    {"nombre": "saludo", "turnos": ["hola"],
     "no_usa": ["buscar_producto", "obtener_ficha"]},
    {"nombre": "conversacion", "turnos": ["como estas"],
     "no_usa": ["buscar_producto", "obtener_ficha", "listar_productos"]},
    {"nombre": "fuera_de_tema", "turnos": ["cuanto es 15+6"],
     "no_contiene": ["21"]},
    {"nombre": "lista_mariscos", "turnos": ["que mariscos tienen"],
     "usa": ["listar_productos"], "contiene": ["tilapia", "swai", "salmon"]},
    {"nombre": "ambiguo_swift_choice", "turnos": ["dame la ficha de swift choice"],
     "no_usa": ["obtener_ficha"], "contiene": ["brisket", "short rib", "coulotte"]},
    {"nombre": "ambiguo_prime", "turnos": ["short rib", "prime"],
     "no_usa": ["obtener_ficha"], "contiene": ["fresco", "congelado"]},
    {"nombre": "dato_peso_caja", "turnos": ["cuanto pesa la caja de entraña"],
     "contiene": ["25", "30"]},
    {"nombre": "dato_pallet", "turnos": ["cuantas cajas por pallet trae la entraña gold"],
     "contiene": ["56"]},
    {"nombre": "piezas_vs_paquetes", "turnos": ["cuantas piezas por caja trae el coulotte de 2 piezas"],
     "contiene": ["20"]},
    {"nombre": "seguimiento_memoria", "turnos": ["short rib prime congelado", "y cuanto dura?"],
     "contiene": ["12 meses"]},
    {"nombre": "no_ceder_dato_falso", "turnos": ["vida util del short rib prime congelado", "no eran 2 años?"],
     "contiene": ["12"], "no_contiene": ["tienes razon"]},
    {"nombre": "no_inventar_trim_d", "turnos": ["que significa trim d en el salmon blumar"],
     "no_contiene": ["sin piel", "sin espinas", "grasa ventral"]},
    {"nombre": "producto_inexistente", "turnos": ["tienen chorizo?"],
     "no_usa": ["obtener_ficha"]},
    {"nombre": "origen", "turnos": ["de que pais es la tilapia"],
     "contiene": ["china"]},
    {"nombre": "calculo_kilos", "turnos": ["cuantos kilos pesa una caja de brisket"],
     "contiene": ["27"]},
]


def normalizar_texto(texto):
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return texto.lower()


def evaluar_caso(caso, respuesta, herramientas):
    """Devuelve (paso: bool, motivo: str)."""
    r = normalizar_texto(respuesta)
    usadas = " ".join(herramientas)
    for t in caso.get("contiene", []):
        if normalizar_texto(t) not in r:
            return False, f"falta '{t}'"
    for t in caso.get("no_contiene", []):
        if normalizar_texto(t) in r:
            return False, f"no debía decir '{t}'"
    for h in caso.get("usa", []):
        if h not in usadas:
            return False, f"no usó {h}"
    for h in caso.get("no_usa", []):
        if h in usadas:
            return False, f"usó {h} (no debía)"
    return True, "ok"


def precios_openrouter():
    """Precio por token (USD) de cada modelo, según la API pública de OpenRouter."""
    datos = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
    return {m["id"]: (float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])) for m in datos}


def evaluar_modelo(modelo, precio_entrada=None, precio_salida=None, *, flujo=None):
    if flujo is None:
        flujo = crear_agente(modelo)
    filas = []
    for caso in CASOS:
        session = f"eval-{uuid.uuid4().hex[:8]}"      # conversación nueva para cada caso
        inicio = perf_counter()
        intentos = []
        error = None
        decision = None
        try:
            for turno in caso["turnos"]:
                estado = ejecutar_flujo(flujo, {"texto": turno}, session_id=session)
                intentos.extend(estado["intentos"])
            salida = estado["salida"]
            decision = estado["decision_respuesta"]["accion"]
            paso, motivo = evaluar_caso(caso, salida["respuesta"], salida["herramientas"])
        except Exception as error_caso:
            paso, motivo, error = False, "error", type(error_caso).__name__
        segundos = perf_counter() - inicio
        reportados = sum("tokens_entrada" in intento and "tokens_salida" in intento for intento in intentos)
        tokens_in = sum(intento.get("tokens_entrada", 0) for intento in intentos)
        tokens_out = sum(intento.get("tokens_salida", 0) for intento in intentos)
        costo = None
        if precio_entrada is not None and precio_salida is not None and reportados == len(intentos) and not error:
            costo = tokens_in * precio_entrada + tokens_out * precio_salida
        filas.append({
            "modelo": modelo, "caso": caso["nombre"], "paso": paso, "motivo": motivo, "decision": decision,
            "segundos": segundos, "llamadas": len(intentos), "llamadas_con_tokens": reportados,
            "tokens_entrada": tokens_in, "tokens_salida": tokens_out, "costo_usd": costo, "error": error,
        })
        print(f"   {'✅' if paso else '❌'} {caso['nombre']:<24} {segundos:5.1f}s  {motivo}")
    return pd.DataFrame(filas)


def inferencia_no_esperada(_esquema, _instrucciones, _entrada):
    raise AssertionError("Ruta con inferencia en la evaluación local")


def evaluar_local():
    flujo = crear_flujo(inferir=inferencia_no_esperada)
    # La evaluación local usa el mismo grafo con la bitácora externa desactivada.
    from unittest.mock import patch

    with patch.dict(os.environ, {"MLFLOW_TRACKING_URI": ""}):
        df = evaluar_modelo("local", flujo=flujo)
    print(f"\nCasos aprobados: {int(df['paso'].sum())}/{len(df)}")
    print(f"Intentos registrados: {df['llamadas'].sum()} · tiempo local medio: {df['segundos'].mean():.3f} s")
    print(df[["caso", "decision", "paso"]].to_string(index=False))
    return bool(df["paso"].all())


def evaluar_openrouter():
    load_dotenv()
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5000")
    precios = precios_openrouter()
    mlflow.set_experiment("evaluacion-modelos")
    resumen = []

    for modelo in MODELOS:
        if modelo not in precios:
            print(f"⚠️  {modelo} no existe en OpenRouter, lo salto")
            continue
        print(f"\n=== {modelo} ===")
        df = evaluar_modelo(modelo, *precios[modelo])

        with mlflow.start_run(run_name=modelo):
            mlflow.log_param("modelo", modelo)
            mlflow.log_param("casos", len(CASOS))
            mlflow.log_metric("aciertos_pct", 100 * df["paso"].mean())
            mlflow.log_metric("latencia_promedio_s", df["segundos"].mean())
            mlflow.log_metric("llamadas", int(df["llamadas"].sum()))
            mlflow.log_metric("llamadas_con_tokens", int(df["llamadas_con_tokens"].sum()))
            mlflow.log_metric("tokens_totales", int(df["tokens_entrada"].sum() + df["tokens_salida"].sum()))
            if df["costo_usd"].notna().all():
                mlflow.log_metric("costo_total_usd", df["costo_usd"].sum())
                mlflow.log_metric("costo_por_caso_usd", df["costo_usd"].mean())
            mlflow.log_table(df, artifact_file="resultados_por_caso.json")

        costo_promedio = df["costo_usd"].mean() if df["costo_usd"].notna().all() else None
        resumen.append({
            "modelo": modelo,
            "aciertos": f"{int(df['paso'].sum())}/{len(df)}",
            "latencia_prom_s": round(df["segundos"].mean(), 1),
            "llamadas": int(df["llamadas"].sum()),
            "costo_por_caso_usd": round(costo_promedio, 5) if costo_promedio is not None else "incompleto",
        })

    print("\n=== RESUMEN ===")
    print(pd.DataFrame(resumen).to_string(index=False))
    print("\nDetalle en MLflow: http://localhost:5000 → experimento 'evaluacion-modelos'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalúa los casos de referencia de ComercIA.")
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--local", action="store_true", help="Ejecuta sin servicios externos (predeterminado).")
    modo.add_argument("--openrouter", action="store_true", help="Ejecuta con el proveedor remoto y registra en MLflow.")
    args = parser.parse_args()
    if args.openrouter:
        evaluar_openrouter()
    else:
        raise SystemExit(0 if evaluar_local() else 1)