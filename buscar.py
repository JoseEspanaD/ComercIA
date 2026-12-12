import json
import re
import unicodedata
from pathlib import Path
from rapidfuzz import fuzz

UMBRAL_MINIMO = 55   # por debajo de esto: "no encontré el producto"
MARGEN_DUDA = 5      # si el 1º y el 2º están a menos de 5 puntos: hay que preguntar

catalogo = json.loads(Path("catalogo.json").read_text(encoding="utf-8"))


def normalizar(texto):
    """Minúsculas, sin tildes ni eñes, sin signos: '¿Entraña?' -> 'entrana'"""
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", texto).split())


def puntaje(frase, consulta):
    """Qué tanto se parecen un sinónimo y lo que dijo el vendedor."""
    if len(frase) <= len(consulta):
        s = fuzz.partial_ratio(frase, consulta)   # sinónimo dentro de la consulta
        peso = len(frase)
    else:
        s = fuzz.partial_ratio(consulta, frase)   # consulta corta dentro del sinónimo ("swift")
        peso = len(consulta)
    s = max(s, fuzz.token_sort_ratio(frase, consulta))  # mismas palabras en otro orden ("rib short")
    return s * peso / (peso + 3)

def productos_de_categoria(categoria=""):
    return [p for p in catalogo if not categoria or p["categoria"] == categoria]


def candidatos_ambiguos(resultado):
    if resultado["estado"] != "ambiguo":
        return []
    mejor = resultado["candidatos"][0]["puntaje"]
    candidatos = [
        candidato for candidato in resultado["candidatos"]
        if candidato["puntaje"] >= UMBRAL_MINIMO and mejor - candidato["puntaje"] < MARGEN_DUDA
    ]
    return candidatos if len(candidatos) > 1 else []


def buscar_producto(consulta, top=3, *, productos=None):
    q = normalizar(consulta)
    resultados = []
    exactos = 0
    candidatos_busqueda = catalogo if productos is None else productos
    for p in candidatos_busqueda:
        frases = p["sinonimos"] + [p["producto"], p["proveedor"]]        
        exacto = q in (normalizar(p["producto"]), normalizar(p["id"]))
        if exacto:
            exactos += 1
        mejor = 100.0 if exacto else max(puntaje(normalizar(f), q) for f in frases)
        resultados.append({"id": p["id"], "producto": p["producto"], "puntaje": round(mejor, 1)})

    resultados.sort(key=lambda r: r["puntaje"], reverse=True)
    candidatos = resultados[:top]

    if not resultados or resultados[0]["puntaje"] < UMBRAL_MINIMO:
        estado = "no_encontrado"
    elif exactos != 1 and len(resultados) > 1 and resultados[0]["puntaje"] - resultados[1]["puntaje"] < MARGEN_DUDA:
        estado = "ambiguo"
    else:
        estado = "encontrado"

    return {"estado": estado, "candidatos": candidatos}


if __name__ == "__main__":
    while True:
        consulta = input("\nVendedor (Enter vacío para salir): ")
        if not consulta:
            break
        r = buscar_producto(consulta)
        print("Estado:", r["estado"])
        for c in r["candidatos"]:
            print(f"  {c['puntaje']:5}  {c['producto']}")