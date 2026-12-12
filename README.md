# ComercIA

ComercIA es un asistente en español para vendedores de productos cárnicos y del mar. Permite consultar las 16 fichas del catálogo desde el navegador y encontrar datos de peso, empaque, conservación y vida útil sin buscar manualmente en los PDF.

## Funcionalidades

- Consultas por texto o nota de voz, con seguimiento del producto durante la sesión.
- Búsqueda en el catálogo, selección de variantes y comparación de dos productos.
- Citas con enlace a la página del PDF y cálculos de cantidades y pesos respaldados por las fichas.
- Resumen técnico de la conversación, exportación a PDF y enlace para compartir por WhatsApp.

## Arquitectura

FastAPI sirve la interfaz web y los PDF. Las consultas por texto, voz transcrita y consola pasan por el mismo grafo de LangGraph, con memoria por sesión en el proceso.

| Agente | Responsabilidad |
| --- | --- |
| Recepción | Valida el alcance, identifica la intención y usa el contexto de la sesión. Pide aclaración cuando falta información. |
| Evidencia documental | Busca productos con RapidFuzz, devuelve opciones si hay variantes y lee por página la ficha confirmada con pdfplumber. |
| Respuesta | Valida citas y operandos antes de responder. Pide un dato o indica que no puede verificarlo cuando la evidencia es insuficiente. |

Las rutas locales usan cero llamadas al modelo. El grafo usa GPT‑4.1 mini mediante LangChain y OpenRouter cuando necesita interpretar la consulta o seleccionar pasajes, con un máximo de dos intentos por turno. Para la voz, FFmpeg convierte los formatos que lo requieren y Whisper transcribe mediante OpenRouter. ReportLab genera los PDF de resumen. MLflow registra los tiempos, herramientas, decisiones, entradas y salidas depuradas de cada agente ejecutado.

## Instalación y arranque

Necesitas Git, Docker con Compose v2 o posterior y los puertos `8000` y `5000` libres. Los ejemplos usan Bash y `curl`. Docker instala Python 3.14, FFmpeg y las dependencias.

```bash
git clone https://github.com/JoseEspanaD/ComercIA.git
cd ComercIA
cp .env.example .env
```

| Variable | Configuración |
| --- | --- |
| `OPENROUTER_API_KEY` | Déjala vacía para las consultas locales. Añade una clave en `.env` para la inferencia y la transcripción. [Claves de OpenRouter](https://openrouter.ai/keys) |
| `BASE_URL` | Dirección para los enlaces a fichas completas servidas por la aplicación. Por defecto, `http://localhost:8000`. |
| `MLFLOW_TRACKING_URI` | Compose configura `http://mlflow:5000`. En ejecución directa, déjala sin definir para desactivar las trazas o indica la URI de tu servidor MLflow. |

```bash
docker compose up -d --build --wait
curl -fsS --retry 10 --retry-connrefused http://localhost:8000/health
```

Abre el [chat](http://localhost:8000), la [API interactiva](http://localhost:8000/docs) o el [panel de MLflow](http://localhost:5000) en **agente-fichas → Traces**. En WSL2, habilita la integración de Docker Desktop con tu distribución. Para detener los servicios, ejecuta `docker compose down`.

### Ejecución directa con Python

Desde la raíz clonada, con `.env` preparado, usa Python 3.14 con `venv` y `pip`. Para convertir notas de voz en formatos como WebM, instala FFmpeg y asegúrate de que esté en el `PATH`.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Para consultar desde la terminal, usa `python agente.py` con el entorno activado.

## Pruebas locales

Con Compose en ejecución, verifica la aplicación sin consumir créditos.

```bash
docker compose exec -T -e LANGGRAPH_STRICT_MSGPACK=true api python -m unittest discover -s tests -v
docker compose exec -T api python evaluacion.py --local
```

En el entorno virtual puedes ejecutar `LANGGRAPH_STRICT_MSGPACK=true python -m unittest discover -s tests -v` y `python evaluacion.py --local` directamente. La suite simula el modelo y la transcripción. La evaluación verifica 15 casos de referencia sin inferencia.

En el chat, escribe «Short Rib», pulsa **Consultar ficha** en **Short Rib Swift Prime (congelado)**, pregunta «¿Cuánto dura?» y abre la cita. Para una nota de voz, concede permiso al micrófono y configura la clave de OpenRouter.

[Plan y evidencias del proyecto](docs/PLAN_DESARROLLO.md) · [Licencia MIT](LICENSE)
