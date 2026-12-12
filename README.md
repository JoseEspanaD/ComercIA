# Agente de Fichas Técnicas para Vendedores 🥩🐟

Hackathon · Product Development · Maestría en Ciencia de Datos · Universidad Galileo

Cuando un vendedor necesita confirmar el peso, la vida útil o el empaque de un producto, suele tener que buscar el dato entre varios PDF. Este asistente permite consultar las **16 fichas del catálogo por texto o nota de voz**, desde el navegador y en español.

## 🚀 Cómo levantarlo

Necesitas Docker con Compose v2. Las consultas locales usan los PDF incluidos. Para la inferencia y la transcripción necesitas una clave habilitada para GPT‑4.1 mini y Whisper. Si usas WSL2, activa la integración de Docker Desktop con tu distribución. [Claves de OpenRouter](https://openrouter.ai/keys)

1. Clona el repositorio y prepara el archivo de configuración.

   ```bash
   git clone https://github.com/JoseEspanaD/ComercIA.git
   cd ComercIA
   cp .env.example .env
   ```

2. Abre `.env`, configura `OPENROUTER_API_KEY` y levanta los servicios.

   ```bash
   docker compose up -d --build
   ```

3. Abre la aplicación. Concede permiso al micrófono cuando uses una nota de voz.

   | Servicio | Dirección |
   |---|---|
   | 💬 Chat del vendedor | [localhost:8000](http://localhost:8000) |
   | 📚 API interactiva | [localhost:8000/docs](http://localhost:8000/docs) |
   | 📊 Trazas en MLflow | [localhost:5000](http://localhost:5000) |

Usa `docker compose ps` para comprobar el estado y `docker compose down` para detener los servicios. Si sirves la API en otra dirección, puedes configurar `BASE_URL` en `.env` para los enlaces a fichas completas.

### 📱 Probar la app desde el teléfono (opcional)

1. Instala `cloudflared` una sola vez en la computadora donde corre la app. En Ubuntu/WSL2 para x86-64, descarga el `.deb` amd64 y ejecuta `sudo apt install ./cloudflared-linux-amd64.deb` desde la carpeta de descarga. [Descargas oficiales de Cloudflare](https://developers.cloudflare.com/tunnel/downloads/).
2. Con la app levantada, ejecuta este comando en una terminal nueva de la computadora.

   ```bash
   cloudflared tunnel --url http://localhost:8000
   ```

3. Abre en el navegador del teléfono la URL `https://…trycloudflare.com` que imprime la terminal. Concede permiso al micrófono para enviar notas de voz.

Si algún enlace a una ficha completa apunta a `localhost`, configura `BASE_URL` en `.env` con la URL HTTPS del túnel y ejecuta `docker compose up -d --force-recreate api` desde el repositorio.

La URL cambia cada vez que abres el túnel. Compártela solo con quienes harán la prueba, porque cualquier persona con el enlace puede usar la app y consumir tus créditos de OpenRouter. Pulsa `Ctrl+C` en la terminal del túnel para cerrarlo al terminar.

## ✨ Qué puedes hacer

- **Consultar por texto o voz** datos como empaque, peso y conservación. El chat recuerda el producto para preguntas de seguimiento.
- **Ver la evidencia** y abrir la página exacta del PDF cuando la cita se puede verificar.
- **Elegir y comparar variantes** lado a lado. Escribe «Short Rib» para ver las opciones de ese corte.
- **Calcular pesos y cantidades** con los datos de la ficha. Pregunta «¿Cuánto pesan dos cajas de Entraña Gold?» para ver cómo se presenta un rango estimado.
- **Generar un resumen técnico de la conversación** y descargarlo en PDF.

## 🏗️ Cómo funciona

FastAPI sirve el chat y los PDF. Texto, voz transcrita y consola (`python agente.py`) usan el mismo grafo de LangGraph.

```mermaid
flowchart LR
    Entrada["Texto, voz transcrita o consola"] --> Recepcion["Recepción y aclaración"]
    Recepcion -->|"Buscar, listar o leer"| Evidencia["Evidencia documental"]
    Recepcion -->|"Saludo, aclaración o rechazo"| Respuesta["Respuesta con evidencia"]
    Evidencia -->|"Ficha confirmada, opciones o ausencia"| Respuesta
    Respuesta --> Vendedor["Vendedor"]
    Vendedor -. confirma variante o aporta un dato .-> Entrada
```

- **Recepción** valida el alcance, clasifica y pide aclaraciones. Rechaza solicitudes ajenas a las fichas.
- **Evidencia documental** busca con RapidFuzz y recupera páginas con pdfplumber. Pide confirmar la variante antes de abrir su ficha e informa si faltan páginas.
- **Respuesta** verifica las citas y los operandos de los cálculos. Si la información es insuficiente, pide un dato o se abstiene.

Para agregar una ficha, guarda el PDF en `fichas/`, crea su entrada en `catalogo.json` y reconstruye la API con `docker compose up -d --build`. El comparador muestra los atributos que puede verificar.

Las rutas locales usan cero llamadas al modelo. La síntesis usa una y el máximo por turno es dos cuando hace falta interpretar la consulta. La transcripción de una nota es una operación aparte. La memoria por sesión dura mientras el proceso siga activo.

Con MLflow activo, abre **Traces** en **agente-fichas**. Cada solicitud registra tiempos, decisiones, herramientas, entradas y salidas depuradas por agente ejecutado. Usa `comercia.solicitud` para localizar una traza y `mlflow.trace.session` para agrupar turnos del mismo proceso. Las entradas y respuestas de texto se representan con huellas y su longitud.

## 🧪 Verificación local

Con las dependencias de `requirements.txt` instaladas en Python 3.14, ejecuta desde la raíz.

```bash
LANGGRAPH_STRICT_MSGPACK=true python -m unittest discover -s tests -v
python evaluacion.py --local
```

La suite usa dobles para inferencia y audio y SQLite temporal para revisar las trazas. La evaluación local reporta los aciertos, decisiones, llamadas y tiempos de los 15 casos de referencia.

Para recorrer la interfaz, escribe «Short Rib», selecciona la variante congelada, pregunta por el peso de la caja y luego por la vida útil. Abre una cita paginada, elige dos variantes para comparar y agrega la tabla al resumen para descargarlo.

### Evaluación histórica de modelos

Esta corrida histórica corresponde al flujo anterior y cubre los mismos 15 casos de referencia.

| Modelo | Aciertos | Latencia promedio | Costo por consulta |
|---|---|---|---|
| GPT‑4o mini | 13/15 | 4.7 s | $0.0020 |
| **GPT‑4.1 mini** ✅ | **15/15** | 5.1 s | **$0.0031** |
| GPT‑4.1 | 15/15 | 2.5 s | $0.0113 |
| Llama 3.3 70B | 11/15 | 1.9 s | $0.0042 |

- **Calidad:** GPT‑4.1 mini empata con GPT‑4.1 en aciertos. En una ficha técnica, un dato equivocado puede costar una venta, así que la calidad es el criterio principal.
- **Costo:** cuesta 3.6 veces menos que GPT‑4.1 con la misma precisión, unos $3 frente a $11 por cada 1,000 consultas.
- **Latencia:** unos 5 segundos por respuesta. Si se necesita más velocidad, GPT‑4.1 responde en la mitad del tiempo con un costo mayor.
- **Privacidad:** un modelo abierto permitiría procesar las fichas localmente, pero Llama 3.3 70B eligió variantes sin preguntar al vendedor y no sostuvo el dato de la ficha cuando el vendedor insistió con uno falso.
- **GPT‑4o mini** falló dos casos al entrar en ciclos de llamadas a herramientas, que el límite del agente (`ModelCallLimitMiddleware`) detuvo.

El modo remoto requiere `python evaluacion.py --openrouter`. Registra en `evaluacion-modelos` los aciertos, tiempos, llamadas y el uso informado por el proveedor. Puede consumir créditos. Las mediciones remotas del nuevo grafo quedan pendientes de una corrida autorizada.

## 📄 Licencia

Código bajo licencia [MIT](LICENSE).
