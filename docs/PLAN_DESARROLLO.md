# Plan de desarrollo de ComercIA

**Estado.** Plan aprobado y cinco fases integradas en `master` el 12 de diciembre de 2026 (`8641549`). **Base inicial.** `master` en `200ff2a`, con 22 pruebas locales aprobadas en la revisión previa. **Referencia.** `../Instrucciones_Propuesta.pdf`, p. 1, «Qué tienen que hacer», puntos 5 y 6. La p. 2 pide describir el plan para cada requisito y los riesgos de acceso, permisos y confidencialidad.

## Objetivo y alcance

Migrar el chat a un `StateGraph` de LangGraph dentro de FastAPI, con tres agentes que tengan decisiones, límites y resultados verificables. Conservar las consultas por texto y voz, el listado del catálogo, la selección y comparación de variantes, el seguimiento por sesión, las citas, los cálculos respaldados por fichas, el PDF del resumen y los enlaces de WhatsApp.

| Agente | Responsabilidad y decisiones | Código reutilizable |
| --- | --- | --- |
| Recepción y aclaración | Valida la consulta y determina intención y contexto. Resuelve cortesías, rechaza solicitudes ajenas a las fichas y pide el producto si falta. Conserva el producto seleccionado para preguntas sobre sus atributos y reconoce la mención explícita de otro. | `normalizar`, `CORTESIAS`, reglas de selección y memoria de `consultar`. |
| Evidencia documental | Busca o lista productos del catálogo. Decide si hay coincidencia, variantes o ausencia de datos. Recupera la ficha y devuelve pasajes con procedencia, o indica qué información falta. | `buscar_producto`, `candidatos_ambiguos`, `leer_ficha`, caché de extracción y reglas de `ficha_comparable`. |
| Respuesta con evidencia | Elige entre respuesta local, cita literal, cálculo, síntesis o abstención. Publica datos técnicos cuando tienen respaldo suficiente. Devuelve la respuesta y las acciones que ya entiende la interfaz. | `RespuestaDocumentada`, `resolver_evidencias`, manejo del peso de tarima y formato de `consultar`. |

El grafo tendrá rutas condicionales y un estado tipado. La memoria por `session_id` conserva el producto confirmado y las aclaraciones pendientes. Las evidencias y decisiones del turno se reinician con cada consulta. Si hay variantes, el turno devuelve `opciones` y la selección del vendedor entra por el flujo web actual. El contrato de `consultar` y los esquemas de `/preguntar` y `/audio` sirven de frontera con la interfaz y la consola. [`agente.py`](../agente.py) · [`api.py`](../api.py) · [`static/index.html`](../static/index.html)

**Presupuesto propuesto por turno:** cero llamadas al LLM en rutas locales, una para una síntesis habitual y un máximo de dos intentos de inferencia cuando una interpretación previa sea necesaria. Se comparte el límite entre roles y se controla el comportamiento de reintentos del cliente y de la salida estructurada. Una salida insuficiente genera aclaración o abstención. La voz añade como máximo un intento de transcripción por envío de audio. Al modelo se le pasan la consulta, el contexto pertinente y los pasajes necesarios de la ficha confirmada. [`buscar.py`](../buscar.py) · [`evidencia.py`](../evidencia.py) · [`transcribir.py`](../transcribir.py)

## Fases y orden de integración

Cada fase se desarrolla en su propia rama. Los archivos indicados señalan el alcance previsto. Las pruebas nuevas se reservan para contratos o casos que la suite existente todavía no cubre.

### Fase 1 · Fijar el comportamiento de referencia

- **Rama y dependencia.** `test/01-contratos-regresion`, desde `master` con el plan aprobado. Commit sugerido `test: fijar contratos y regresiones de ComercIA`.
- **Tareas.** Ejecutar y documentar la suite de referencia. Completar los casos faltantes de contrato y conservar ejemplos representativos de los 15 casos de `evaluacion.py`. Preparar un doble del modelo y otro de transcripción que permitan contar llamadas e impedir tráfico a OpenRouter durante las pruebas.
- **Reutilización y archivos.** `tests/test_consolidacion.py`, `tests/test_calculos.py`, `tests/test_evidencia.py`, `tests/test_fichas_tecnicas.py` y `tests/test_resumen_tecnico.py`. Añadir `tests/test_contrato_api.py` para cobertura faltante de API. `evaluacion.py` y `static/index.html` sirven como referencia.
- **Pruebas y aceptación.** Suite completa en verde. Cubrir selección explícita, seguimiento por sesión, catálogo, variantes, audio simulado con `id_producto`, comparación y exportación. Verificar campos de respuesta, códigos aplicables, `Server-Timing`, transcripción y enlaces. Conservar los casos que ya comprueban citas y el peso de tarima. Si se descubre una brecha previa, registrarla como tal y asignarla a la fase correspondiente.

### Fase 2 · Grafo y agentes de recepción y evidencia

- **Rama y dependencia.** `feat/02-grafo-recepcion-evidencia`, después de integrar la fase 1. Commits sugeridos `feat: definir el estado y las rutas del grafo` y `feat: incorporar recepción y evidencia del catálogo`.
- **Tareas.** Crear el grafo, sus contratos internos y las rutas locales de recepción y consulta de fichas. Encapsular la política de rechazo por rol. Resolver selección, seguimiento, ambigüedad, catálogo y PDF ausente mediante decisiones tipadas. Preparar la entrega de evidencia al agente de respuesta. Probar el grafo de forma aislada mientras la API sigue usando el flujo actual.
- **Reutilización y archivos.** Nuevo `flujo_consulta.py` y `tests/test_flujo_consulta.py`. Reutilizar `buscar.py`, `extraer.py`, `evidencia.py`, `fichas_tecnicas.py` y las funciones locales de `agente.py`. Extraer una función existente solo si hace falta compartirla entre los dos flujos.
- **Pruebas y aceptación.** Las rutas locales producen resultados reproducibles con cero llamadas al LLM. Probar «Short Rib» ambiguo, coincidencia exacta, consulta de atributo con producto seleccionado, cambio explícito de producto, aislamiento de sesiones, fuera de alcance, ficha ausente y respaldo sin páginas. Verificar que una consulta ambigua no carga otra ficha por su cuenta.

### Fase 3 · Respuesta fundamentada e inferencia selectiva

- **Rama y dependencia.** `feat/03-respuesta-con-evidencia`, después de la fase 2. Commits sugeridos `feat: generar respuestas a partir de evidencia confirmada` y `test: verificar abstenciones y presupuesto de inferencia`.
- **Tareas.** Incorporar el tercer agente y completar el grafo. Resolver localmente citas literales y cálculos con operandos verificados cuando haya reglas claras. Preservar unidades, rangos, condiciones y la diferencia entre peso neto y promedio. Para preguntas abiertas, acotar el contexto y validar la salida estructurada. Permitir una interpretación adicional solo si se necesita para resolver la intención o el producto. Ante una cita inválida, usar un extracto solo si respalda el dato consultado. Si la evidencia sigue siendo insuficiente, pedir aclaración o indicar la ausencia. Mantener el grafo bajo prueba directa hasta la integración con la API.
- **Reutilización y archivos.** `flujo_consulta.py`, `agente.py`, `evidencia.py`, `fichas_tecnicas.py`, `tests/test_flujo_consulta.py`, `tests/test_calculos.py` y `tests/test_evidencia.py`. Reutilizar el cliente de modelo y los esquemas de respuesta existentes.
- **Pruebas y aceptación.** Con dobles, comprobar cero llamadas en casos locales, una en síntesis habitual y máximo dos intentos en casos que requieren interpretación. Probar valores sin evidencia, referencias de otra ficha, rangos, unidades, citas literales, tarima con datos insuficientes, salida malformada y fallo del proveedor. Verificar que las cifras estructuradas coincidan con la fuente o con el cálculo verificable. Una ubicación de cita válida por sí sola solo acredita que existe el pasaje.

### Fase 4 · Bitácora por ejecución

- **Rama y dependencia.** `feat/04-bitacora-por-agente`, después de la fase 3. Commit sugerido `feat: registrar ejecuciones y decisiones de cada agente en MLflow`.
- **Tareas.** Reutilizar MLflow y su almacenamiento actual. Instrumentar una traza por solicitud y un registro por rol ejecutado, con hora de inicio, duración, entradas y salidas depuradas, herramientas, decisión y estado. Correlacionar por identificador de solicitud y sesión. Registrar llamadas y tokens cuando el cliente informe el uso. Incluir transcripción y error de carga en la traza de audio. Registrar comparación y exportación como operaciones locales si forman parte de la demostración. Verificar la convivencia con el autolog actual para evitar duplicar trazas o capturar datos sin depurar.
- **Reutilización y archivos.** `agente.py`, `flujo_consulta.py`, `api.py`, configuración existente de MLflow en `docker-compose.yml` como referencia y nuevo `tests/test_bitacora.py`. Mantener las credenciales, el audio crudo y los datos confidenciales fuera de las trazas. Si se usan datos confidenciales en la propuesta o la demostración, anonimizar los ejemplos y documentar los permisos.
- **Pruebas y aceptación.** Usar MLflow con SQLite temporal. Comprobar una traza por solicitud y los campos requeridos para los roles ejecutados. Cubrir respuesta local, síntesis simulada, aclaración, rechazo y error. Verificar que quede registrada la respuesta que recibe el vendedor y que no se vuelquen secretos ni adjuntos de audio. Evaluar que una falla de observabilidad quede visible sin romper la consulta.

### Fase 5 · Integrar, documentar y validar el flujo completo

- **Rama y dependencia.** `feat/05-integracion-multiagente`, después de la fase 4. Commits sugeridos `feat: conectar texto y voz al flujo multiagente` y `docs: documentar arquitectura y verificación local`.
- **Tareas.** Activar el grafo detrás de `consultar` para texto, voz y consola. Confirmar que el formato de salida, la memoria y las opciones sigan siendo compatibles. Retirar el flujo anterior una vez cubierta la equivalencia y adaptar los puntos de entrada de `evaluacion.py` que dependan del agente anterior o de su estado de mensajes. Conservar el listado, el comparador, la exportación y los enlaces actuales. Documentar el diagrama, los límites de los tres roles, el protocolo de pruebas y cómo inspeccionar una ejecución.
- **Reutilización y archivos.** `agente.py`, `api.py`, `flujo_consulta.py`, `evaluacion.py`, `README.md` y las pruebas de las fases anteriores. `static/index.html`, `static/resumen-tecnico.js` y `resumen_tecnico.py` son superficies de regresión. Limitar sus cambios a correcciones de compatibilidad demostradas por pruebas.
- **Pruebas y aceptación.** Suite completa con dobles y prueba manual local de selección, seguimiento, enlaces a PDF, comparación y resumen. Verificar el recorrido multipart con transcripción simulada. Demostrar tres decisiones de agente y una traza completa con preguntas reales anonimizadas o ejemplos de prueba. Comparar los mismos casos antes y después y registrar aciertos, aclaraciones o abstenciones, número de llamadas y tiempo local. Los resultados con dobles acreditan el flujo y el presupuesto de llamadas. La latencia y los tokens del proveedor quedan pendientes de una evaluación externa autorizada. Cada integrante debe poder explicar cualquier parte del flujo y su verificación.

## Matriz de los seis requisitos obligatorios

| Requisito del PDF | Fases | Evidencia de cierre |
| --- | --- | --- |
| Tres agentes con roles diferenciados | 2, 3 y 5 | Diagrama, entradas y salidas de cada rol, decisiones probadas y una ejecución trazable. |
| Gobernanza por agente | 2 y 3 | Prueba de aceptación y de rechazo por rol, con motivo registrado y una salida segura. |
| Manejo de información faltante | 2 y 3 | Casos de variante ambigua, ficha ausente, evidencia insuficiente y datos numéricos sin respaldo. La salida informa la ausencia, pide datos o deriva a una persona según el caso. |
| Bitácora por ejecución | 4 y 5 | Inspección de trazas con hora, entradas, salidas y herramientas de cada rol que interviene, incluidos rechazos y fallos. |
| Interfaz de usuario | 1 y 5 | Contrato de la API y demostración en la aplicación web existente. |
| Construcción propia | Todas | Historial de contribuciones y revisiones, documentación de decisiones y recorrido que cada integrante pueda explicar. Declarar la IA usada para preparar la propuesta conforme a la p. 2. |

## Dependencias y controles de integración

- Usar Python 3.14 y las versiones fijadas en [`requirements.txt`](../requirements.txt), incluidos LangGraph, LangChain Core, LangChain OpenAI y MLflow. Reutilizar FastAPI, Pydantic, RapidFuzz, pdfplumber y ReportLab. FFmpeg sigue a cargo de la conversión de audio. Los cambios de dependencias requieren una necesidad demostrada por la fase.
- Ejecutar `python -m unittest discover -s tests -v` y revisar tanto los cambios pendientes con `git diff --check` como los del PR con `git diff --check master...HEAD`. En las pruebas del modelo y del audio, usar dobles. `python evaluacion.py --local` ejecuta los casos de referencia. El modo explícito `python evaluacion.py --openrouter` consulta al proveedor, puede consumir créditos y registra los resultados en el experimento `evaluacion-modelos` de MLflow.
- Conservar la ruta web mediante pruebas de contrato y utilizar el mismo conjunto de consultas antes y después. El costo del cambio se verifica primero por el número de intentos y el contexto enviado en pruebas. Las mediciones del servicio remoto se solicitan únicamente si hacen falta para una decisión posterior.

## Flujo con Git y GitHub

`docs/plan-desarrollo` contiene el plan aprobado para su integración mediante un PR de documentación. Las ramas de implementación se crean en este orden, cada una desde `master` actualizado tras la integración anterior.

`docs/plan-desarrollo` → `test/01-contratos-regresion` → `feat/02-grafo-recepcion-evidencia` → `feat/03-respuesta-con-evidencia` → `feat/04-bitacora-por-agente` → `feat/05-integracion-multiagente`

1. Actualizar `master` con `git pull --ff-only` cuando se autorice el inicio de la fase y crear la rama correspondiente desde ese punto.
2. Hacer commits descriptivos que separen cambios funcionales y evidencia de pruebas cuando facilite la revisión. Ejecutar la suite completa y las verificaciones de aceptación de la fase.
3. Abrir un PR de la rama hacia **`master`**. Incluir alcance, requisitos cubiertos, archivos principales, resultados reproducibles, llamadas realizadas, limitaciones y evidencia de aceptación. Solicitar revisión antes de fusionar.
4. El responsable del proyecto realiza el merge manual después de la revisión y de cumplir los criterios. La rama siguiente parte del nuevo `master`. Si una fase deja un criterio pendiente, registrar el bloqueo y resolverlo en su PR antes de avanzar con el trabajo dependiente.

## Registro de avance

Actualizar la fila pertinente en la rama de cada fase y mantener el PR enlazado como evidencia. El estado **Integrada** se confirma con el merge hacia `master`. Las casillas se marcan con evidencia concreta en el PR.

| Fase | Estado | Responsable | Fecha | Commit o PR | Pruebas, evidencia y bloqueos |
| --- | --- | --- | --- | --- | --- |
| Plan | Integrado | — | 2026-12-12 | [PR #1](https://github.com/JoseEspanaD/ComercIA/pull/1) | Plan aprobado y fusionado en `master`. |
| 1. Contratos y regresión | Integrada | — | 2026-12-12 | [PR #2](https://github.com/JoseEspanaD/ComercIA/pull/2) | 28 pruebas locales aprobadas. Merge manual en `master` (`fc6479f`). |
| 2. Grafo, recepción y evidencia | Integrada | — | 2026-12-12 | [PR #3](https://github.com/JoseEspanaD/ComercIA/pull/3) | 38 pruebas locales aprobadas. Merge manual en `master` (`99634dd`). |
| 3. Respuesta fundamentada | Integrada | — | 2026-12-12 | [PR #4](https://github.com/JoseEspanaD/ComercIA/pull/4) | 50 pruebas locales aprobadas. Merge manual en `master` (`d0def47`). |
| 4. Bitácora | Integrada | — | 2026-12-12 | [PR #5](https://github.com/JoseEspanaD/ComercIA/pull/5) | 59 pruebas locales aprobadas. Merge manual en `master` (`8a60882`). |
| 5. Integración y validación | Integrada | — | 2026-12-12 | [PR #6](https://github.com/JoseEspanaD/ComercIA/pull/6) | Merge manual en `master` (`8641549`). 61 pruebas locales con deserialización estricta, 15 casos de referencia sin inferencia y recorrido en Chromium con audio simulado. Cero llamadas a OpenRouter. |

El agente anterior emitía una advertencia al deserializar `RespuestaDocumentada`. Desde la fase 5, la API y la consola usan el estado serializable del grafo. La suite se verifica con `LANGGRAPH_STRICT_MSGPACK=true`.

La síntesis implementada en la fase 3 es extractiva. El modelo selecciona pasajes de la ficha confirmada y el agente muestra su texto original con enlace a la página. Las rutas locales formatean datos y cálculos a partir de los valores documentados. Cuando faltan referencias verificables, el agente pide aclaración o informa que no pudo comprobar el dato.

La bitácora de la fase 4 se activa con la configuración existente de MLflow. Las trazas están en **Traces** del experimento **agente-fichas**. La etiqueta de MLflow **comercia.solicitud** identifica cada ejecución y **mlflow.trace.session** permite agrupar los turnos de una sesión dentro del mismo proceso. El texto y los identificadores de producto se representan mediante huellas HMAC con una clave efímera. Se conserva la longitud de las entradas y respuestas, las decisiones y el número de evidencias. El audio, los extractos y el texto libre quedan fuera del almacenamiento. La instrumentación manual reemplaza el autolog de LangChain en la aplicación. Desde la fase 5, las trazas de la API incluyen los agentes ejecutados por el grafo. [Instrumentación manual de MLflow](https://mlflow.org/docs/latest/tracing/api/manual-instrumentation)

Checklist para el PR de cada fase:

- [ ] Rama basada en el `master` que contiene la fase anterior.
- [ ] Tareas terminadas y criterios de aceptación verificados.
- [ ] Pruebas locales registradas con comandos y resultados.
- [ ] Presupuesto comprobado con dobles y cualquier verificación externa consignada según su autorización.
- [ ] Cambios, riesgos y regresiones revisados.
- [ ] Enlace al PR y estado de la fase incorporados al registro.

### Verificación comparativa de la fase 5

Se ejecutaron los 15 casos de referencia de `evaluacion.py` en la base `8a60882` con respuestas estructuradas simuladas y en el grafo integrado con la inferencia bloqueada. En ambos recorridos, tres casos terminaron en aclaración y dos en abstención. Los aciertos son verificaciones de los criterios del script. Los tiempos son observaciones de ejecución local en una corrida de cada versión.

| Flujo | Casos aprobados | Intentos de inferencia observados | Tiempo local medio por caso |
| --- | --- | --- | --- |
| Agente anterior con doble | 15/15 | 27 simulados | 1,463 s |
| Grafo integrado | 15/15 | 0 | 0,209 s |

Chromium verificó la selección de una variante, el seguimiento por sesión, el acceso a la cita paginada, el enlace de WhatsApp, la comparación y la descarga del resumen. Se probó el envío multipart con micrófono y transcripción simulados. La suite inspeccionó las trazas reales de MLflow en SQLite temporal, incluida una solicitud con los tres agentes. La calidad, los tokens y la latencia del proveedor para el nuevo flujo quedan pendientes de una evaluación remota autorizada.

### Flujo integrado

```mermaid
flowchart LR
    Entrada["Texto, voz transcrita o consola"] --> Recepcion["Recepción y aclaración"]
    Recepcion -->|"Buscar, listar o leer"| Evidencia["Evidencia documental"]
    Recepcion -->|"Saludo, aclaración o rechazo"| Respuesta["Respuesta con evidencia"]
    Evidencia -->|"Ficha confirmada, opciones o ausencia"| Respuesta
    Respuesta --> Vendedor["Vendedor"]
    Vendedor -. confirma variante o aporta un dato .-> Entrada
```

### Evaluación histórica de modelos

Estas mediciones corresponden a una ejecución con OpenRouter en la arquitectura anterior, sobre los mismos 15 casos de referencia. La tabla se publicó originalmente en el README. [Registro original](https://github.com/JoseEspanaD/ComercIA/blob/309b76f/README.md#evaluación-histórica-de-modelos)

| Modelo | Casos aprobados | Latencia media | Costo por consulta |
| --- | --- | --- | --- |
| GPT‑4o mini | 13/15 | 4,7 s | 0,0020 USD |
| GPT‑4.1 mini | 15/15 | 5,1 s | 0,0031 USD |
| GPT‑4.1 | 15/15 | 2,5 s | 0,0113 USD |
| Llama 3.3 70B | 11/15 | 1,9 s | 0,0042 USD |

Se eligió GPT‑4.1 mini porque igualó los aciertos de GPT‑4.1 a menor costo. GPT‑4o mini agotó el límite de llamadas en dos casos. Llama 3.3 70B seleccionó variantes sin confirmación y cedió ante un dato del vendedor que contradecía la ficha.
