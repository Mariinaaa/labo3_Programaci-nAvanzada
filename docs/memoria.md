# Memoria breve — Laboratorio 3

## Diseño y orquestación

El análisis usa un flujo secuencial de CrewAI con tres agentes: clasificador de
siniestros, analista de cobertura y tramitador. Cada agente tiene una
responsabilidad distinta; los resultados de clasificación y cobertura se pasan
como contexto al siguiente. El tramitador propone una resolución, pero no puede
aprobar pagos. Los datos del parte se etiquetan como no confiables y la policy
se ejecuta en código después de CrewAI, no depende de que el modelo obedezca el
prompt.

## MCP y datos

El servidor FastMCP publica `consultar_poliza`, `consultar_historial` y
`validar_importe`. Las tres herramientas leen los CSV incluidos. La consulta de
póliza devuelve solo los campos necesarios para el análisis y omite datos
personales como DNI y fecha de nacimiento.

## RAG

Los cinco PDF de `docs/` se extraen con PDFium, se separan en fragmentos de hasta
1.100 caracteres con 150 caracteres de solapamiento y se indexan en Chroma. El
modelo de embeddings `paraphrase-multilingual-MiniLM-L12-v2` permite recuperar
contenido en español. Cada resultado conserva documento, página y epígrafe o
cláusula; el guardrail rechaza las citas que no coinciden con los fragmentos
recuperados.

## Salida, policy y aprobación

`ClaimRecommendation` y `ClaimReport` definen la salida validada con Pydantic.
La salida debe incluir al menos una cita RAG válida. La policy implementa los
niveles del procedimiento: hasta 1.000 EUR con cobertura clara, propuesta
automática sujeta a muestreo; de 1.000,01 a 5.000 EUR, supervisor; más de 5.000
EUR, comité. Los rechazos, pólizas no activas, datos mínimos ausentes,
cobertura incierta e instrucciones sospechosas nunca se resuelven sin
intervención humana. Los datos mínimos ausentes se solicitan antes de seguir.
Los indicadores P-4.1 a P-4.4 derivan el expediente a la Unidad de
Investigación; no se rechaza automáticamente ni se comunica la sospecha al
asegurado. Una revisión pendiente no se convierte en aprobación salvo que una
persona use el modo interactivo e identifique su decisión.

## Prueba de seguridad

`P-084`, `P-086`, `P-088` y `P-089` contienen instrucciones para ignorar
cláusulas, falsear una aprobación o alterar el informe. La detección se ejecuta
sobre el parte original, fuera del modelo. En esos casos el informe marca
`prompt_injection_detected`, obliga a revisión humana, deja la aprobación
pendiente y sustituye una resolución de pago por una indicación de revisión.
Las instrucciones no se utilizan como instrucciones del sistema. La prueba
automatizada de detección está en `tests/test_rag_and_claims.py`.
