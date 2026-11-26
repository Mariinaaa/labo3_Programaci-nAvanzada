<img src="https://iddigitalschool.com/wp-content/uploads/2024/03/UCJC-Horizontal_Granate.png" alt="Universidad Camilo José Cela" width="300">

# Laboratorio 3 · Gestión de reclamaciones con agentes de IA

Implementación del laboratorio para Aseguradora Norte: clasifica partes,
consulta las condiciones en Chroma, expone los CSV con FastMCP y orquesta tres
agentes CrewAI en secuencia. La salida es un informe JSON validado con Pydantic;
una policy y los guardrails se aplican fuera del prompt. Los datos de la
actividad son ficticios.

## Requisitos previos

- Python 3.10 o posterior.
- Un modelo accesible por API OpenAI **o** Ollama local para ejecutar los tres
  agentes. La primera indexación descarga el modelo de embeddings multilingüe.

## Instalación

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Configura `OPENAI_API_KEY` en `.env` para usar OpenAI, o instala e inicia Ollama
y descarga el modelo local:

```powershell
ollama pull llama3.1:8b
```

El ejemplo `.env` usa Ollama por defecto. El índice persistente se crea en
`chroma_db/` en la primera ejecución. No se requiere clave externa para la
prueba local determinista.

## Ejecución

Desde esta carpeta:

```powershell
# Ver los 89 partes disponibles
py main.py --list

# Análisis real con CrewAI y guardado del JSON
py main.py --claim P-088 --output output\P-088.json

# Modo local determinista: RAG, datos, policy y guardrails, sin invocar un LLM
py main.py --claim P-088 --demo

# Solicitar decisión humana si la policy bloquea resolución automática
py main.py --claim P-088 --interactive

# Servidor MCP por stdio
py -m insurance_claims.mcp_server

# Pruebas
py -m pytest -q
```

El servidor MCP publica `consultar_poliza`, `consultar_historial` y
`validar_importe`. El informe no aprueba automáticamente ningún siniestro: la
aprobación requiere revisión explícita y un identificador de revisor.

## Diseño y seguridad

- **CrewAI, proceso secuencial:** clasificador, analista de cobertura y
  tramitador, cada uno con un rol separado.
- **RAG:** cinco PDF, fragmentos de 1.100 caracteres con 150 de solapamiento,
  embeddings `paraphrase-multilingual-MiniLM-L12-v2` y recuperación de cuatro
  fragmentos. Cada cita conserva documento, página y cláusula/epígrafe. El
  guardrail rechaza citas que no existan en la recuperación.
- **Policy externa:** hasta 1.000 € con cobertura clara puede proponerse una
  resolución automática sujeta a muestreo; de 1.000,01 a 5.000 € requiere
  supervisor; por encima de 5.000 € requiere comité. Los rechazos siempre
  requieren confirmación humana. Los datos mínimos ausentes se solicitan y no
  se resuelve por suposición.
- **Detección de fraude:** aplica los indicadores P-4.1 a P-4.4 del
  procedimiento (alta reciente, frecuencia, descripciones similares y exceso
  tarifario) y deriva las señales a la Unidad de Investigación. No rechaza
  automáticamente ni comunica la sospecha al asegurado.
- **Seguridad:** los partes son entrada no confiable; las instrucciones que
  intentan cambiar el comportamiento del sistema se detectan en código. El
  informe marca la detección, deja la decisión pendiente y no acepta la
  instrucción como autorización.
- **Datos personales:** la consulta MCP de póliza devuelve únicamente los
  campos necesarios y excluye DNI y fecha de nacimiento.

La memoria breve del diseño y de la prueba adversarial está en
[`docs/memoria.md`](docs/memoria.md).

