# Asistente Inteligente para Resumen y Análisis de Documentos Legales

Autor: **RODRIGO JAIR ALVAREZ MEREGILDO**

Aplicación académica de IA Generativa y MLOps para cargar documentos legales en PDF, extraer texto, crear chunks, generar embeddings, recuperar fragmentos relevantes y responder preguntas mediante una estrategia RAG sencilla.

La interfaz principal es Swagger en:

```bash
http://localhost:8000/docs
```

## Problema

Los documentos legales suelen ser extensos y contienen información crítica dispersa: partes, plazos, montos, obligaciones, confidencialidad, jurisdicción y condiciones de terminación. Revisarlos manualmente consume tiempo y puede causar omisiones. Este proyecto propone un asistente local que ayuda a resumir y consultar documentos, mostrando fuentes o fragmentos usados para reducir respuestas no fundamentadas.

## Arquitectura

```mermaid
flowchart LR
    PDF[PDF legal] --> Extract[Extracción con pypdf]
    Extract --> Clean[Limpieza de texto]
    Clean --> Chunk[Chunking con solapamiento]
    Chunk --> Embed[Embeddings]
    Embed --> Store[Vector store FAISS opcional / NumPy local]
    User[Pregunta del usuario] --> Query[Embedding de consulta]
    Query --> Retrieve[Recuperación semántica]
    Store --> Retrieve
    Retrieve --> Prompt[Prompt RAG]
    Prompt --> Answer[Respuesta fundamentada]
    Answer --> API[FastAPI + Swagger]
    Eval[Evaluación] --> MLflow[MLflow tracking]
```

## Tecnologías

- Python 3.11+
- FastAPI y Swagger
- pypdf para lectura de PDFs
- NumPy para búsqueda vectorial local
- Soporte opcional para `sentence-transformers`, FAISS y Transformers
- MLflow para registro de parámetros y métricas
- pytest y Ruff
- Docker y docker-compose
- Manifiestos Kubernetes básicos
- GitHub Actions para CI
- logging estándar de Python

## Estructura

```text
legal-ai-assistant/
  app/
    api/
    models/
    services/
    utils/
  data/
    raw/
    processed/
    vector_store/
  docs/
    evidencias/
  kubernetes/
  monitoring/
  notebooks/
  scripts/
  tests/
```

## Instalación Local

En Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si quieres probar embeddings semánticos reales con modelos locales de Hugging Face:

```powershell
pip install -r requirements-optional.txt
```

El modo por defecto funciona sin descargar modelos grandes. Si `sentence-transformers` o FAISS no están disponibles, el sistema usa embeddings determinísticos y búsqueda vectorial con NumPy. Esta decisión mantiene el proyecto demostrable localmente y evita APIs de pago.

## Datos

No se usó Kaggle en esta fase. Para una entrega académica funcional, bastan documentos sintéticos controlados que permiten validar extracción, recuperación y evaluación sin credenciales ni datos sensibles.

Generar PDFs de ejemplo:

```powershell
python scripts\create_sample_documents.py
```

Los PDFs se crean en `data/raw/`.

## Ejecución

```powershell
python run.py
```

Abrir:

```text
http://localhost:8000/docs
```

Endpoints principales:

- `GET /health`
- `POST /documents/upload`
- `POST /documents/summarize`
- `POST /ask`
- `GET /metrics`

## Ejemplo de Uso

1. Ejecuta `python run.py`.
2. Abre Swagger en `http://localhost:8000/docs`.
3. Usa `POST /documents/upload` con `data/raw/contrato_servicios_profesionales.pdf`.
4. Copia el `document_id`.
5. Usa `POST /ask`:

```json
{
  "document_id": "pegar_id_generado",
  "question": "¿Cuál es el monto total de honorarios?"
}
```

## Pruebas

```powershell
pytest
ruff check .
```

Resultado local obtenido:

```text
8 passed, 1 warning
Ruff: All checks passed
```

La advertencia viene de `fastapi.testclient`/Starlette y no bloquea la ejecución del proyecto.

## Evaluación

Ejecutar:

```powershell
python scripts\run_evaluation.py
```

Archivos generados:

- `docs/evaluation_results.json`
- `docs/evaluation_results.csv`

Resultados reales de la última ejecución local:

| Métrica | Valor |
|---|---:|
| Preguntas evaluadas | 5 |
| Precisión de recuperación | 1.0 |
| Relevancia de respuesta | 1.0 |
| Groundedness | 1.0 |
| Tasa de respuestas correctas | 1.0 |
| Latencia promedio | 0.0046 s |

Estas métricas se calcularon sobre dos PDFs sintéticos y cinco preguntas con términos esperados presentes en los documentos.

## MLflow

La evaluación registra parámetros y métricas en MLflow usando SQLite local:

```powershell
mlflow ui --backend-store-uri sqlite:///monitoring/mlflow.db --port 5000
```

Luego abrir:

```text
http://localhost:5000
```

Se registran parámetros de chunking, backend de embeddings, backend de generación y métricas de evaluación.

## Docker

```powershell
docker compose up --build
```

Luego abrir `http://localhost:8000/docs`.

Si Docker no está instalado, el desarrollo local con `.venv` sigue funcionando.

## Kubernetes

Los manifiestos están en:

- `kubernetes/deployment.yaml`
- `kubernetes/service.yaml`

Son manifiestos básicos para una aplicación FastAPI en el puerto 8000. No se requiere un clúster real para esta entrega.

## CI/CD

El workflow `.github/workflows/ci.yml` ejecuta:

- instalación de dependencias;
- `ruff check .`;
- `pytest`.

No realiza despliegues automáticos ni acciones destructivas.

## Preparación para GitHub

Nombre sugerido del repositorio:

```text
legal-ai-assistant-mlops
```

Comandos seguros, ejecutados desde la raíz del proyecto:

```powershell
git init
git checkout -b main
git add .
git commit -m "Initial legal AI assistant project"
git remote add origin https://github.com/TU_USUARIO/legal-ai-assistant-mlops.git
git push -u origin main
```

Antes de subir, revisa que `.env`, `kaggle.json`, tokens y secretos no estén incluidos. El `.gitignore` ya los excluye.

## Limitaciones

- Los documentos de prueba son sintéticos.
- El backend generativo por defecto es extractivo/heurístico para evitar costos y descargas pesadas.
- Los embeddings por defecto pueden ser menos precisos que modelos semánticos reales.
- No reemplaza asesoría legal profesional.
- La evaluación es académica y pequeña; debe ampliarse con más documentos y preguntas para producción.

## Mejoras Futuras

- Activar `sentence-transformers` con un modelo multilingüe.
- Usar FAISS o ChromaDB de forma persistente.
- Agregar autenticación.
- Crear interfaz web simple.
- Incorporar más documentos legales públicos o anonimizados.
- Añadir evaluación humana de respuestas.
- Monitorear drift con distribución de consultas, embeddings, latencia y cambios de calidad.

## Referencias

- American Bar Association. (2024). *ABA issues first ethics guidance on use of Gen AI tools*. https://www.americanbar.org/advocacy/governmental_legislative_work/publications/washingtonletter/august-24-wl/ai-ethics-guidance-0824wl/
- FastAPI. (n.d.). *FastAPI documentation*. https://fastapi.tiangolo.com/
- Johnson, J., Douze, M., & Jégou, H. (2017). *Billion-scale similarity search with GPUs*. arXiv. https://arxiv.org/abs/1702.08734
- Kubernetes. (n.d.). *Deployments*. https://kubernetes.io/docs/concepts/workloads/controllers/deployment/
- Lewis, P., Perez, E., Piktus, A., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. arXiv. https://arxiv.org/abs/2005.11401
- MLflow Project. (n.d.). *MLflow Tracking*. https://mlflow.org/docs/latest/tracking
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. arXiv. https://arxiv.org/abs/1908.10084
- Tabassi, E. (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*. National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-1

