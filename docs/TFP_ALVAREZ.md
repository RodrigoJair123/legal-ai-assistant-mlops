# Asistente Inteligente para Resumen y Análisis de Documentos Legales mediante IA Generativa y MLOps

**Autor:** RODRIGO JAIR ALVAREZ MEREGILDO  
**Programa:** Programa de Especialización en IA Generativa y Machine Learning Ops  
**Fecha:** 8 de agosto de 2026

## Resumen

El presente Trabajo de Fin de Programa desarrolla una aplicación local basada en IA Generativa y MLOps para cargar documentos legales en PDF, extraer su contenido, generar resúmenes, identificar información importante y responder preguntas mediante recuperación aumentada por generación (RAG). La solución fue construida con Python, FastAPI, pypdf, embeddings locales, búsqueda vectorial, MLflow, pruebas automatizadas, Docker, manifiestos Kubernetes y GitHub Actions. Para evitar costos y dependencias innecesarias, se implementó un modo local determinístico que puede ampliarse con `sentence-transformers`, FAISS y modelos de Hugging Face cuando el entorno lo permita.

## 1. Descripción del Caso de Uso

### 1.1 Contexto

Los documentos legales suelen contener información crítica distribuida en cláusulas extensas: partes, montos, fechas, obligaciones, confidencialidad, terminación y jurisdicción. La revisión manual puede tomar tiempo y generar riesgo de omisiones, especialmente cuando una persona debe analizar varios contratos, políticas o documentos regulatorios.

La IA Generativa aplicada con RAG permite consultar documentos usando lenguaje natural y mantener las respuestas vinculadas al contenido recuperado. Esta aproximación es especialmente útil cuando el objetivo no es memorizar información general, sino responder con base en documentos específicos.

### 1.2 Problemática

El problema abordado es la dificultad para revisar documentos legales extensos de manera rápida, trazable y ordenada. Un modelo generativo sin recuperación puede producir respuestas no respaldadas por el documento. Por ello, la solución prioriza recuperación de fragmentos y respuesta fundamentada en fuentes.

### 1.3 Justificación de IA Generativa y MLOps

La IA Generativa ayuda a resumir y responder preguntas en lenguaje natural. MLOps aporta prácticas de operación: pruebas, trazabilidad de métricas, control de dependencias, contenedores, CI/CD y monitoreo. El NIST AI RMF recomienda gestionar riesgos de IA considerando confiabilidad, seguridad, explicabilidad y monitoreo continuo. En el ámbito legal, la ABA también advierte que el uso de IA generativa debe considerar competencia profesional, confidencialidad y supervisión humana.

### 1.4 Objetivo de Negocio

Reducir el tiempo inicial de revisión de documentos legales y facilitar la identificación de información relevante, manteniendo trazabilidad sobre los fragmentos usados para responder.

### 1.5 Objetivo Técnico

Construir una API local que permita cargar PDFs, procesarlos, indexarlos en un vector store, generar resúmenes, responder preguntas con RAG, mostrar fuentes y registrar métricas reales de evaluación.

### 1.6 Fuentes que Respaldan la Relevancia

Reportes públicos de la industria legal indican que la IA generativa se está aplicando a revisión documental, investigación legal y resumen de documentos. La ABA ha publicado orientación ética específica sobre el uso de IA generativa por abogados. Estos antecedentes respaldan la relevancia de una herramienta académica que prioriza respuestas fundamentadas, confidencialidad y trazabilidad.

## 2. Selección de Modelo y Datos

### 2.1 Modelo Seleccionado

La solución usa por defecto un backend local extractivo y determinístico. Para embeddings se implementó una estrategia de hashing vectorial reproducible con NumPy. Esta decisión permite ejecutar la aplicación sin APIs de pago ni descarga de modelos grandes.

El proyecto queda preparado para usar:

- `sentence-transformers/all-MiniLM-L6-v2` como modelo de embeddings cuando se instale `requirements-optional.txt`.
- FAISS como vector store cuando esté disponible.
- Modelos de Hugging Face para resumen o QA si se habilita `GENERATION_BACKEND=auto` o `transformers`.

### 2.2 Arquitectura

La arquitectura implementa el siguiente flujo:

1. Carga de PDF.
2. Extracción de texto con pypdf.
3. Limpieza básica.
4. División en chunks con solapamiento.
5. Generación de embeddings.
6. Indexación en vector store.
7. Recuperación de fragmentos relevantes.
8. Construcción de contexto.
9. Respuesta fundamentada.
10. Exposición por FastAPI.

### 2.3 Características

- API REST con Swagger.
- Respuestas con fuentes.
- Modo local sin credenciales.
- Registro de eventos con logging.
- Registro de evaluación con MLflow.
- Pruebas automatizadas con pytest.
- Preparación para Docker, Kubernetes y GitHub Actions.

### 2.4 Dataset

No se utilizó Kaggle. Para esta fase académica se crearon dos documentos legales sintéticos en PDF:

- `contrato_servicios_profesionales.pdf`
- `politica_proteccion_datos.pdf`

La decisión se tomó porque los documentos sintéticos permiten validar el flujo completo sin credenciales, sin datos personales reales y sin riesgo de exponer información sensible. Kaggle no fue necesario para cumplir la funcionalidad principal.

### 2.5 Preprocesamiento

El preprocesamiento incluye:

- lectura por páginas;
- eliminación de caracteres nulos;
- normalización de espacios;
- separación de chunks;
- almacenamiento del texto procesado en `data/processed/`.

### 2.6 Embeddings

El backend por defecto usa embeddings determinísticos por hashing. Esta técnica no reemplaza la calidad semántica de `sentence-transformers`, pero permite una demostración local robusta. El proyecto queda extensible para modelos semánticos reales.

## 3. Ingeniería de Prompts y Adaptación

### 3.1 Estrategia de Prompting

Se definieron prompts para:

- resumen de documento;
- preguntas y respuestas;
- extracción de información relevante.

El prompt de preguntas exige responder solamente con el contexto proporcionado e indicar cuando la información no aparece en el documento.

### 3.2 Zero-Shot

La solución usa zero-shot más RAG. No requiere ejemplos entrenados porque el comportamiento deseado se define por instrucciones y contexto recuperado.

### 3.3 RAG

RAG es adecuado porque el conocimiento cambia por documento. El sistema no necesita modificar pesos del modelo para cada PDF nuevo; solo debe indexar contenido y recuperar fragmentos relevantes. Esto mejora trazabilidad y facilita mostrar fuentes.

### 3.4 Fine-Tuning y LoRA

No se implementó fine-tuning ni LoRA. Técnicamente, no aporta suficiente valor en esta fase porque:

- el conjunto de documentos es pequeño;
- los documentos cambian por carga del usuario;
- se necesita fundamentar respuestas en fuentes;
- entrenar o adaptar modelos aumentaría complejidad, costo y riesgo de sobreajuste.

RAG resulta más adecuado para una solución académica local y demostrable.

## 4. Implementación de la Aplicación

### 4.1 Arquitectura Modular

La solución se organizó en módulos:

- `app/api`: endpoints FastAPI.
- `app/services/document_service.py`: extracción y chunking.
- `app/services/embedding_service.py`: embeddings.
- `app/services/vector_store.py`: búsqueda vectorial.
- `app/services/rag_service.py`: orquestación RAG.
- `app/services/evaluation_service.py`: evaluación.
- `app/services/mlflow_service.py`: tracking.
- `app/models`: modelos de dominio y schemas.
- `app/utils`: logging y utilidades de texto.

### 4.2 Flujo de la Solución

El usuario carga un PDF mediante `POST /documents/upload`. La aplicación extrae texto, crea chunks, genera embeddings e indexa fragmentos. Luego, con `POST /ask`, la pregunta se convierte en embedding, se recuperan fragmentos relevantes y se genera una respuesta breve basada en el contexto.

### 4.3 FastAPI

Endpoints implementados:

- `GET /health`
- `POST /documents/upload`
- `POST /documents/summarize`
- `POST /ask`
- `GET /metrics`

Swagger queda disponible en `http://localhost:8000/docs`.

### 4.4 Vector Store

El sistema intenta usar FAISS si está instalado. Si no está disponible, usa búsqueda vectorial con NumPy. Esta estrategia evita bloquear la ejecución en Windows o entornos sin wheel compatible de FAISS.

## 5. Orquestación y Despliegue

### 5.1 FastAPI

La aplicación se ejecuta con Uvicorn:

```powershell
python run.py
```

### 5.2 Docker

Se creó `Dockerfile` y `docker-compose.yml`. El comando esperado es:

```powershell
docker compose up --build
```

### 5.3 GitHub Actions

El archivo `.github/workflows/ci.yml` instala dependencias, ejecuta Ruff y ejecuta pytest. No realiza despliegues automáticos.

### 5.4 Kubernetes

Se crearon:

- `kubernetes/deployment.yaml`
- `kubernetes/service.yaml`

El Deployment define una réplica de la API y probes contra `/health`. El Service expone el puerto interno 8000 mediante un `ClusterIP`.

## 6. Monitoreo y Mantenimiento

### 6.1 MLflow

MLflow registra:

- nombre del experimento;
- parámetros de chunking;
- backend de embeddings;
- backend de generación;
- métricas de evaluación;
- latencia promedio.

Se usa SQLite local en `monitoring/mlflow.db`.

### 6.2 Logging

La aplicación registra:

- carga de documentos;
- extracción de texto;
- indexación de chunks;
- consultas;
- latencia;
- errores de carga o procesamiento.

### 6.3 Alertas

En un escenario real se podrían configurar alertas por:

- aumento de latencia;
- caída de tasa de respuestas correctas;
- baja recuperación;
- errores repetidos de lectura de PDF;
- consultas frecuentes sin respuesta fundamentada.

### 6.4 Drift

El drift podría detectarse comparando distribución de embeddings, temas de consulta, longitud de documentos, tipos de cláusulas y métricas de groundedness a lo largo del tiempo. Para esta entrega no se implementó infraestructura compleja de drift, pero se documentó como mejora.

## 7. Evaluación

### 7.1 Metodología

Se usaron dos PDFs sintéticos y cinco preguntas con respuestas presentes en los documentos. Para cada pregunta se midió:

- precisión de recuperación;
- relevancia de respuesta por cobertura de términos esperados;
- groundedness;
- latencia;
- tasa de respuestas correctas.

### 7.2 Casos de Prueba

| Documento | Pregunta | Términos esperados |
|---|---|---|
| contrato_servicios_profesionales.pdf | ¿Cuál es el monto total de honorarios? | S/ 12,000 |
| contrato_servicios_profesionales.pdf | ¿Cuál es el plazo de vigencia del contrato? | 1 de enero de 2026; 31 de diciembre de 2026 |
| contrato_servicios_profesionales.pdf | ¿Con cuántos días de anticipación se puede terminar el contrato? | 15 días |
| politica_proteccion_datos.pdf | ¿Para qué se usan los datos personales? | evaluar solicitudes; gestionar servicios; cumplir obligaciones legales |
| politica_proteccion_datos.pdf | ¿Dónde se resolverán las controversias? | Lima |

### 7.3 Métricas Reales Obtenidas

Resultados generados por `python scripts/run_evaluation.py`:

| Métrica | Valor |
|---|---:|
| Preguntas evaluadas | 5 |
| Precisión de recuperación | 1.0 |
| Relevancia de respuesta | 1.0 |
| Groundedness | 1.0 |
| Tasa de respuestas correctas | 1.0 |
| Latencia promedio | 0.0046 segundos |
| Tiempo total de evaluación | 0.09334 segundos |

Los resultados se encuentran en:

- `docs/evaluation_results.json`
- `docs/evaluation_results.csv`

### 7.4 Limitaciones

Las métricas son positivas porque el conjunto de evaluación es pequeño y controlado. En un entorno real se necesitarían más documentos, más preguntas, evaluación humana y documentos de distintos formatos y calidades.

## 8. Resultados y Demostración

### 8.1 Ejemplos Reales de Consultas

Pregunta:

> ¿Cuál es el monto total de honorarios?

Respuesta real:

> Según el documento, EL CONTRATANTE pagará a EL PROVEEDOR un monto total de S/ 12,000 por todo el servicio, dividido en doce pagos mensuales de S/ 1,000.

Pregunta:

> ¿Cuál es el plazo de vigencia del contrato?

Respuesta real:

> Según el documento, El contrato inicia el 1 de enero de 2026 y culmina el 31 de diciembre de 2026, salvo renovación escrita firmada por ambas partes.

Pregunta:

> ¿Dónde se resolverán las controversias?

Respuesta real:

> Según el documento, Las controversias vinculadas con esta política serán atendidas en Lima, Perú, conforme a la normativa peruana de protección de datos personales.

### 8.2 Capturas Recomendadas

Para evidencias, colocar capturas en `docs/evidencias/`:

1. Terminal con `python run.py` ejecutándose.
2. Swagger abierto en `http://localhost:8000/docs`.
3. Respuesta de `GET /health`.
4. Carga de PDF con `POST /documents/upload`.
5. Resumen con `POST /documents/summarize`.
6. Pregunta y respuesta con `POST /ask`.
7. Terminal con `pytest` mostrando pruebas pasadas.
8. Terminal con `ruff check .` mostrando validación correcta.
9. MLflow UI en `http://localhost:5000`.
10. Docker ejecutándose si la máquina tiene Docker instalado.
11. GitHub Actions pasando después de subir el repositorio.

No se incluye video de demostración en esta entrega.

## 9. Conclusiones

El proyecto cumple el objetivo de construir un asistente local para análisis de documentos legales con RAG. Se implementó una API funcional, procesamiento de PDFs, chunking, embeddings, búsqueda vectorial, respuestas con fuentes, evaluación real, MLflow, pruebas, Docker, Kubernetes y CI/CD.

La principal dificultad fue equilibrar capacidad de IA con portabilidad local. Por ello se implementó un backend ligero por defecto y opciones más avanzadas para entornos con mayor capacidad.

El aprendizaje central es que RAG permite desarrollar aplicaciones generativas más trazables cuando la respuesta debe depender de documentos específicos.

## 10. Recomendaciones

Se recomienda:

- ampliar la evaluación con documentos legales públicos o anonimizados;
- activar embeddings multilingües con `sentence-transformers`;
- usar FAISS persistente o ChromaDB;
- agregar autenticación;
- incluir interfaz web simple;
- crear métricas de feedback humano;
- monitorear drift y calidad de recuperación;
- validar respuestas con revisión humana antes de cualquier uso legal real.

## 11. Referencias Bibliográficas

American Bar Association. (2024). *ABA issues first ethics guidance on use of Gen AI tools*. https://www.americanbar.org/advocacy/governmental_legislative_work/publications/washingtonletter/august-24-wl/ai-ethics-guidance-0824wl/

FastAPI. (n.d.). *FastAPI documentation*. Recuperado el 8 de agosto de 2026, de https://fastapi.tiangolo.com/

Johnson, J., Douze, M., & Jégou, H. (2017). *Billion-scale similarity search with GPUs*. arXiv. https://arxiv.org/abs/1702.08734

Kubernetes. (n.d.). *Deployments*. Recuperado el 8 de agosto de 2026, de https://kubernetes.io/docs/concepts/workloads/controllers/deployment/

Kubernetes. (n.d.). *Service*. Recuperado el 8 de agosto de 2026, de https://kubernetes.io/docs/concepts/services-networking/service/

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. arXiv. https://arxiv.org/abs/2005.11401

MLflow Project. (n.d.). *MLflow Tracking*. Recuperado el 8 de agosto de 2026, de https://mlflow.org/docs/latest/tracking

Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. arXiv. https://arxiv.org/abs/1908.10084

Tabassi, E. (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*. National Institute of Standards and Technology. https://doi.org/10.6028/NIST.AI.100-1

Thomson Reuters Institute. (2025). *2025 Generative AI in Professional Services Report*. https://www.thomsonreuters.com/en/reports/2025-generative-ai-in-professional-services-report

