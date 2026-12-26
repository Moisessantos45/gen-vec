# Motor de Match Inteligente y Embeddings Locales (`gen-vec`)

Microservicio interno de generación de embeddings y arquitectura de recomendación semántica para el sistema de bolsa de trabajo **Orrbi** (estudiantes, egresados y externos). Diseñado para ejecutarse **100% en local (`127.0.0.1`)** sobre hardware con recursos de CPU limitados (**16 GB RAM + Intel Pentium**), sin depender de APIs externas de IA ni exponerse a internet.

### Repositorios del proyecto
* **Frontend:** [orrbi-frontend](https://github.com/Moisessantos45/orrbi-frontend)
* **Backend (Go):** [orrbi-backend](https://github.com/Moisessantos45/orrbi-backend)
* **Embeddings (Python):** `gen-vec` *(este repositorio)*

---

## 1. Decisiones de Arquitectura

### ¿Por qué un microservicio en Python y no embeddings nativos en Go?
Aunque el backend principal está escrito en **Go**, la generación de embeddings se delegó a un microservicio mínimo en **Python (`FastAPI` + `fastembed`)**:
* **Rendimiento idéntico en inferencia:** El 99% del cómputo ocurre en C++ (ONNX Runtime). Hacerlo en Go no ofrece ventaja de velocidad.
* **Cero fricción con CGO y tokenizadores:** En Go, correr modelos de HuggingFace obliga a mantener bindings de C/Rust (`CGO_ENABLED=1`, `libonnxruntime.so`) y tokenizadores manuales. En Python el pipeline está resuelto y probado.
* **Sin PyTorch pesado:** Se usa `fastembed` (respaldado por **ONNX Runtime**) en lugar de `sentence-transformers` con PyTorch completo, reduciendo el consumo de memoria de >2 GB a ~400–600 MB y evitando problemas de compatibilidad en CPUs sin instrucciones AVX2.
* **Desacoplamiento:** Go conserva toda la lógica de negocio, la cola de procesamiento y la aritmética vectorial; Python solo expone un endpoint interno `POST /embed` sobre loopback (`127.0.0.1`).

### ¿Por qué el modelo `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`?
Se evaluaron alternativas como `intfloat/multilingual-e5-small` (no soportado nativamente en `fastembed`) y `multilingual-e5-large` (demasiado pesado para un Intel Pentium). Se eligió **MiniLM-L12-v2** por:
* **Soporte multilingüe real:** Maneja perfiles y vacantes que mezclan español con terminología técnica en inglés (ej. *"Desarrollador Backend"*, *"microservices"*, *"PostgreSQL"*).
* **384 dimensiones:** Equilibrio óptimo entre precisión semántica y tamaño en disco/RAM dentro de PostgreSQL (`pgvector`), permitiendo índices `HNSW` rápidos.
* **Velocidad en CPU:** Inferencia en ~80–200 ms por texto en un procesador de gama de entrada.
* **Simplicidad de entrada:** No requiere prefijos especiales (`query:` / `passage:`) como la familia E5.
* **Carga 100% offline:** El modelo se carga desde disco (`models/paraphrase-multilingual-MiniLM-L12-v2`) con `local_files_only=True`, sin tráfico de red hacia HuggingFace al arrancar.

> **Consideración de ventana de tokens:** Este modelo trunca automáticamente alrededor de los 128–256 tokens (~100–180 palabras). Al construir el texto en Go se prioriza el orden: **Perfil/Carrera → Habilidades → Últimas 2–3 experiencias → Resumen**.

---

## 2. Cómo funciona el Match (3 Capas)

El motor evita depender de formularios subjetivos ("trabajo en equipo", "liderazgo") y combina filtros exactos con comportamiento dinámico:

1. **Capa 1 — Filtros duros (SQL):** Descarte inmediato por elegibilidad (`for_students`, `for_graduates`, `for_externals`), modalidad, salario esperado y nivel mínimo de idioma (comparado mediante `level_rank` numérico, no texto).
2. **Capa 2 — Similitud semántica y Skills:**
   * Similitud del coseno en PostgreSQL (`pgvector` con índice `HNSW`) entre el vector de la vacante y el vector del candidato.
   * Ponderación de habilidades normalizadas (`job_offer_skills` vs `user_skills`), diferenciando requisitos *Must-have* (`is_mandatory = true`) de *Nice-to-have*.
3. **Capa 3 — Señales implícitas (Efecto Instagram / Tinder):**
   * Cada interacción (`view`, `save`, `apply`, `dismiss`) se registra en `job_interactions`.
   * El vector de interés (`interest_vector`) del candidato se actualiza **directamente en Go** mediante aritmética vectorial con normalización L2, sin volver a llamar a Python:

   $$V_{\text{nuevo}} = \text{normalizar}\Big((1 - \alpha) \cdot V_{\text{usuario}} + \alpha \cdot V_{\text{vacante}}\Big)$$

---

## 3. Optimizaciones para Servidor Local (Intel Pentium)

* **Concurrencia = 1:** El backend en Go usa un *worker* asíncrono único para encolar peticiones al microservicio de embeddings; los endpoints HTTP nunca bloquean esperando la inferencia.
* **Proceso único con PM2:** Se ejecuta en modo `fork` con `instances: 1` (sin `--reload` en producción y con `max_memory_restart: "2G"`) para evitar duplicar el modelo en RAM y dejar CPU libre para Go y PostgreSQL.
* **Aislamiento de red sin Nginx:** El servicio escucha exclusivamente en `127.0.0.1:8003`, bloqueando cualquier acceso externo desde la red sin necesidad de configurar un proxy inverso.
* **Caché por Hash (`content_hash`):** Antes de vectorizar, Go calcula un `SHA-256` del texto profesional. Si el usuario edita datos administrativos (teléfono, foto, dirección), el hash no cambia y se omite la inferencia.
* **Separación de tablas (MVCC):** Los vectores viven en tablas 1:1 dedicadas (`candidate_matches` y `job_offer_vectors`) para que los `UPDATE` frecuentes de `interest_vector` no reescriban las filas pesadas de `candidate_profiles` o `job_offers`.

---

## 4. Estructura del Microservicio

```text
gen-vec/
├── main.py                                         # API FastAPI + carga única del modelo en RAM (solo 127.0.0.1)
├── ecosystem.config.js                             # Configuración de PM2 (127.0.0.1:8003, fork, 1 instancia)
├── pyproject.toml                                  # Dependencias gestionadas con uv (Python >= 3.13)
├── uv.lock                                         # Lockfile reproducible
├── .python-version                                 # Versión fija de Python (3.13)
├── models/
│   └── paraphrase-multilingual-MiniLM-L12-v2/      # Archivos locales del modelo ONNX (ignorado en git)
└── README.md
```

---

## 5. Instalación y Despliegue Local con PM2

### Requisitos
* Python `>= 3.13`
* [`uv`](https://docs.astral.sh/uv/) para gestionar el entorno virtual `.venv`
* `pm2` instalado globalmente en el servidor
* Archivos del modelo ubicados en `models/paraphrase-multilingual-MiniLM-L12-v2/`

### 1. Instalar dependencias

```bash
uv sync
```

### 2. Iniciar el servicio con PM2

```bash
pm2 start ecosystem.config.js
pm2 save
```

Para comprobar estado y logs:

```bash
pm2 status
pm2 logs gen-vec
```

### 3. Verificar que solo escuche en local

```bash
ss -tlnp | grep 8003
```

Salida esperada (`127.0.0.1:8003`, nunca `0.0.0.0`):

```text
LISTEN 0      2048       127.0.0.1:8003       0.0.0.0:*    users:(("python",pid=...,fd=...))
```

*(Si necesitas ejecutarlo manualmente sin PM2 para pruebas: `PORT=8003 .venv/bin/python main.py`.)*

---

## 6. Uso del Endpoint

### `POST /embed`

Genera un vector de **384 dimensiones** para el texto recibido. Solo accesible desde la misma máquina en `http://127.0.0.1:8003/embed`.

**Ejemplo con `curl`:**

```bash
curl -X POST http://127.0.0.1:8003/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "Desarrollador Backend Go PostgreSQL microservices"}'
```

**Respuesta:**

```json
{
  "embedding": [0.0123, -0.0456, "... (384 valores float)"]
}
```
