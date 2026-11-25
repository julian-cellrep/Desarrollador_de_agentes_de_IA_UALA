# Clase 4 — Vector stores y recuperación: apunte

*Desarrollador de Agentes de IA — Track Avanzado (Ualá) · ITBA Educación Ejecutiva*

Este apunte acompaña a la clase y al notebook [`clase-04.ipynb`](clase-04.ipynb). Reúne la teoría con un poco más de detalle que lo que se alcanza a ver en vivo, y marca con **▶ Práctica** dónde se ejecuta cada idea. Podés leerlo antes de la clase, durante, o como material de consulta para el laboratorio.

**Convenciones.** Las notas marcadas **Criterio del curso** son recomendaciones del docente, no resultados de una fuente: tomalas como punto de partida. Los comportamientos de ChromaDB que se describen están comprobados con `chromadb` 1.5.9; en otras versiones pueden cambiar. El [anexo de fuentes](#anexo-fuentes-y-por-qué-importan), al final, resume cada fuente citada y explica por qué importa para la clase.

## De dónde venimos y a dónde vamos

En la Clase 3 convertimos documentos en **chunks con metadata** y los **embebimos**: cada chunk es ahora un vector. Hoy resolvemos la otra mitad del problema: **dónde guardar esos vectores y cómo buscar en ellos**. Es la mitad *online* de un sistema RAG, la que corre en cada pregunta del usuario.

```mermaid
flowchart LR
    subgraph ING["INGESTA (Clase 3) · se corre una vez"]
        direction LR
        A["Documentos"] --> B["Limpiar"] --> C["Chunkear"] --> D["Metadata e id"] --> E["Embeber"]
    end
    E --> IDX[("Índice vectorial")]
    IDX --> R
    subgraph CON["CONSULTA (hoy) · en cada pregunta"]
        direction LR
        P["Pregunta"] --> Q["Embeber la consulta"] --> R["Buscar top-k"] --> S["Chunks relevantes"]
    end
```


### Mapa del apunte

| Sección del apunte | Tema | Notebook (`clase-04.ipynb`) |
|---|---|---|
| 1 | Qué es un vector store y por qué hace falta | sección 1 |
| 2 | Medir cercanía: coseno, L2, producto interno | secciones 1 y 2 |
| 3 | Índices aproximados (ANN): HNSW, IVF, PQ | sección 1 |
| 4 | ChromaDB: el modelo mental | secciones 2 y 3 |
| 5 | Filtrado por metadata | sección 3 |
| 6 | Persistencia y operación en producción | sección 4 |
| 7 | FAISS y otros sistemas | sección 5 |
| 8 | Elegir un modelo de embeddings | sección 6 |
| 9 | Diagnóstico: irrelevantes y redundantes | sección 7 |
| 10 | Embeddings locales | sección 8 |
| 11 | Evaluación manual de consultas | sección 9 |
| 12 | Laboratorio: tu buscador semántico | sección 10 |
| 13 | Del buscador al RAG | sección 11 |

---

## 1. Qué es un vector store y por qué hace falta

Una búsqueda semántica compara el vector de la consulta contra los vectores de los chunks y devuelve los **k vecinos más cercanos** (*k-nearest neighbors*, kNN). La versión más simple se llama **fuerza bruta** (*exact search*): calcular la cercanía contra *todos* los vectores y ordenar.

- Con 6 chunks es trivial.
- Con $N$ vectores de dimensión $d$, cada consulta cuesta del orden de $N \times d$ operaciones. Con millones de vectores, eso es demasiado lento para una aplicación interactiva.

![Puntos que representan chunks agrupados por tema y una consulta en forma de estrella con un círculo que encierra los tres más cercanos](img/espacio-vectorial.svg)

*Figura 1. Búsqueda de los k = 3 vecinos más cercanos a una consulta. Cada punto es el embedding de un chunk (proyección 2D ilustrativa).*

Un **vector store** (o base de datos vectorial) resuelve tres cosas a la vez:

1. **Búsqueda eficiente** mediante un *índice* que evita comparar contra todos los vectores.
2. **Almacenamiento de datos asociados**: el texto original, un identificador y metadata, para poder devolver algo útil (no solo números).
3. **Persistencia y operación**: guardar en disco, agregar y borrar elementos, filtrar.

> **▶ Práctica** — notebook, sección 1: primero se implementa la búsqueda por fuerza bruta (`buscar_fuerza_bruta`, con `similitud_coseno`) para ver *qué es lo que el vector store automatiza*. Conviene entender esa función antes de pasar a Chroma.

### Un cálculo de memoria que conviene tener a mano

Un vector de $d$ dimensiones en `float32` ocupa $4d$ bytes.

| Vectores | Dimensión | Memoria aproximada |
|---|---|---|
| 1.000 | 1536 | ~6 MB |
| 1.000.000 | 1536 | ~6 GB |
| 1.000.000 | 256 | ~1 GB |

![Barras horizontales con la memoria de un millón de vectores para 1536, 768 y 256 dimensiones](img/memoria-dimension.svg)

*Figura 2. Memoria que ocupan solo los vectores de un millón de chunks según la dimensión del embedding.*

Por eso la dimensión importa (Clase 3, Matryoshka): reducirla baja memoria, disco y tiempo de búsqueda, a costa de algo de precisión. Y por eso un índice con millones de vectores deja de ser "una lista en memoria".

---

## 2. Medir cercanía: coseno, L2 y producto interno

Hay tres formas habituales de comparar dos vectores $a$ y $b$:

| Medida | Fórmula | Se interpreta como |
|---|---|---|
| **Similitud coseno** | $\cos(a,b) = \dfrac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$ | Más alto = más parecido. Mide el *ángulo*, ignora la magnitud. |
| **Distancia L2** (euclídea) | $\lVert a-b \rVert_2$ | Más bajo = más parecido. Mide la distancia en línea recta. |
| **Producto interno** | $a \cdot b$ | Más alto = más parecido. Depende del ángulo *y* de la magnitud. |

![Dos paneles: vectores con la misma dirección y distinta longitud, y vectores con igual longitud y distinta dirección](img/coseno-vs-l2.svg)

*Figura 3. El coseno mira el ángulo entre los vectores; la distancia L2 mide cuán lejos quedan las puntas.*

**Dos relaciones útiles.** Si los vectores están **normalizados** (norma 1):

- el producto interno es igual a la similitud coseno;
- $\lVert a-b \rVert^2 = 2 - 2\cos(a,b)$, así que ordenar por distancia L2 da **el mismo ranking** que ordenar por coseno.

Podés comprobarlo en una línea:

```python
a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
np.sum((a - b) ** 2), 2 - 2 * (a @ b)   # dos números iguales
```

### La trampa: Chroma devuelve distancia, no similitud

Esta es la confusión más común de la clase. **ChromaDB devuelve distancias**, y su métrica por defecto es **L2 al cuadrado**. Entonces:

- un valor **más chico** significa **más parecido** (al revés que el coseno);
- los valores no están entre 0 y 1: con L2 al cuadrado pueden ser mayores que 1;
- la métrica se elige **al crear la colección** y no se puede cambiar después (hay que crear otra y volver a cargar los datos);
- y ojo: `get_or_create_collection` sobre una colección que ya existe **ignora en silencio** una configuración distinta. Si pedís `cosine` sobre una colección creada con L2, seguís en L2 sin ningún aviso.

Según la versión de `chromadb`, se indica con `configuration={"hnsw": {"space": "cosine"}}` (API nueva) o `metadata={"hnsw:space": "cosine"}` (API anterior). Consultá la documentación de la versión que tengas instalada.

La recomendación práctica: **creá la colección con espacio `cosine`**, como hace el notebook. Así la distancia es `1 − similitud coseno` y la conversión es directa: `similitud = 1 − distancia`. (Con espacio `ip`, Chroma devuelve `1 − a·b`. Con L2 al cuadrado, la relación de arriba da `similitud = 1 − distancia / 2`, pero solo si los vectores están normalizados.) Cohere Embed v4, el modelo del curso, devuelve vectores normalizados: lo comprobamos (norma 1).

> **▶ Práctica** — notebook, sección 2: la colección se borra y se crea de nuevo con espacio `cosine` (por la trampa de `get_or_create`), y la consulta imprime distancia y similitud. La práctica de esa sección pide pedir `n_results=6` y comprobar que el orden coincide con el de la fuerza bruta: dos implementaciones del mismo concepto deben dar el mismo ranking.

> **Para pensar.** El coseno es muy usado, pero no es una "ley": un estudio muestra que, en ciertos modelos lineales entrenados con regularización, el coseno puede dar resultados arbitrarios (Steck et al., 2024, en lecturas). Ese análisis no es sobre embeddings de texto, que suelen entrenarse justamente para compararse por coseno (por ejemplo Sentence-BERT, Reimers y Gurevych, 2019); el punto es no tratarlo como verdad absoluta.

---

## 3. Índices aproximados: cómo se evita comparar contra todo

La clave es aceptar un pequeño error. Un índice de **vecinos más cercanos aproximados** (*ANN*, *approximate nearest neighbors*) devuelve *casi siempre* los verdaderos vecinos más cercanos, pero mucho más rápido. El balance se describe con tres variables que se compensan entre sí:

- **Recall**: de los verdaderos k vecinos, qué fracción devuelve el índice.
- **Latencia**: cuánto tarda cada consulta.
- **Memoria** (y tiempo de construcción) que necesita el índice.

Las familias principales:

| Índice | Idea | Para qué sirve |
|---|---|---|
| **Flat** (exacto) | Compara contra todos. Sin aproximación. | Corpus chicos; referencia para medir cuánto recall pierden los índices aproximados. |
| **HNSW** | Un grafo de proximidad en capas: se entra por una capa "gruesa" y se baja navegando hacia los vecinos más cercanos. | Muy buen balance recall/latencia. Es el índice por defecto de Chroma (que también ofrece SPANN). |
| **IVF** | Divide el espacio en regiones (*listas*) y solo busca en las más cercanas a la consulta. | Corpus grandes; se combina con compresión. |
| **PQ** (cuantización de producto) | Comprime cada vector en un código corto. | Reducir memoria a gran escala, con pérdida de precisión. |

![Tres capas de un grafo HNSW con el camino de búsqueda desde la capa superior hasta el vecino más cercano](img/hnsw-capas.svg)

*Figura 4. Búsqueda en HNSW: se entra por la capa superior con saltos largos, se baja cuando ya no mejora y se refina en la capa inferior.*

En **HNSW** los parámetros que vas a encontrar en la documentación son, en general: cuántos vecinos guarda cada nodo (`M`), cuánto esfuerzo se dedica al construir el grafo (`ef_construction`) y cuánto al buscar (`ef_search`). Subir `ef_search` mejora el recall a costa de **tiempo de consulta**; subir `M` mejora la conectividad del grafo a costa de **memoria** y tiempo de construcción. No hace falta tocarlos en esta clase, pero conviene saber que existen cuando "el buscador no encuentra algo que sí está".

¿Cuánto se gana y cuánto se pierde? En una corrida de referencia de la demo del notebook (100.000 vectores sintéticos de 256 dimensiones, una consulta por vez, un solo hilo):

| Índice | Latencia por consulta | Recall@10 | Tamaño del índice |
|---|---|---|---|
| Flat (exacto) | ~3,6 ms | 1,000 | 102 MB |
| HNSW, `ef_search` = 8 | ~0,02 ms | 0,885 | 130 MB |
| HNSW, `ef_search` = 128 | ~0,11 ms | 0,996 | 130 MB |

HNSW es decenas de veces más rápido, pero no llega a recall 1, y subir `ef_search` recupera recall a costa de tiempo. Los números exactos dependen de la máquina y de los datos: lo que importa es la forma del compromiso.

> **▶ Práctica** — notebook, sección 5, "Exacto vs. aproximado": la demo que produce esa tabla. La práctica propone variar `M` y ver cómo cambian recall, latencia y tamaño.

---

## 4. ChromaDB: el modelo mental

Chroma es un vector store **embebido**: corre dentro de tu proceso Python, sin servidor aparte. Para RAG es el punto de entrada más simple porque ya trae metadata y persistencia.

Los conceptos:

- **Cliente**: la conexión (en memoria o persistente en disco).
- **Colección**: el equivalente a una tabla; agrupa vectores que se buscan juntos y comparten modelo de embeddings y métrica.
- **Elementos**, cada uno con: un `id` único, el `embedding`, el `document` (el texto) y la `metadata` (un diccionario).

Las operaciones que usás en la clase:

```python
cliente_chroma = chromadb.PersistentClient(path="./chroma_data")
coleccion = cliente_chroma.get_or_create_collection("corpus_curso")

coleccion.add(ids=[...], embeddings=vectores, documents=[...], metadatas=[...])

resultado = coleccion.query(query_embeddings=[consulta_vec], n_results=3)
# resultado["ids"][0], resultado["documents"][0], resultado["distances"][0]
```

Notá que `query` devuelve **listas de listas**: una lista por cada consulta que mandes (por eso el `[0]`). Y que `top-k` se llama `n_results`.

Un detalle comprobado: `add` con un `id` que ya existe **no da error ni actualiza nada**. Para reemplazar un elemento se usa `upsert` (ver sección 6).

> **▶ Práctica** — notebook, sección 2.

---

## 5. Filtrado por metadata

Casi nunca alcanza con "lo más parecido": a veces hay que restringir la búsqueda a un tema, una fuente, un rango de fechas, un cliente. Para eso Chroma acepta un filtro `where` sobre la metadata:

```python
coleccion.query(
    query_embeddings=[consulta_vec],
    n_results=3,
    where={"tema": {"$in": ["seguridad", "rag"]}},
)
```

Operadores habituales: `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, y combinaciones con `$and` y `$or` (consultá la documentación de tu versión para la lista completa).

**Cuidado con dos cosas:**

1. **El filtro no vuelve relevante lo que no lo es.** Si filtrás por un tema sin chunks relevantes, el buscador igualmente devuelve los k "menos malos" de ese tema. Es un ejemplo perfecto de *resultados forzados* (sección 9).
2. **Si el filtro deja menos elementos que los pedidos, llegan menos de k.** Chroma lo hace sin error ni advertencia: si tu código asume que siempre llegan k resultados, revisalo.
3. **Filtrar sobre un índice aproximado no es gratis.** Según cómo lo implemente cada sistema, un filtro muy restrictivo puede devolver menos de k resultados o bajar la calidad (se filtra *después* de buscar, o se "rompe" el grafo si se filtra *antes*). Es un problema conocido y cada vector store lo resuelve distinto; si tu aplicación depende mucho de filtros, probalo con tus datos.

```mermaid
flowchart TB
    subgraph POST["Post-filtrado"]
        direction TB
        A1["Buscar el top-k en todo el índice"] --> A2["Descartar los que no cumplen where"] --> A3["Pueden quedar menos de k resultados"]
    end
    subgraph PRE["Pre-filtrado"]
        direction TB
        B1["Aplicar where"] --> B2["Buscar solo entre los que cumplen"] --> B3["En índices aproximados puede bajar la calidad"]
    end
```

*Cada vector store implementa el filtrado a su manera (a veces con estrategias propias que combinan ambas): conviene probarlo con tus datos.*

> **▶ Práctica** — notebook, sección 3: la práctica pide filtrar por `["seguridad", "rag"]` con una consulta sobre temperatura (que es de `apis`) y mirar qué devuelve. La celda siguiente pide 5 resultados con un filtro que solo matchea 2.

---

## 6. Persistencia y operación en producción

Con `PersistentClient`, los datos quedan en disco sin que tengas que "guardar" explícitamente. Eso permite la separación que vimos en la Clase 3:

- **Ingesta**: se corre una vez (o cuando cambia el corpus). Es lenta y cara (llamadas de embeddings). Construye el índice.
- **Consulta**: se corre en cada pregunta, probablemente en **otro proceso** (por ejemplo, una API). Solo *abre* el índice ya construido: no reconstruye nada.

```python
cliente_nuevo = chromadb.PersistentClient(path="./chroma_data")
coleccion_reabierta = cliente_nuevo.get_collection("corpus_curso")
```

```mermaid
flowchart LR
    subgraph P1["Proceso de ingesta · batch"]
        I["pipeline_ingesta"] --> W["coleccion.add(...)"]
    end
    W --> D[("./chroma_data en disco")]
    D --> O["get_collection(...)"]
    subgraph P2["Proceso de consulta · API"]
        O --> S["buscar(consulta)"]
    end
```

Tres reglas de operación:

1. **Un índice, un modelo de embeddings.** La consulta debe embeberse con el *mismo* modelo (y la misma dimensión) que el corpus. Si cambiás de modelo, **hay que re-embeber y re-indexar todo**: los vectores de modelos distintos no son comparables, y el error no avisa, solo da resultados raros.
2. **Versioná tu índice** (*criterio del curso*). Guardá junto al índice qué modelo, dimensión y métrica se usaron.
3. **No mezcles lógica de ingesta y de consulta** en una sola función: no podrías optimizar cada una por separado (batching en la ingesta, cache en la consulta).

> **▶ Práctica** — notebook, sección 4: se abre una conexión *nueva* a `./chroma_data` y se confirma que los datos siguen ahí. Es la prueba de que la consulta no depende de la ingesta.

### 6.1 Actualizar y borrar

Un índice real cambia: documentos que se corrigen, se reemplazan o hay que eliminar (por ejemplo, ante un pedido de baja de datos personales).

- `add` con un `id` existente **no hace nada**. Para reemplazar un elemento con el mismo `id`, `upsert`.
- Si el `id` depende del contenido (como el `chunk_id` con hash de la Clase 3), al cambiar el texto cambian los ids y los chunks viejos **quedan huérfanos**: siguen en el índice y siguen apareciendo en las búsquedas.
- La forma segura de actualizar un documento es **borrar todos sus chunks por metadata** (`coleccion.delete(where={"doc": ...})`) y volver a cargarlo. Para eso, cada chunk tiene que llevar en la metadata el documento del que viene.

> **▶ Práctica** — notebook, sección 4, "Actualizar y borrar documentos".

### 6.2 Quién puede ver qué

*Criterio del curso.* Si varios clientes, áreas o niveles de acceso comparten un índice, el filtro de metadata que los separa deja de ser una comodidad y pasa a ser un **control de seguridad**:

- lo aplica siempre el código del servidor, a partir de la identidad del usuario, y nunca se arma con lo que el usuario escribe;
- un error en ese filtro expone documentos de otros, y el modelo generativo los va a usar como evidencia sin dudarlo;
- cuando la separación es estricta, conviene separar físicamente: colecciones distintas, o los `tenant` y `database` que acepta el cliente de Chroma.

### 6.3 Los embeddings también son datos sensibles

Un embedding no es una versión anónima del texto. Morris et al. (2023) reconstruyeron exactamente el 92 % de textos de 32 tokens a partir de sus embeddings, y recuperaron nombres completos de notas clínicas. Hay trabajos posteriores que revisan qué tan reproducibles son esos resultados, pero la conclusión práctica es la misma: **tratá los embeddings con los mismos controles que el texto original** (acceso, retención y borrado). Si un dato personal se elimina del documento, también hay que eliminar sus vectores.

---

## 7. FAISS y otros sistemas

**FAISS** (Facebook AI Similarity Search) es una *librería* de bajo nivel, no una base de datos. Es muy rápida y flexible para operaciones vectoriales, pero **no trae metadata ni persistencia incorporada**: eso lo armás vos.

Detalles de la demo:

- `IndexFlatIP` hace búsqueda **exacta** por producto interno. Para que equivalga al coseno, los vectores se normalizan antes con `faiss.normalize_L2`.
- FAISS devuelve **posiciones** (índices del array), no ids ni metadata. La correspondencia `posición → chunk_id` la mantenés vos, típicamente con una lista paralela.

| | ChromaDB | FAISS |
|---|---|---|
| Metadata y filtros | Incorporado | Manual |
| Persistencia | Incorporada | Manual (`faiss.write_index` / `read_index`) |
| Escala masiva | Buena | Mejor (estándar para volúmenes muy grandes) |
| Curva de entrada | Baja | Media |

**¿Y si ya usamos Postgres u OpenSearch?** La idea es la misma (un índice vectorial, típicamente HNSW), lo que cambia es la operación:

- **pgvector** agrega a PostgreSQL un tipo de dato vector, operadores de distancia (L2, producto interno, coseno) e índices HNSW e IVFFlat. Ventaja: tus vectores conviven con tus datos relacionales y podés combinar filtros SQL con búsqueda vectorial.
- **OpenSearch** (y Amazon OpenSearch Service en AWS) ofrece búsqueda k-NN con motores como Faiss y Lucene, y combina bien búsqueda vectorial con búsqueda léxica (palabras clave).

No hay una respuesta única: para un corpus de documentación técnica (miles de documentos), Chroma "alcanza y sobra" (*criterio del curso*); la elección real depende de la escala, de la infraestructura que ya existe y de si necesitás filtros complejos o búsqueda híbrida.

Qué ofrece cada uno, según su documentación:

| | ChromaDB | FAISS | pgvector | OpenSearch |
|---|---|---|---|---|
| **Qué es** | Vector store embebido (corre en tu proceso) | Librería de búsqueda vectorial | Extensión de PostgreSQL | Motor de búsqueda con k-NN |
| **Índices** | HNSW por defecto (también SPANN) | Flat, HNSW, IVF, PQ, entre otros | HNSW e IVFFlat | HNSW e IVF, con los motores Faiss o Lucene |
| **Métricas** | L2², coseno, producto interno | L2, producto interno (coseno normalizando) | L2, producto interno, coseno, entre otras | L2, coseno, producto interno, entre otras (según motor y versión) |
| **Metadata y filtros** | Incorporados (`where`) | No: se arman aparte | Con SQL, sobre las columnas de la tabla | Incorporados, con varias estrategias de filtrado |
| **Persistencia** | Incorporada (`PersistentClient`) | Manual (`write_index` / `read_index`) | La de PostgreSQL | La del cluster: índices repartidos en *shards* con réplicas, y *snapshots* como respaldo |
| **Búsqueda por texto en el mismo sistema** | Local: filtro por contenido (`where_document`, por ejemplo `$contains`). La búsqueda con BM25 e híbrida de la Search API está, según la documentación de Chroma, solo en Chroma Cloud | No: es una librería solo vectorial | Sí, combinando con la búsqueda de texto completo de PostgreSQL y fusionando los dos rankings (por ejemplo con RRF) | Sí: combina búsqueda léxica y vectorial |

Fuentes: documentación de [Chroma](https://docs.trychroma.com/docs/collections/configure.md), [FAISS](https://arxiv.org/abs/2401.08281), [pgvector](https://pgxn.org/dist/vector), [OpenSearch](https://docs.opensearch.org/latest/mappings/supported-field-types/knn-methods-engines/) y [Amazon OpenSearch Service](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/vector-search.html). Para la búsqueda híbrida en PostgreSQL: guías de [Railway](https://docs.railway.com/guides/hybrid-search-postgres-pgvector) y [Tiger Data](https://www.tigerdata.com/docs/learn/tutorials/hybrid-search) (fuentes de terceros). Para la Search API de Chroma: [documentación de Chroma Cloud](https://docs.trychroma.com/cloud/search-api/overview.md). Para la persistencia de OpenSearch: [buenas prácticas de Amazon OpenSearch Service](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/bp.html). Las capacidades cambian entre versiones: verificá la de la versión que uses.

> **▶ Práctica** — notebook, sección 5: se indexa el mismo corpus en FAISS y se compara con Chroma. Notá que la celda de FAISS devuelve posiciones, no ids. Más abajo hay una prueba con un millón de vectores aleatorios: cuidado con la memoria de tu máquina antes de correrla.

---

## 8. Elegir un modelo de embeddings

El modelo de embeddings determina qué significa "parecido" para tu buscador. Criterios para elegir:

| Criterio | Qué mirar |
|---|---|
| **Calidad en tu dominio** | Los benchmarks generales (MTEB, BEIR) orientan, pero tu corpus es el que manda: probalo con tus consultas. |
| **Idioma** | Que soporte bien español (y los idiomas de tu corpus). |
| **Dimensión** | Más dimensiones = más precisión potencial, pero más memoria y búsquedas más lentas. Con modelos *Matryoshka* (como Cohere Embed 4, 256 a 1536) podés elegirla. No asumas que "más grande es mejor" sin medirlo. |
| **Costo y latencia** | Se paga por token embebido, tanto en la ingesta como en cada consulta. |
| **Privacidad** | ¿Los datos pueden salir de tu infraestructura? Si no, un modelo local o un proveedor dentro de tu nube. |
| **`input_type`** | Algunos modelos distinguen entre embeber un **documento** y una **consulta**. Cohere documenta que el corpus se embebe con `search_document` y las consultas con `search_query`. La API acepta cualquiera de los dos valores, así que equivocarse no da error: hay que cuidarlo en el código. |

**El error más común y más silencioso en producción:** cambiar de modelo (o de versión) sin re-indexar. Todo sigue "funcionando", pero la calidad cae.

> **▶ Práctica** — notebook, sección 1: las celdas de consulta usan `input_type="search_query"` y el corpus `"search_document"`. Fijate que `embed_bedrock` recibe ese parámetro.

---

## 9. Diagnóstico: resultados irrelevantes y redundantes

Un buscador recién armado tiene dos problemas típicos.

### 9.1 Resultados irrelevantes

> **Una búsqueda por similitud siempre devuelve k resultados.**

Siempre hay un "más cercano", aunque no se parezca a la consulta. Si preguntás por una receta de tarta de manzana a un corpus sobre APIs, el sistema te devuelve igualmente los 3 chunks "menos lejanos". Para el usuario (y para el modelo generativo, que usa esos chunks como evidencia) un resultado forzado es peor que no tener resultado.

Qué hacer:

1. **Mirar el valor**, no solo el ranking: la similitud del top-1 es mucho más baja en una consulta fuera de dominio que en una relevante.
2. **Poner un umbral mínimo** de similitud y devolver "no encontré nada relevante" cuando ningún resultado lo supera.
3. **Calibrar el umbral con datos**, no copiarlo: no existe un valor universal. Depende del modelo, de la métrica y del corpus. Juntá consultas que sí tienen respuesta (anotando qué chunk debería salir) y consultas fuera de dominio, mirá cómo se distribuyen sus similitudes y elegí el corte que mejor las separe. Si se superponen, no hay umbral perfecto: hay que decidir qué error es peor para tu caso.

![Dos campanas de similitud, consultas fuera de dominio a la izquierda y relevantes a la derecha, separadas por una línea de umbral](img/umbral-similitud.svg)

*Figura 5. Un umbral separa consultas relevantes de las fuera de dominio, pero ninguna línea es perfecta: se calibra con datos (distribuciones ilustrativas).*

> **Por qué el número aislado engaña.** Los embeddings no se reparten de manera uniforme en todas las direcciones: suelen ocupar una región estrecha del espacio (*anisotropía*). En los modelos de lenguaje sin ajustar el efecto es fuerte (Ethayarajh, 2019; Li et al., 2020, en lecturas); los modelos entrenados específicamente para similitud lo atenúan, pero las similitudes reales igual se concentran en una franja y no recorren todo el rango de −1 a 1. Por eso una similitud de 0,4 puede ser alta para un modelo y baja para otro: el umbral se calibra con tus datos.

### 9.2 Resultados redundantes

Varios chunks casi idénticos (por solapamiento del chunking, o porque el documento repite la idea) ocupan varios lugares del top-k y **desplazan** a chunks distintos pero relevantes. Se detecta mirando el contenido de los resultados, y se ataca de dos maneras:

- **Deduplicar**: descartar un chunk si su similitud con uno ya aceptado supera un umbral.
- **Diversificar**: criterios como **MMR** (*Maximal Marginal Relevance*) eligen cada resultado equilibrando relevancia para la consulta y novedad respecto de los ya elegidos:

$$\text{MMR} = \arg\max_{d \in R \setminus S} \Big[\lambda \cdot \text{sim}(d, q) - (1-\lambda) \cdot \max_{d' \in S} \text{sim}(d, d')\Big]$$

(Esto se retoma en la Clase 5, que implementa la deduplicación.)

```mermaid
flowchart TD
    Q["Consulta"] --> K["Top-k con sus similitudes"]
    K --> U{"¿La mejor similitud supera el umbral?"}
    U -- "No" --> N["Responder: no encontré nada relevante"]
    U -- "Sí" --> R{"¿Hay chunks casi idénticos?"}
    R -- "Sí" --> DD["Deduplicar o diversificar con MMR"]
    R -- "No" --> OK["Usar los chunks"]
    DD --> OK
```

> **▶ Práctica** — notebook, sección 7: la primera celda muestra la consulta irrelevante (mirá la similitud máxima); la segunda agrega un chunk casi duplicado (`apis-003-redundante`) y muestra cómo compite con `apis-002`. La práctica de esa sección pide implementar el **umbral mínimo** en `buscar_fuerza_bruta`, y la subsección "Calibrar el umbral con datos" muestra cómo elegirlo con 24 chunks, 12 consultas en dominio y 8 fuera de dominio. Es exactamente lo que vas a necesitar en el laboratorio.

---

## 10. Embeddings locales

Con un modelo local (por ejemplo `nomic-embed-text` vía Ollama) el flujo es **idéntico**: ni Chroma ni FAISS saben de dónde vino el vector, solo reciben arrays de números. Lo que cambia:

- **Costo**: sin llamadas a una API externa.
- **Privacidad**: nada sale de tu máquina.
- **Calidad**: generalmente algo menor que la de los modelos propietarios más grandes.
- **Dimensión**: distinta (por ejemplo, 768), así que **no se pueden mezclar** en una misma colección con vectores de otro modelo.

Es una buena alternativa para practicar sin gastar, o cuando los datos no pueden salir de tu infraestructura.

> **▶ Práctica** — notebook, sección 8 (es una sección conceptual, sin celda propia): retomá `embed_ollama` de la Clase 3 y probá indexar el mismo corpus con ese modelo en una colección **aparte**.

---

## 11. Evaluación manual de consultas

Antes de medir con métricas (Clase 6), hacé algo más simple: **mirar los resultados de unas pocas consultas representativas**. Se detectan muchísimos problemas a ojo. Una guía práctica (*criterio del curso*):

1. Armá 5 a 10 consultas reales (o las que haría un usuario), con tres tipos: **claras**, **ambiguas** y **fuera de dominio**. Incluí alguna redactada de forma coloquial.
2. Para cada una, anotá **qué chunk esperabas** como top-1 *antes* de correr nada.
3. Corré la búsqueda y compará: ¿acertó el top-1? ¿está en el top-3? ¿la similitud es razonable?
4. Para los fallos, preguntate en qué etapa se originan: ¿el chunk existe en el índice (ingesta)? ¿el modelo de embeddings no capturó la consulta (recuperación)? ¿el umbral lo descartó?

```mermaid
flowchart TD
    F["Falla en una consulta"] --> A{"¿El chunk esperado existe en el índice?"}
    A -- "No" --> I["Ingesta: revisar limpieza y chunking"]
    A -- "Sí" --> B{"¿Está en el top-k?"}
    B -- "No" --> R["Recuperación: modelo de embeddings, k o redacción de la consulta"]
    B -- "Sí" --> C{"¿Superó el umbral?"}
    C -- "No" --> U["El umbral es demasiado alto"]
    C -- "Sí" --> G["El problema es posterior: generación (Clase 5)"]
```

*El diagrama adapta el framework de diagnóstico por etapa que el curso desarrolla en la Clase 5.*

Esa lista de consultas con "qué se esperaba" es, sin saberlo, el **comienzo de un dataset de evaluación**: la Clase 6 lo formaliza.

> **▶ Práctica** — notebook, sección 9: cuatro consultas de prueba (una fuera de dominio, a propósito) más una rara ("parámetros de inferencia cuando están cansados"). Juzgá a ojo si cada top-1 es realmente la mejor respuesta posible dentro de los 6 chunks.

---

## 12. Laboratorio: tu buscador semántico

El laboratorio (notebook, sección 10) arma el buscador sobre **tu corpus real**:

1. Tomás los chunks y embeddings que generaste en la Clase 3.
2. Los cargás en una colección persistente de Chroma, con al menos un campo de metadata útil para filtrar.
3. Completás la función `buscar(consulta, coleccion, k, umbral_similitud, where)`.
4. Le agregás el umbral mínimo de similitud.
5. Corrés las consultas de la sección 9 contra tu índice real.

**Criterio de éxito:** `buscar` devuelve chunks relevantes con su `chunk_id` y metadata; una consulta fuera de dominio devuelve **pocos o ningún** resultado (no 3 forzados); y el índice **persiste** entre sesiones sin re-embeber.

**Consejos para no trabarte** (*criterio del curso*):

- Creá la colección con espacio `cosine` (con `create_collection`, no `get_or_create`), así `similitud = 1 − distancia`.
- Calibrá el umbral con consultas de tu corpus, como en la sección 7 del notebook; no uses un número de otro ejemplo.
- Guardá en la metadata el documento de origen de cada chunk: lo vas a necesitar para actualizar y borrar.
- Embebé la consulta con `input_type="search_query"` si tu proveedor lo distingue.
- Probá primero con tu corpus chico; recién después con todo.

---

## 13. Del buscador al RAG

Con el buscador funcionando falta un paso para llegar a **RAG** (*Retrieval-Augmented Generation*, Lewis et al., 2020): usar lo recuperado como **evidencia** para que un modelo generativo responda. Eso permite responder sobre información privada o reciente y actualizar el conocimiento **cambiando el índice**, sin reentrenar el modelo.

La idea central de esta sección: **el componente de recuperación es siempre el mismo**, la búsqueda semántica que armamos hoy. Lo que cambia entre una arquitectura RAG y otra es la **topología**: cuántas veces se llama a la búsqueda, en qué orden, qué se hace con el resultado y, sobre todo, **quién decide el camino**. En todos los diagramas que siguen, la búsqueda semántica aparece igual (en azul).

Para ordenar las variantes usamos la distinción de Anthropic (*Building effective agents*, 2024):

- **Workflow**: el camino está definido en el código. El modelo hace pasos, pero la secuencia la fija el programa.
- **Agente**: el modelo decide dinámicamente qué hacer, qué herramientas usar y cuántas veces, hasta terminar.

### 13.1 La base: una cadena lineal (Naive RAG)

```mermaid
flowchart LR
    Q["Pregunta"] --> R[("Búsqueda semántica")]
    R --> C["Armar contexto"] --> G["Generar respuesta"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R ret
```

Es lo que se construye hoy (`rag_v1`) y lo que Gao et al. (2023) llaman **Naive RAG**: una búsqueda, un prompt, una respuesta. Su prompt solo pide "respondé usando el contexto": no delimita la evidencia, no dice qué hacer si no alcanza ni de dónde sale cada afirmación. Con un modelo fuerte puede abstenerse igual ante una pregunta fuera de dominio, pero eso depende del modelo, no del sistema. Convertir esta cadena en un sistema confiable es la Clase 5.

> **▶ Práctica** — notebook, sección 11: se arma `rag_v1` y se prueba con una pregunta del corpus y una fuera de dominio.

### 13.2 Variantes como workflow: el código decide el camino

**Encadenar un paso previo: reescribir la consulta.** Antes de buscar, el modelo reformula la pregunta con el vocabulario del corpus. Es el patrón *Rewrite-Retrieve-Read* (Ma et al., 2023). Una llamada extra al modelo por pregunta.

```mermaid
flowchart LR
    Q["Pregunta"] --> W["Reescribir la consulta"] --> R[("Búsqueda semántica")] --> G["Generar respuesta"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R ret
```

**Rutear: decidir si buscar y cómo.** Un clasificador mira la pregunta y elige el camino: responder sin buscar, buscar una vez, o buscar de forma iterativa. Adaptive-RAG (Jeong et al., 2024) elige entre esos tres caminos según la complejidad estimada de la pregunta. Ahorra búsquedas y llamadas cuando no hacen falta.

```mermaid
flowchart LR
    Q["Pregunta"] --> K{"Clasificar la pregunta"}
    K -- "no necesita documentos" --> G0["Responder directo"]
    K -- "simple" --> R[("Búsqueda semántica")] --> G["Generar respuesta"]
    K -- "compleja" --> IT["Búsqueda iterativa"] --> G
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R ret
```

**Paralelizar: varias consultas a la vez.** El modelo genera variantes de la pregunta, cada una se busca por separado y los resultados se fusionan, por ejemplo con *Reciprocal Rank Fusion*. Es la idea de RAG-Fusion (Rackauckas, 2024). Mejora el recall en preguntas ambiguas a costa de más búsquedas.

```mermaid
flowchart LR
    Q["Pregunta"] --> V["Generar variantes"]
    V --> R1[("Búsqueda semántica")]
    V --> R2[("Búsqueda semántica")]
    V --> R3[("Búsqueda semántica")]
    R1 & R2 & R3 --> F["Fusionar resultados"] --> G["Generar respuesta"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R1,R2,R3 ret
```

**Evaluar y corregir: un bucle con control de calidad.** Después de buscar, un evaluador juzga si la evidencia alcanza. Si no alcanza, se reformula y se vuelve a buscar, con un tope de intentos. Corrective RAG (Yan et al., 2024) usa un evaluador de este tipo; en el paper, cuando la evidencia no alcanza recurre a búsqueda web, y acá la acción correctiva es volver a la misma búsqueda semántica con otra consulta. Es el patrón *evaluator-optimizer* aplicado a la recuperación.

```mermaid
flowchart LR
    Q["Pregunta"] --> R[("Búsqueda semántica")] --> E{"¿Alcanza la evidencia?"}
    E -- "sí" --> G["Generar respuesta"]
    E -- "no, quedan intentos" --> W["Reformular la consulta"] --> R
    E -- "no, sin intentos" --> N["Responder: no hay evidencia"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R ret
```

**Intercalar búsqueda y razonamiento.** Para preguntas que requieren varios saltos ("¿qué parámetro controla X en la API que usa el servicio Y?"), se alterna: buscar, razonar un paso, buscar de nuevo con lo que se aprendió. IRCoT (Trivedi et al., 2023) usa cada paso del razonamiento como nueva consulta. Una llamada al modelo por paso.

```mermaid
flowchart LR
    Q["Pregunta"] --> R[("Búsqueda semántica")] --> P["Razonar un paso"]
    P --> D{"¿Ya se puede responder?"}
    D -- "no" --> R
    D -- "sí" --> G["Generar respuesta"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R ret
```

### 13.3 Como agente: el modelo decide

La búsqueda semántica se le da al modelo como una **herramienta** (por ejemplo, `buscar_documentos(consulta)`). El modelo decide si buscar, con qué consulta y cuántas veces, alternando razonamiento, acción y observación hasta dar la respuesta. Es el esquema de ReAct (Yao et al., 2022). El código ya no fija el camino: solo pone **límites**, como un tope de pasos.

```mermaid
flowchart LR
    Q["Pregunta"] --> M["Modelo con herramientas"]
    M -- "buscar_documentos(consulta)" --> R[("Búsqueda semántica")]
    R -- "chunks recuperados" --> M
    M -- "respuesta final" --> A["Respuesta"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R ret
```

Self-RAG (Asai et al., 2023) lleva esta idea dentro del propio modelo: lo entrena para decidir cuándo recuperar y para criticar si lo recuperado es relevante y si su respuesta está sustentada. Los agentes con herramientas son el tema de la Clase 7.

### 13.4 Orquestador y trabajadores: varios agentes

Un modelo orquestador divide la pregunta en subpreguntas **en el momento** (no están fijadas de antemano), cada trabajador resuelve la suya con RAG, y el orquestador sintetiza. Es el patrón *orchestrator-workers*; la literatura de *agentic RAG* también clasifica diseños con varios agentes y jerárquicos (Singh et al., 2025). Es el tema de la Clase 8.

```mermaid
flowchart LR
    Q["Pregunta"] --> O["Orquestador: divide en subpreguntas"]
    O --> T1["Trabajador 1"] --> R1[("Búsqueda semántica")]
    O --> T2["Trabajador 2"] --> R2[("Búsqueda semántica")]
    R1 & R2 --> S["Orquestador: sintetiza"] --> A["Respuesta"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R1,R2 ret
```

### 13.5 Comparación

| Topología | Quién decide el camino | Llamadas al modelo por pregunta | Ejemplo en la literatura | Dónde se ve en el curso |
|---|---|---|---|---|
| Cadena lineal | Código | 1 | Naive RAG (Gao et al.) | Clase 4 |
| Reescribir y buscar | Código | 2 | Rewrite-Retrieve-Read (Ma et al.) | Clase 5 |
| Ruteo | Código, con un clasificador | 1 o más, según la ruta | Adaptive-RAG (Jeong et al.) | — |
| Paralelización | Código | 1 para las variantes + 1 para responder | RAG-Fusion (Rackauckas) | Clase 5 |
| Evaluar y corregir | Código, con un bucle | Variable, con tope | Corrective RAG (Yan et al.) | Clase 6 (evaluación) |
| Búsqueda intercalada | Código, con un bucle | Una por paso | IRCoT (Trivedi et al.) | — |
| Agente | Modelo | Variable | ReAct (Yao et al.), Self-RAG (Asai et al.) | Clase 7 |
| Orquestador y trabajadores | Modelo | Variable, la más alta | *Orchestrator-workers* (Anthropic), Singh et al. | Clase 8 |

Hacia abajo en la tabla crecen la flexibilidad, la latencia y el costo, y baja la predecibilidad. La recomendación de Anthropic en el mismo artículo es empezar por la solución más simple y agregar complejidad solo cuando mejora los resultados de forma demostrable: los workflows dan previsibilidad en tareas bien definidas, y los agentes convienen cuando hace falta que el modelo tome decisiones. Medir si una topología más compleja realmente mejora es lo que enseña la Clase 6.

---

## Errores comunes (checklist rápido)

- [ ] Interpretar la **distancia** de Chroma como si fuera similitud (menor = mejor, no mayor).
- [ ] Mezclar `input_type`: embeber consultas como documentos, o al revés.
- [ ] **Cambiar de modelo de embeddings sin re-indexar**, o mezclar dimensiones distintas.
- [ ] Confiar en que "está en el top-k" significa "es relevante": no hay umbral.
- [ ] Copiar un umbral de similitud de otro corpus u otro modelo.
- [ ] Olvidar que **FAISS devuelve posiciones**, no ids.
- [ ] Usar `get_or_create_collection` con otra métrica sobre una colección existente y creer que se cambió.
- [ ] Usar `add` para actualizar (no actualiza) o dejar chunks huérfanos al cambiar un documento.
- [ ] Tratar un filtro de metadata que separa clientes como un detalle y no como un control de seguridad.
- [ ] Tratar los embeddings como datos anónimos.
- [ ] Aplicar un filtro de metadata muy restrictivo y no notar que devuelve menos de k resultados.

## Para autoevaluarte

1. ¿Qué tres cosas hace un vector store que una lista de vectores en memoria no hace?
2. Si los vectores están normalizados, ¿qué relación hay entre coseno, producto interno y distancia L2?
3. Una consulta a Chroma devuelve `distancia=1.68` para el top-1. ¿Es un buen resultado? ¿Qué más necesitás saber para decidirlo?
4. ¿Qué compensa un índice ANN como HNSW, y qué se sacrifica?
5. ¿Por qué un filtro de metadata no puede arreglar un resultado irrelevante?
6. Cambiaste de modelo de embeddings y las respuestas "se pusieron raras" sin ningún error. ¿Qué pasó y cómo se arregla?
7. ¿Por qué una consulta fuera de dominio devuelve igualmente resultados? ¿Cómo se evita pasarle eso al modelo generativo?
8. Mencioná dos diferencias prácticas entre ChromaDB y FAISS.

<details>
<summary>Respuestas orientativas</summary>

1. Búsqueda eficiente con un índice; almacenar el texto y la metadata asociados a cada vector; persistencia y operación (agregar, borrar, filtrar).
2. El producto interno es igual al coseno, y $\lVert a-b \rVert^2 = 2 - 2\cos$, así que L2 y coseno producen el mismo ranking.
3. No se puede saber solo con ese número: depende de la métrica de la colección (por defecto L2 al cuadrado, donde menor es mejor). Hay que compararlo con las distancias de consultas relevantes e irrelevantes de tu corpus.
4. Compensa recall, latencia y memoria; se sacrifica exactitud (puede no devolver algún verdadero vecino cercano) a cambio de velocidad.
5. Porque el filtro solo restringe *entre qué elementos se busca*; el buscador igualmente devuelve los k "menos malos" de ese subconjunto.
6. Los vectores de modelos distintos no son comparables: la consulta nueva y el corpus viejo viven en espacios distintos. Se arregla re-embebiendo y re-indexando todo el corpus.
7. Porque la búsqueda devuelve los k más cercanos, se parezcan o no a la consulta: siempre hay un "más cercano". Se evita con un umbral mínimo y devolviendo "no encontré nada relevante" cuando nada lo supera.
8. Chroma trae metadata, filtros y persistencia, y es más simple de usar; FAISS es una librería de bajo nivel, más rápida a escala masiva, que devuelve posiciones y deja metadata y persistencia en tus manos.
</details>

## Glosario

| Término | Significado |
|---|---|
| **Embedding** | Vector que representa el significado de un texto. |
| **Vector store** | Sistema que almacena vectores con su texto y metadata y permite buscarlos por cercanía. |
| **kNN / ANN** | Búsqueda de los k vecinos más cercanos (exacta / aproximada). |
| **Top-k** | Los k resultados más cercanos que devuelve una búsqueda. |
| **Recall** | Fracción de los verdaderos vecinos (o de los chunks relevantes) que se recuperó. |
| **HNSW** | Índice basado en un grafo de proximidad en capas. |
| **Metadata** | Datos asociados a un chunk (tema, fuente, fecha...) usados para filtrar o citar. |
| **Umbral de similitud** | Valor mínimo por debajo del cual un resultado se descarta por irrelevante. |
| **Upsert** | Insertar o reemplazar un elemento según exista o no su `id`. |
| **Colección** | Conjunto de vectores de un vector store que comparten modelo y métrica. |
| **Naive RAG** | Versión más simple de RAG: recuperar, concatenar y generar, sin controles adicionales. |

## Para ampliar

Para saber qué aporta cada lectura antes de elegirla, ver el [anexo de fuentes](#anexo-fuentes-y-por-qué-importan).

**Introductorio**

- Pinecone, [*Hierarchical Navigable Small Worlds (HNSW)*](https://www.pinecone.io/learn/hnsw): explicación gráfica del índice.
- DeepLearning.AI, [*Retrieval Augmented Generation (RAG)*](https://learn.deeplearning.ai/courses/retrieval-augmented-generation/information): curso de nivel intermedio.
- Manning, Raghavan y Schütze, [*Introduction to Information Retrieval*](https://nlp.stanford.edu/IR-book/): libro clásico y gratuito sobre recuperación de información.
- Documentación de [Chroma](https://docs.trychroma.com/docs/collections/configure.md) y de [Cohere Embed v4 en Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v4.html).

**Intermedio**

- Muennighoff et al., [*MTEB: Massive Text Embedding Benchmark*](https://arxiv.org/abs/2210.07316): cómo se comparan modelos de embeddings.
- Thakur et al., [*BEIR*](https://arxiv.org/abs/2104.08663): evaluación de recuperación fuera de dominio; muestra que BM25 es un baseline muy robusto.
- Reimers y Gurevych, [*Sentence-BERT*](https://arxiv.org/abs/1908.10084) y Karpukhin et al., [*Dense Passage Retrieval*](https://arxiv.org/abs/2004.04906): el entrenamiento detrás de los embeddings.
- Lewis et al., [*Retrieval-Augmented Generation*](https://arxiv.org/abs/2005.11401): el paper que da nombre a RAG.
- Gao et al., [*RAG for LLMs: A Survey*](https://arxiv.org/abs/2312.10997): mapa del campo (Naive, Advanced y Modular RAG).
- [pgvector](https://pgxn.org/dist/vector), [OpenSearch](https://docs.opensearch.org/latest/mappings/supported-field-types/knn-methods-engines/) y [Amazon OpenSearch Service](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/knn.html).

**Avanzado**

- Malkov y Yashunin, [*HNSW*](https://arxiv.org/abs/1603.09320); Jégou et al., [*Product Quantization*](https://hal.archives-ouvertes.fr/file/index/docid/825085/filename/jegou_pq_postprint.pdf); Douze et al., [*The Faiss Library*](https://arxiv.org/abs/2401.08281).
- Pan, Wang y Li, [*Survey of Vector Database Management Systems*](https://arxiv.org/abs/2310.14021).
- Carbonell y Goldstein, [*MMR: diversity-based reranking*](https://ir.webis.de/anthology/1998.sigirconf_conference-98.43/) (1998).
- Ethayarajh, [*How Contextual are Contextualized Word Representations?*](https://arxiv.org/abs/1909.00512) (2019) y Li et al., [*On the Sentence Embeddings from Pre-trained Language Models*](https://arxiv.org/abs/2011.05864) (2020): anisotropía de los embeddings.
- Steck et al., [*Is Cosine-Similarity of Embeddings Really About Similarity?*](https://arxiv.org/abs/2403.05440) (2024): límites del coseno en modelos lineales.
- Beyer et al., [*When Is "Nearest Neighbor" Meaningful?*](https://www.doi.org/10.1007/3-540-49257-7_15) (1999): concentración de distancias en dimensión alta, para datos sin estructura.
- Aumüller et al., [*ANN-Benchmarks*](https://arxiv.org/abs/1807.05614).
- Anthropic, [*Building effective agents*](https://www.anthropic.com/engineering/building-effective-agents) (2024): workflows y agentes, y los patrones que usa la sección 13.
- Ma et al., [*Query Rewriting for Retrieval-Augmented LLMs*](https://arxiv.org/abs/2305.14283); Jeong et al., [*Adaptive-RAG*](https://arxiv.org/abs/2403.14403); Rackauckas, [*RAG-Fusion*](https://arxiv.org/abs/2402.03367); Yan et al., [*Corrective RAG*](https://arxiv.org/abs/2401.15884); Trivedi et al., [*IRCoT*](https://arxiv.org/abs/2212.10509): las variantes como workflow.
- Yao et al., [*ReAct*](https://arxiv.org/abs/2210.03629); Asai et al., [*Self-RAG*](https://arxiv.org/abs/2310.11511); Singh et al., [*Agentic RAG: A Survey*](https://arxiv.org/abs/2501.09136): RAG con agentes.
- Morris et al., [*Text Embeddings Reveal (Almost) As Much As Text*](https://arxiv.org/abs/2310.06816) (2023): reconstrucción de texto a partir de embeddings.

---

## Anexo: fuentes y por qué importan

Este anexo resume cada fuente que cita el apunte y explica qué aporta a la clase. Sirve para elegir qué leer según lo que quieras profundizar.

**Cómo se revisaron.** Cada entrada indica la base del resumen:

- **Abstract**: el resumen sale del abstract del paper y de resúmenes publicados, no de una lectura completa. Los números citados aparecen en el abstract.
- **Documentación**: documentación oficial del sistema, consultada por fragmentos.
- **Comprobado**: además, el comportamiento se probó con `chromadb` 1.5.9 o `faiss-cpu` 1.16.0.
- **Terceros**: guías o tutoriales que no son del autor del sistema.

---

### 1. Fundamentos de la recuperación

#### Manning, Raghavan y Schütze — *Introduction to Information Retrieval* (2008)
[Libro en línea](https://nlp.stanford.edu/IR-book/) · Cambridge University Press · Revisión: documentación (sitio del libro)

- **Qué es:** el libro de texto clásico de recuperación de información, disponible gratis en línea. Cubre indexación, modelos de ranking y evaluación.
- **Por qué importa:** la búsqueda semántica es un caso particular de un problema mucho más viejo, "dada una consulta, devolver los documentos relevantes en orden". Las nociones de precisión y recall que se usan en el curso vienen de acá. Es de 2008, así que no cubre embeddings densos.
- **Dónde aparece:** Para ampliar (introductorio).

#### Reimers y Gurevych — *Sentence-BERT* (EMNLP 2019)
[arXiv:1908.10084](https://arxiv.org/abs/1908.10084) · Revisión: abstract

- **Qué dice:** adapta BERT con redes siamesas para producir embeddings de oraciones que se pueden comparar directamente con similitud coseno. En el ejemplo del paper, encontrar el par de oraciones más parecido pasa de unas 65 horas con BERT a unos 5 segundos, manteniendo la precisión.
- **Por qué importa:** explica por qué el coseno es la medida natural para comparar embeddings de texto: los modelos se entrenan para eso. Es el contrapeso del paper de Steck et al.
- **Dónde aparece:** sección 2 ("Para pensar"); Para ampliar.

#### Karpukhin et al. — *Dense Passage Retrieval* (EMNLP 2020)
[arXiv:2004.04906](https://arxiv.org/abs/2004.04906) · Revisión: abstract

- **Qué dice:** un recuperador "denso" de dos codificadores (uno para preguntas, otro para pasajes), entrenado con pocos pares pregunta-pasaje, supera a BM25 por 9 a 19 puntos en recuperar el pasaje correcto entre los 20 primeros.
- **Por qué importa:** es el punto de partida de la búsqueda por embeddings que construye la clase: mostró que buscar por significado puede ganarle a buscar por palabras.
- **Dónde aparece:** Para ampliar.

#### Ethayarajh — *How Contextual are Contextualized Word Representations?* (EMNLP 2019)
[arXiv:1909.00512](https://arxiv.org/abs/1909.00512) · Revisión: abstract

- **Qué dice:** las representaciones de modelos como BERT y GPT-2 no se reparten de manera uniforme en el espacio, sino que ocupan un "cono estrecho" (*anisotropía*). En la última capa de GPT-2, dos palabras al azar tienen en promedio una similitud coseno casi perfecta.
- **Por qué importa:** explica por qué un número de similitud aislado no dice si un resultado es relevante, y por qué el umbral hay que calibrarlo con datos propios.
- **Dónde aparece:** sección 9.1.

#### Li et al. — *On the Sentence Embeddings from Pre-trained Language Models* (EMNLP 2020)
[arXiv:2011.05864](https://arxiv.org/abs/2011.05864) · Revisión: abstract

- **Qué dice:** los embeddings de oraciones de BERT sin ajustar forman un espacio anisotrópico que perjudica la similitud semántica. Proponen transformarlos (BERT-flow) en una distribución isotrópica.
- **Por qué importa:** lleva el argumento de la anisotropía de palabras a oraciones, que es lo que se indexa en RAG.
- **Dónde aparece:** sección 9.1.

#### Steck, Ekanadham y Kallus — *Is Cosine-Similarity of Embeddings Really About Similarity?* (WWW 2024 Companion)
[arXiv:2403.05440](https://arxiv.org/abs/2403.05440) · Revisión: abstract

- **Qué dice:** en ciertos modelos lineales entrenados con regularización (como la factorización de matrices de sistemas de recomendación), la similitud coseno entre embeddings puede dar resultados arbitrarios.
- **Por qué importa:** es un matiz. El coseno es la medida estándar, pero no es una ley. Ojo: el análisis no es sobre embeddings de texto como los que usa el curso.
- **Dónde aparece:** sección 2 ("Para pensar").

#### Beyer et al. — *When Is "Nearest Neighbor" Meaningful?* (ICDT 1999)
[DOI 10.1007/3-540-49257-7_15](https://www.doi.org/10.1007/3-540-49257-7_15) · Revisión: abstract

- **Qué dice:** para ciertos tipos de datos de dimensión alta, la distancia al vecino más cercano se acerca a la distancia al más lejano, y la búsqueda de vecinos pierde sentido. También advierte que muchas técnicas de indexación no se comparan contra una simple búsqueda lineal.
- **Por qué importa:** es contexto teórico sobre los límites de la búsqueda por cercanía. **No** es la explicación de por qué fallan los umbrales con embeddings de texto: eso es la anisotropía. Su advertencia metodológica (comparar siempre contra la búsqueda exacta) es la que sigue la demo de la sección 5 del notebook.
- **Dónde aparece:** Para ampliar (avanzado).

---

### 2. Índices y búsqueda aproximada

#### Malkov y Yashunin — *HNSW* (arXiv 2016; IEEE TPAMI 2020)
[arXiv:1603.09320](https://arxiv.org/abs/1603.09320) · Revisión: abstract · Comprobado (con FAISS)

- **Qué dice:** propone HNSW, un índice de vecinos aproximados basado en grafos de proximidad apilados en capas. Cada elemento aparece en un número aleatorio de capas, y la búsqueda baja de las capas con pocos nodos a la que los tiene todos.
- **Por qué importa:** es el índice por defecto de Chroma y el que usan también FAISS, pgvector y OpenSearch. Entenderlo explica qué se gana (velocidad) y qué se pierde (recall menor que 1).
- **Dónde aparece:** sección 3 y Figura 4; demo "Exacto vs. aproximado" del notebook.

#### Jégou, Douze y Schmid — *Product Quantization for Nearest Neighbor Search* (IEEE TPAMI 2011)
[Versión del autor](https://hal.archives-ouvertes.fr/file/index/docid/825085/filename/jegou_pq_postprint.pdf) · Revisión: abstract

- **Qué dice:** divide cada vector en partes, cuantiza cada parte por separado y lo guarda como un código corto, del que se puede estimar la distancia. Lo validan con dos mil millones de vectores.
- **Por qué importa:** es la técnica para que índices enormes entren en memoria, a costa de precisión. Completa el compromiso entre recall, latencia y memoria de la sección 3.
- **Dónde aparece:** sección 3; Para ampliar.

#### Douze et al. — *The Faiss Library* (2024)
[arXiv:2401.08281](https://arxiv.org/abs/2401.08281) · Revisión: abstract · Comprobado

- **Qué dice:** describe el diseño de FAISS: un conjunto de métodos de indexación y primitivas para buscar, agrupar, comprimir y transformar vectores, con benchmarks.
- **Por qué importa:** es la referencia de FAISS, la librería de la comparación con Chroma y de la demo de recall contra latencia.
- **Dónde aparece:** sección 7 (tabla comparativa); Para ampliar.

#### Aumüller, Bernhardsson y Faithfull — *ANN-Benchmarks* (Information Systems, 2019)
[arXiv:1807.05614](https://arxiv.org/abs/1807.05614) · Revisión: abstract

- **Qué dice:** un marco para comparar algoritmos de vecinos aproximados en memoria, con más de 40 librerías evaluadas en las mismas condiciones.
- **Por qué importa:** muestra que el compromiso entre recall y velocidad se mide, no se supone. Es la versión a gran escala de lo que hace la demo de la sección 5.
- **Dónde aparece:** Para ampliar (avanzado).

#### Pan, Wang y Li — *Survey of Vector Database Management Systems* (VLDB Journal, 2024)
[arXiv:2310.14021](https://arxiv.org/abs/2310.14021) · Revisión: abstract

- **Qué dice:** revisa las bases de datos vectoriales: obstáculos (como la vaguedad de la "similitud semántica" y el costo de comparar), técnicas de indexación y cuantización, consultas híbridas, y la diferencia entre sistemas nativos y sistemas existentes que agregan vectores.
- **Por qué importa:** da el mapa para ubicar a Chroma (nativo) frente a pgvector u OpenSearch (sistemas existentes con capacidad vectorial).
- **Dónde aparece:** Para ampliar (avanzado).

#### Pinecone — *Hierarchical Navigable Small Worlds (HNSW)*
[Tutorial](https://www.pinecone.io/learn/hnsw) · Revisión: documentación (fragmentos)

- **Qué es:** un tutorial que explica HNSW con gráficos y lo implementa con FAISS.
- **Por qué importa:** es la lectura más accesible para entender el índice antes de ir al paper.
- **Dónde aparece:** Para ampliar (introductorio).

---

### 3. Modelos de embeddings

#### Muennighoff et al. — *MTEB: Massive Text Embedding Benchmark* (EACL 2023)
[arXiv:2210.07316](https://arxiv.org/abs/2210.07316) · Revisión: abstract

- **Qué dice:** un benchmark de 8 tareas, 58 datasets y 112 idiomas, con 33 modelos evaluados. Ningún método gana en todas las tareas. Mantiene un leaderboard público.
- **Por qué importa:** es la referencia para comparar modelos de embeddings antes de elegir uno, y respalda la idea de que no hay un modelo "mejor" en abstracto.
- **Dónde aparece:** sección 8; Para ampliar.

#### Thakur et al. — *BEIR* (NeurIPS 2021, Datasets and Benchmarks)
[arXiv:2104.08663](https://arxiv.org/abs/2104.08663) · Revisión: abstract

- **Qué dice:** evalúa sistemas de recuperación fuera del dominio en que se entrenaron, con 18 datasets. BM25, la búsqueda por palabras clave, resulta un baseline muy robusto, y los mejores resultados los dan métodos más caros (reranking).
- **Por qué importa:** recuerda que la búsqueda semántica no siempre gana: con nombres, códigos o términos exactos, las palabras clave pesan. Es el gancho hacia la búsqueda híbrida de la Clase 6.
- **Dónde aparece:** sección 8; Para ampliar.

#### Cohere Embed v4 en Amazon Bedrock
[Documentación de AWS](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v4.html) · Revisión: documentación

- **Qué dice:** el parámetro `input_type` es obligatorio y acepta `search_document`, `search_query`, `classification` y `clustering`; la dimensión de salida se puede elegir.
- **Por qué importa:** es el modelo que usa el notebook. Explica por qué el corpus se embebe con `search_document` y las consultas con `search_query`.
- **Dónde aparece:** sección 8; Para ampliar.

---

### 4. Vector stores

#### ChromaDB — configuración de colecciones
[Documentación](https://docs.trychroma.com/docs/collections/configure.md) · Revisión: documentación · Comprobado

- **Qué dice:** las métricas disponibles son L2 al cuadrado (por defecto), producto interno y coseno, y se fijan al crear la colección. El índice es HNSW o SPANN.
- **Por qué importa:** es la base de la "trampa" de la sección 2. Con `chromadb` 1.5.9 se comprobaron además tres comportamientos que la documentación no destaca: `get_or_create_collection` ignora una métrica distinta en una colección existente, `add` con un `id` repetido no actualiza, y un filtro que matchea pocos elementos devuelve menos de k.
- **Dónde aparece:** secciones 2, 4, 5 y 7.

#### ChromaDB — Search API
[Documentación de Chroma Cloud](https://docs.trychroma.com/cloud/search-api/overview.md) · Revisión: documentación

- **Qué dice:** `collection.search()` permite búsqueda por palabras clave (BM25, con vectores dispersos) y combinarla con la búsqueda densa mediante RRF. Según la documentación, está disponible solo en Chroma Cloud.
- **Por qué importa:** aclara qué ofrece Chroma para búsqueda por texto, y por qué en la versión local del curso solo está el filtro por contenido (`where_document`).
- **Dónde aparece:** sección 7 (tabla comparativa).

#### pgvector
[Paquete en PGXN](https://pgxn.org/dist/vector) · Revisión: documentación (réplicas del README)

- **Qué dice:** agrega a PostgreSQL un tipo de dato vector, operadores de distancia (`<->` L2, `<#>` producto interno negativo, `<=>` coseno) e índices HNSW e IVFFlat, con parámetros de recall como `hnsw.ef_search`.
- **Por qué importa:** muestra que la misma idea (índice HNSW) puede vivir dentro de la base relacional que una organización ya opera.
- **Dónde aparece:** sección 7; Para ampliar.

#### Búsqueda híbrida con PostgreSQL y pgvector
[Railway](https://docs.railway.com/guides/hybrid-search-postgres-pgvector) · [Tiger Data](https://www.tigerdata.com/docs/learn/tutorials/hybrid-search) · Revisión: terceros

- **Qué dicen:** cómo combinar la búsqueda de texto completo de PostgreSQL con la búsqueda vectorial de pgvector y fusionar los dos rankings con Reciprocal Rank Fusion. La guía de Railway usa la búsqueda de texto nativa de PostgreSQL; la de Tiger Data usa BM25 con extensiones propias.
- **Por qué importan:** respaldan la fila "búsqueda por texto" de pgvector en la tabla de la sección 7. Son guías de terceros, no documentación de pgvector.
- **Dónde aparece:** sección 7.

#### OpenSearch — motores y métodos k-NN
[Documentación](https://docs.opensearch.org/latest/mappings/supported-field-types/knn-methods-engines/) · Revisión: documentación

- **Qué dice:** la búsqueda k-NN usa los motores Faiss o Lucene (nmslib está deprecado), con métodos como HNSW e IVF, y varias métricas cuya disponibilidad depende del motor y la versión.
- **Por qué importa:** muestra un motor de búsqueda que combina vectores y palabras clave en un mismo sistema.
- **Dónde aparece:** sección 7; Para ampliar.

#### Amazon OpenSearch Service — k-NN, búsqueda vectorial y buenas prácticas
[k-NN](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/knn.html) · [Búsqueda vectorial](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/vector-search.html) · [Buenas prácticas](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/bp.html) · Revisión: documentación

- **Qué dicen:** la versión gestionada de OpenSearch en AWS ofrece búsqueda k-NN, búsqueda neural y búsqueda híbrida. Los índices se reparten en *shards* con réplicas, y los *snapshots* sirven de respaldo.
- **Por qué importa:** como el curso usa AWS Bedrock, es la opción gestionada más cercana a la infraestructura del curso.
- **Dónde aparece:** sección 7; Para ampliar.

---

### 5. Diagnóstico y operación

#### Carbonell y Goldstein — *Maximal Marginal Relevance* (SIGIR 1998)
[Registro](https://ir.webis.de/anthology/1998.sigirconf_conference-98.43/) · Revisión: abstract

- **Qué dice:** al reordenar resultados conviene combinar la relevancia para la consulta con la novedad respecto de lo ya elegido, para reducir la redundancia.
- **Por qué importa:** es la solución "fina" al problema de los chunks casi duplicados de la sección 9.2, más allá de deduplicar con un umbral.
- **Dónde aparece:** sección 9.2; Para ampliar.

#### Morris et al. — *Text Embeddings Reveal (Almost) As Much As Text* (EMNLP 2023)
[arXiv:2310.06816](https://arxiv.org/abs/2310.06816) · Revisión: abstract

- **Qué dice:** con su método (Vec2Text) reconstruyen exactamente el 92 % de textos de 32 tokens a partir de sus embeddings, y recuperan nombres completos de un dataset de notas clínicas. Concluyen que los embeddings deben tratarse como datos sensibles. Un estudio posterior revisa qué tan reproducibles son estos resultados.
- **Por qué importa:** desarma la idea de que guardar solo los vectores anonimiza. Para una fintech, implica aplicar a los embeddings los mismos controles de acceso, retención y borrado que al texto.
- **Dónde aparece:** sección 6.3; Para ampliar.

---

### 6. RAG y sus topologías

#### Lewis et al. — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020)
[arXiv:2005.11401](https://arxiv.org/abs/2005.11401) · Revisión: abstract

- **Qué dice:** combina un modelo generativo con una memoria externa, un índice denso de Wikipedia consultado con un recuperador neuronal, y mejora los resultados en preguntas de dominio abierto. El conocimiento se actualiza cambiando el índice, sin reentrenar.
- **Por qué importa:** es el paper que nombra RAG y conecta todo lo de la clase (el índice vectorial) con la generación.
- **Dónde aparece:** sección 13; Para ampliar.

#### Gao et al. — *Retrieval-Augmented Generation for Large Language Models: A Survey* (2023)
[arXiv:2312.10997](https://arxiv.org/abs/2312.10997) · Revisión: abstract

- **Qué dice:** ordena RAG en tres paradigmas, Naive, Advanced y Modular, y cubre recuperación, generación, aumentación y evaluación.
- **Por qué importa:** da el nombre de lo que se construye hoy (Naive RAG) y el mapa de lo que viene en las Clases 5 y 6.
- **Dónde aparece:** sección 13; Para ampliar.

#### Anthropic — *Building effective agents* (2024)
[Artículo](https://www.anthropic.com/engineering/building-effective-agents) · Revisión: fragmentos y resúmenes publicados

- **Qué dice:** distingue *workflows* (el camino está fijado en el código) de *agentes* (el modelo dirige su propio proceso), describe los patrones encadenamiento, ruteo, paralelización, orquestador-trabajadores y evaluador-optimizador, y recomienda empezar por la solución más simple.
- **Por qué importa:** da el vocabulario para ordenar las topologías de la sección 13 y el criterio para no agregar complejidad sin medir.
- **Dónde aparece:** sección 13; Para ampliar.

#### Ma et al. — *Query Rewriting for Retrieval-Augmented Large Language Models* (EMNLP 2023)
[arXiv:2305.14283](https://arxiv.org/abs/2305.14283) · Revisión: abstract

- **Qué dice:** propone *Rewrite-Retrieve-Read*: antes de buscar, se reescribe la consulta para acortar la distancia entre lo que pregunta el usuario y lo que dice el corpus.
- **Por qué importa:** es el ejemplo de encadenamiento: un paso previo a la misma búsqueda semántica. Se implementa en la Clase 5.
- **Dónde aparece:** sección 13.2.

#### Jeong et al. — *Adaptive-RAG* (NAACL 2024)
[arXiv:2403.14403](https://arxiv.org/abs/2403.14403) · Revisión: abstract

- **Qué dice:** un clasificador pequeño estima la complejidad de cada pregunta y elige entre no recuperar, recuperar una vez o recuperar de forma iterativa. Mejora precisión y eficiencia.
- **Por qué importa:** es el ejemplo de ruteo: no toda pregunta necesita la misma topología.
- **Dónde aparece:** sección 13.2.

#### Rackauckas — *RAG-Fusion* (2024)
[arXiv:2402.03367](https://arxiv.org/abs/2402.03367) · Revisión: abstract

- **Qué dice:** evalúa RAG-Fusion, un método popularizado por Adrian Raudaschl: genera varias consultas a partir de la original, busca con cada una y fusiona los resultados con Reciprocal Rank Fusion.
- **Por qué importa:** es el ejemplo de paralelización. Se implementa en la Clase 5 (multi-query), y RRF reaparece en la Clase 6.
- **Dónde aparece:** sección 13.2.

#### Yan et al. — *Corrective Retrieval Augmented Generation* (2024)
[arXiv:2401.15884](https://arxiv.org/abs/2401.15884) · Revisión: abstract

- **Qué dice:** un evaluador liviano juzga si los documentos recuperados son correctos, incorrectos o ambiguos, y según eso se refinan o se complementan con búsqueda web.
- **Por qué importa:** es el ejemplo de bucle con control de calidad. En la versión del apunte, la corrección vuelve a la misma búsqueda semántica con otra consulta.
- **Dónde aparece:** sección 13.2.

#### Trivedi et al. — *Interleaving Retrieval with Chain-of-Thought Reasoning* (IRCoT, ACL 2023)
[arXiv:2212.10509](https://arxiv.org/abs/2212.10509) · Revisión: abstract

- **Qué dice:** para preguntas de varios saltos, alterna pasos de razonamiento y recuperación, usando cada paso como nueva consulta. Mejora la recuperación hasta 21 puntos y la respuesta hasta 15 puntos en sus benchmarks, a costa de una llamada al modelo por paso.
- **Por qué importa:** es el ejemplo de búsqueda iterativa guiada por el razonamiento.
- **Dónde aparece:** sección 13.2.

#### Yao et al. — *ReAct* (ICLR 2023)
[arXiv:2210.03629](https://arxiv.org/abs/2210.03629) · Revisión: abstract

- **Qué dice:** el modelo intercala razonamiento y acciones (por ejemplo, consultar una API de búsqueda), y usa lo que observa para ajustar el plan.
- **Por qué importa:** es la base del RAG como agente: la búsqueda semántica pasa a ser una herramienta que el modelo decide cuándo usar. Es el tema de la Clase 7.
- **Dónde aparece:** sección 13.3.

#### Asai et al. — *Self-RAG* (2023)
[arXiv:2310.11511](https://arxiv.org/abs/2310.11511) · Revisión: abstract

- **Qué dice:** entrena un modelo para decidir cuándo recuperar y para criticar, con tokens especiales, si un pasaje es relevante y si su respuesta está sustentada.
- **Por qué importa:** muestra que la decisión de "cuándo buscar" puede vivir dentro del propio modelo, no solo en el código.
- **Dónde aparece:** sección 13.3.

#### Singh et al. — *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG* (2025)
[arXiv:2501.09136](https://arxiv.org/abs/2501.09136) · Revisión: abstract y resúmenes (la taxonomía viene de un resumen secundario)

- **Qué dice:** recorre la evolución de RAG hacia sistemas donde agentes manejan la recuperación, la validación y el uso de herramientas, con diseños de un agente, de varios y jerárquicos.
- **Por qué importa:** es el panorama de las topologías con agentes y varios agentes, que se ven en las Clases 7 y 8.
- **Dónde aparece:** sección 13.4.

---

### 7. Cursos

#### DeepLearning.AI — *Retrieval Augmented Generation (RAG)*
[Curso](https://learn.deeplearning.ai/courses/retrieval-augmented-generation/information) · Revisión: listado del curso

- **Qué es:** un curso que construye componentes de RAG de menor a mayor complejidad con datasets de distintos dominios.
- **Por qué importa:** es una ruta guiada para quien quiera practicar más allá del laboratorio.
- **Dónde aparece:** Para ampliar (introductorio).
