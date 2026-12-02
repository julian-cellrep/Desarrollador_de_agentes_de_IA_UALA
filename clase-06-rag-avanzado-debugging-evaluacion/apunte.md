# Clase 6 — RAG avanzado y evaluación: apunte

*Desarrollador de Agentes de IA — Track Avanzado (Ualá) · ITBA Educación Ejecutiva*

Este apunte reúne la teoría de la clase y marca con **▶ Práctica** qué se ejercita en el notebook [`clase-06.ipynb`](clase-06.ipynb), que tiene la misma numeración de secciones.

**Convenciones.** Las notas marcadas **Criterio del curso** son recomendaciones del docente, no resultados de una fuente: tomalas como punto de partida. El [anexo de fuentes](#anexo-fuentes-y-por-qué-importan), al final, resume cada fuente citada, explica por qué importa para la clase y aclara cómo se revisó.

## De dónde venimos

La Clase 5 dejó un RAG **verificable**: prompt delimitado, abstención, citas, registro y un diagnóstico por etapa para cada consulta que falla. Pero diagnosticar caso por caso no alcanza para responder la pregunta que importa cuando se cambia algo: **¿mejoró?**

Barnett et al. lo dijeron con una lección que cerró la Clase 5: un sistema RAG solo se puede validar mientras opera, y su robustez se construye con el tiempo. Para eso hace falta **medir**: un conjunto fijo de preguntas, métricas que se puedan repetir, y una forma de decidir si una diferencia es real o ruido.

La clase tiene dos partes:

- **Parte 1 — Recuperación para corpus grandes** (secciones 1 a 3): recuperación jerárquica y GraphRAG, las dos técnicas que la Clase 5 dejó anunciadas.
- **Parte 2 — Evaluación** (secciones 4 a 11): dataset, métricas de recuperación y de generación, cuánto confiar en un juez automático, costo, errores por etapa, dos mejoras (búsqueda híbrida y reranking) y cómo comparar versiones.

```mermaid
flowchart LR
    D[("Dataset de evaluación<br/>preguntas + chunks esperados")] --> S["Sistema RAG<br/>(una versión)"]
    S --> MR["Métricas de recuperación<br/>hit rate, recall, MRR"]
    S --> MG["Métricas de generación<br/>fidelidad, relevancia, abstención"]
    S --> MC["Costo y latencia"]
    MR & MG & MC --> I["Informe de la versión"]
    I --> C{"¿La versión nueva<br/>mejora de verdad?"}
```

*El ciclo de evaluación: el mismo dataset y las mismas métricas para cada versión del sistema.*

En el lenguaje de topologías de la Clase 4, esta clase agrega el **evaluador**: un componente que juzga resultados. Primero lo usamos para medir; al final (sección 11.3) vemos que el mismo evaluador, puesto dentro del pipeline, da la topología de "evaluar y corregir".

### Mapa del apunte

| Sección (apunte y notebook) | Tema | Qué se practica |
|---|---|---|
| 1 | Punto de partida | El pipeline de la Clase 5 sobre el corpus de la clase |
| 2 | Recuperación jerárquica | Buscar primero el documento y después dentro de él |
| 3 | GraphRAG (complementario) | Grafo de entidades y expansión por vecinos |
| 4 | El dataset de evaluación | Dataset de la clase y carga del de la Clase 3 |
| 5 | Métricas de recuperación | Hit rate, recall, precision y MRR, global y por tipo |
| 6 | Métricas de generación | Fidelidad y relevancia al estilo RAGAS, y abstención |
| 7 | ¿Se puede confiar en el juez? | Acuerdo con etiquetas conocidas y sesgo de posición |
| 8 | Costo y latencia | Tokens y tiempos agregados |
| 9 | Errores por etapa | El diagnóstico de la Clase 5 sobre todo el dataset |
| 10 | Dos mejoras | Búsqueda híbrida (BM25 + RRF) y reranking |
| 11 | Comparar versiones | Informe antes y después con intervalo bootstrap |
| 12 | Laboratorio | Evaluar tu sistema y una mejora |

---

## Parte 1 — Recuperación para corpus grandes

## 1. Punto de partida

Reconstruimos el pipeline de la Clase 5 sobre el mismo corpus de 24 chunks de las Clases 4 y 5: colección en espacio coseno, `buscar` con umbral calibrado, prompt delimitado con abstención, presupuesto de contexto y registro. No hay nada nuevo en esta sección: es la versión **base** que vamos a medir y mejorar.

> **▶ Práctica** — notebook, sección 1: reconstruir el pipeline y responder una pregunta para confirmar que funciona.

---

## 2. Recuperación jerárquica

En un corpus chico, buscar directamente entre todos los chunks funciona. En un corpus grande, con cientos de documentos, un chunk de un documento equivocado puede parecerse lo suficiente a la consulta como para colarse en el top-k. La **recuperación jerárquica** busca en dos niveles:

1. primero elige los **documentos** más relevantes;
2. después busca **chunks** solo dentro de esos documentos, con el filtro de metadata de la Clase 4.

```mermaid
flowchart LR
    Q["Pregunta"] --> N1["Nivel 1: ¿qué documentos?<br/>búsqueda sobre representaciones de documento"]
    N1 --> N2["Nivel 2: ¿qué chunks?<br/>búsqueda filtrada por documento"]
    N2 --> R["Top-k de chunks"]
```

Para el nivel 1 hace falta una representación de cada documento. Las opciones van de lo simple (un embedding del documento completo o de su resumen) a lo elaborado. **RAPTOR** (Sarthi et al., 2024) construye un árbol: agrupa chunks parecidos, resume cada grupo con un LLM, vuelve a embeber los resúmenes y repite hasta arriba. En sus experimentos, buscar sobre todos los nodos del árbol a la vez (*collapsed tree*) funcionó mejor que recorrerlo nivel por nivel, y combinado con GPT-4 mejoró en 20 puntos de exactitud absoluta el mejor resultado previo en el benchmark QuALITY.

Cuándo conviene (*criterio del curso*): con corpus grandes y documentos bien delimitados por tema. Con 24 chunks es una demostración, no una mejora.

> **▶ Práctica** — notebook, sección 2: representar cada documento con un embedding de su texto completo, elegir el documento más cercano y buscar dentro de él. Comparar con la búsqueda directa.

---

## 3. GraphRAG (complementario)

Toda la recuperación vista hasta acá mide **similitud** entre la consulta y un chunk aislado. Eso falla en dos situaciones:

- cuando la respuesta requiere **combinar** chunks que no se parecen entre sí pero están conectados por una entidad en común;
- con preguntas **globales** sobre todo el corpus ("¿cuáles son los temas principales?"), que ningún chunk responde solo.

**GraphRAG** (Edge et al., 2024) construye un grafo de conocimiento durante la ingesta:

```mermaid
flowchart LR
    C["Chunks"] --> E["LLM extrae entidades<br/>y relaciones"]
    E --> G["Grafo de entidades"]
    G --> K["Detección de comunidades<br/>(Leiden, jerárquica)"]
    K --> S["Un resumen por comunidad<br/>(escrito por un LLM)"]
    S --> M["Pregunta global: respuesta parcial por resumen<br/>y combinación final (map-reduce)"]
```

El paper lo plantea como un problema de **resumen enfocado en la consulta**, no de recuperación, y reporta mejoras sustanciales en lo completas y diversas que son las respuestas a preguntas globales frente a la búsqueda vectorial. El costo es alto: un LLM tiene que procesar todo el corpus durante la ingesta.

En el notebook usamos una versión mínima de la idea: un grafo entidad → chunks y **expansión por vecinos** (a los chunks recuperados se suman los que comparten entidades con ellos), para preguntas que cruzan documentos.

Cuándo conviene (*criterio del curso*): corpus muy relacionales y preguntas globales o de varios saltos. Para preguntas puntuales sobre documentación, el costo rara vez se justifica.

> **▶ Práctica** — notebook, sección 3: extraer entidades de cada chunk con una sola llamada al modelo, armar el grafo y expandir una búsqueda por entidades compartidas.

---

## Parte 2 — Evaluación

## 4. El dataset de evaluación

Sin un conjunto fijo de preguntas, "mejoró" es una impresión: cambiás algo, probás dos o tres preguntas, parece mejor, y seguís. Un **dataset de evaluación** permite comparar versiones de forma repetible.

Cada caso tiene, como mínimo:

| Campo | Para qué |
|---|---|
| `pregunta` | Lo que se le pregunta al sistema |
| `chunks_relevantes` | Los chunks que **deberían** recuperarse (vacío si no hay respuesta en el corpus) |
| `tipo` | `single-chunk`, `multi-chunk` o `fuera-de-dominio` |
| `debe_responder` | Si se espera una respuesta o la abstención |

Los tres tipos miden cosas distintas:

| Tipo | Qué mide mejor |
|---|---|
| Single-chunk | Si la recuperación trae *el* chunk correcto, y qué tan arriba |
| Multi-chunk | Si trae *todos* los chunks necesarios |
| Fuera de dominio | Si el sistema se abstiene en lugar de inventar |

### 4.1 No empezamos de cero

En la Clase 3, el chunking con LLM generó, junto con los chunks, preguntas single-chunk y multi-chunk con los `chunk_id` necesarios. Ese archivo (`dataset_evaluacion_generado.json`) es el **punto de partida** del dataset de tu corpus.

### 4.2 Curarlo antes de confiar en él

Un dataset generado por un modelo tiene sesgos conocidos (*criterio del curso*, a partir de lo visto en la Clase 3):

1. **Revisá a mano una muestra**: ¿la pregunta se responde con los chunks indicados?, ¿en las multi-chunk hacen falta *todos*?
2. **Reescribí las preguntas que copian frases del chunk**: inflan el hit rate, porque la búsqueda las encuentra por coincidencia de palabras.
3. **Agregá casos fuera de dominio**: el generador no los produce.
4. **Agregá preguntas reales** de usuarios o del equipo, con el vocabulario que usan de verdad.
5. **Congelalo**: todas las comparaciones tienen que correr sobre exactamente el mismo dataset.

> **▶ Práctica** — notebook, sección 4: el dataset de la clase (single-chunk, multi-chunk y fuera de dominio sobre el corpus de 24 chunks) y cómo cargar el de la Clase 3 para el laboratorio.

---

## 5. Métricas de recuperación

Para cada pregunta con chunks esperados se compara lo recuperado (top-k) con lo esperado:

| Métrica | Pregunta que responde | Cálculo por pregunta |
|---|---|---|
| **Hit rate@k** | ¿Llegó al menos un chunk esperado? | 1 si alguno está en el top-k, 0 si no |
| **Recall@k** | ¿Qué fracción de los esperados llegó? | esperados recuperados / esperados |
| **Precision@k** | ¿Qué fracción de lo recuperado era esperado? | esperados recuperados / k |
| **MRR** | ¿Qué tan arriba apareció el primero correcto? | 1 / posición del primer esperado (0 si no aparece) |

Cada métrica se promedia sobre las preguntas. Notá que miden cosas distintas: un sistema puede tener hit rate alto y recall bajo (trae *un* chunk correcto pero no los demás), o recall alto y precision baja (trae todo lo necesario, pero con ruido).

**Por tipo de pregunta.** Promediar todo junto esconde información. Conviene reportar hit rate y MRR sobre las single-chunk, y recall sobre las multi-chunk: así se ve **qué clase de pregunta** falla.

Los benchmarks de recuperación suelen usar otras métricas de ranking, como **nDCG@10** en BEIR (Thakur et al., 2021), que tiene en cuenta la posición de todos los relevantes. Para un dataset propio y chico, las cuatro de la tabla alcanzan y se interpretan más fácil (*criterio del curso*).

> **▶ Práctica** — notebook, sección 5: calcular las cuatro métricas con k = 3, global y por tipo, y ver qué pasa con k = 1 y k = 5.

---

## 6. Métricas de generación

Que la recuperación traiga lo correcto no garantiza una buena respuesta. Para la generación se miden tres cosas.

### 6.1 Fidelidad y relevancia, al estilo RAGAS

**RAGAS** (Es et al.) propone métricas que no necesitan una respuesta de referencia escrita por humanos. Sus definiciones:

- **Fidelidad** (*faithfulness*): ¿lo que dice la respuesta está en el contexto? Un LLM descompone la respuesta en **afirmaciones**, y otro paso verifica cada una contra el contexto (sí o no). El puntaje es la fracción de afirmaciones sostenidas: $F = |V| / |S|$, donde $V$ son las verificadas y $S$ todas.
- **Relevancia de la respuesta** (*answer relevance*): ¿la respuesta contesta la pregunta? El LLM genera, **a partir de la respuesta sola**, varias preguntas posibles; se calcula la similitud coseno de cada una con la pregunta original y se promedia. Una respuesta evasiva o incompleta genera preguntas que no se parecen a la original. No mide si la respuesta es correcta.
- **Relevancia del contexto** (*context relevance*): ¿el contexto recuperado contiene solo lo necesario? El LLM extrae del contexto las oraciones imprescindibles; el puntaje es esa cantidad sobre el total de oraciones.

![Gráfico de barras: acuerdo con anotadores humanos de RAGAS, GPT Score y GPT Ranking en tres métricas](img/ragas-acuerdo.svg)

*Figura 1. Acuerdo con anotadores humanos en comparaciones de a pares (WikiEval, unos 50 casos). Datos: Es et al., Tabla 1.*

¿Sirven? Los autores armaron un dataset propio (WikiEval, a partir de 50 páginas de Wikipedia) con anotaciones humanas, y midieron cuántas veces cada método elegía la misma respuesta que los anotadores. RAGAS acordó en el 95 % de los casos para fidelidad, el 78 % para relevancia de la respuesta y el 70 % para relevancia del contexto, por encima de pedirle a ChatGPT un puntaje directo (Figura 1). La relevancia del contexto fue la más difícil.

En el notebook implementamos fidelidad y relevancia **a mano**, siguiendo esas definiciones, para que se vea qué mide cada número. La librería `ragas` las ofrece listas para usar (sección complementaria del notebook); su interfaz cambia bastante entre versiones, así que conviene fijar la versión. Con Bedrock necesita un ajuste, que el notebook muestra.

### 6.2 Abstención

Las preguntas fuera de dominio se evalúan aparte: el resultado correcto es el mensaje de "no encontré evidencia". Y al revés: si el sistema se abstiene en una pregunta que **sí** tiene respuesta, es un error (un falso negativo, como el de la falla de contexto de la Clase 5). Se reportan las dos tasas: abstenciones correctas sobre las preguntas fuera de dominio, y abstenciones indebidas sobre las que tienen respuesta. Es la medición que propone UAEval4RAG (Clase 5).

> **▶ Práctica** — notebook, sección 6: implementar fidelidad (afirmaciones y verificación) y relevancia (preguntas generadas y similitud), correrlas sobre el dataset, y medir la abstención. La librería `ragas`, como complemento.

---

## 7. ¿Se puede confiar en el juez?

Las métricas de la sección 6 usan un LLM como **juez** (*LLM-as-a-Judge*). Antes de confiar en sus números, hay que saber cuánto se equivoca.

![Dos gráficos: acuerdo del juez GPT-4 con humanos comparado con el acuerdo entre humanos, y consistencia de tres jueces al invertir el orden de las respuestas](img/juez-acuerdo-sesgos.svg)

*Figura 2. Izquierda: acuerdo con las preferencias humanas, con y sin contar empates. Derecha: consistencia al invertir el orden de dos respuestas. Datos: Zheng et al., Tablas 2 y 5; modelos de 2023.*

Zheng et al. (2023) estudiaron jueces LLM comparando respuestas de a pares:

- **Acuerdo.** GPT-4 como juez acordó con las preferencias humanas en el 85 % de los casos sin contar empates, **más** que el acuerdo entre dos humanos (81 %). Contando los empates, los dos acuerdos bajan a 66 % y 63 %. El juez es tan consistente como una persona, no infalible.
- **Sesgo de posición.** Al invertir el orden de las dos respuestas, solo GPT-4 mantuvo el veredicto en más del 60 % de los casos (65 %); los demás jueces tendían a preferir la primera. Wang et al. (2023) mostraron el extremo: cambiando solo el orden, un modelo chico "le ganó" a ChatGPT en 66 de 80 preguntas.
- **Sesgo de verbosidad.** Ante una respuesta inflada con repeticiones, Claude-v1 y GPT-3.5 cayeron en la trampa en el 91 % de los casos; GPT-4, en el 9 %.
- **Autopreferencia.** Los jueces parecían favorecer respuestas de su propio modelo, aunque los autores aclaran que su estudio no alcanza para confirmarlo.

Mitigaciones con respaldo en esos trabajos:

- **Invertir el orden** y solo aceptar una preferencia si se mantiene en los dos órdenes (si no, empate).
- **Ejemplos** en el prompt del juez: en Zheng et al. subieron la consistencia de GPT-4 del 65 % al 77,5 %, a cambio de un prompt unas cuatro veces más caro.
- **Darle una referencia**: en preguntas de matemática, las fallas del juez bajaron del 70 % al 15 % cuando se le dio la respuesta correcta para comparar.
- **Validar con humanos**: etiquetar a mano una muestra y medir el acuerdo. ARES (Saad-Falcon et al., 2024) formaliza esta idea: entrena jueces livianos con datos sintéticos y usa unas 150 anotaciones humanas o más para corregir sus errores y dar intervalos de confianza.

Para tu sistema (*criterio del curso*): usá el juez para iterar rápido, y validalo con una muestra etiquetada a mano antes de tomar decisiones con sus números. Si el juez y el sistema evaluado son el mismo modelo, tenelo en cuenta.

> **▶ Práctica** — notebook, sección 7: medir el acuerdo del juez de fidelidad con casos cuya respuesta correcta conocemos, y comprobar el sesgo de posición de un juez de a pares invirtiendo el orden.

---

## 8. Costo y latencia

Una mejora que sube la calidad pero duplica la latencia o el costo puede no valer la pena. Por eso cada versión se reporta también con:

- **tokens de entrada y de salida** por pregunta (el costo se obtiene multiplicando por el precio vigente de tu proveedor);
- **llamadas al modelo** por pregunta (query rewriting, multi-query y reranking agregan llamadas);
- **latencia** promedio y, en producción, también la de los casos lentos (por ejemplo, el percentil 95).

El registro de la Clase 5 ya guarda tokens y latencia por consulta: alcanza con agregarlos.

> **▶ Práctica** — notebook, sección 8: tokens y latencia agregados de la corrida sobre el dataset.

---

## 9. Errores por etapa

El diagnóstico por etapa de la Clase 5 se aplicó a una consulta por vez. Sobre el dataset, se aplica a **todas** las preguntas que fallan y se cuentan: ¿cuántas son de recuperación?, ¿cuántas de contexto?, ¿cuántas de generación?

Ese recuento dice dónde invertir. Si la mayoría de las fallas son de recuperación, mejorar el prompt no va a mover las métricas; si son de contexto, quizás el umbral está demasiado alto. En el notebook, por ejemplo, casi todas las fallas resultan ser de **generación** (respuestas que agregan lo que no está en la evidencia, o abstenciones indebidas), aunque la recuperación es casi perfecta: mejorar la búsqueda no las arreglaría. Los siete puntos de falla de Barnett et al. (Clase 5) dan nombres a cada caso.

> **▶ Práctica** — notebook, sección 9: clasificar por etapa todas las preguntas del dataset que fallan.

---

## 10. Dos mejoras

Con el sistema medido, ahora sí tiene sentido mejorarlo. Dos técnicas, cada una con su justificación.

### 10.1 Búsqueda híbrida: palabras clave + semántica

La búsqueda semántica entiende sinónimos y paráfrasis, pero puede fallar con **términos exactos**: códigos de producto, nombres de parámetros, siglas. La búsqueda por **palabras clave** hace lo contrario.

![Gráfico de barras: nDCG@10 de BM25, DPR, TAS-B y BM25 con reranking en seis datasets de BEIR](img/beir-bm25-vs-densos.svg)

*Figura 3. Rendimiento fuera de dominio (nDCG@10) en seis datasets de BEIR. Datos: Thakur et al., Tabla 2. En NQ, DPR fue entrenado con ese dataset: no es una comparación fuera de dominio.*

BEIR (Thakur et al., 2021) evaluó recuperadores en dominios distintos de los que se entrenaron. **BM25**, la búsqueda clásica por palabras clave, resultó un baseline muy robusto: en promedio, el recuperador denso DPR rindió un 47,7 % menos que BM25 y TAS-B un 2,8 % menos (Figura 3). Ninguna de las dos estrategias gana siempre: por eso se combinan.

**BM25** puntúa un documento $d$ para una consulta $q$ sumando, por cada término de la consulta:

$$\text{BM25}(d, q) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t,d)\,(k_1 + 1)}{f(t,d) + k_1 \left(1 - b + b \frac{|d|}{\text{avgdl}}\right)}$$

donde $f(t,d)$ es cuántas veces aparece el término en el documento, $|d|$ su largo y avgdl el largo promedio. $k_1$ controla cuánto pesa repetir un término (con rendimientos decrecientes) y $b$ cuánto se penaliza un documento largo. La librería `rank_bm25` que usa el notebook implementa exactamente esa fórmula, con $k_1 = 1{,}5$ y $b = 0{,}75$ por defecto; BEIR usó $k_1 = 0{,}9$ y $b = 0{,}4$.

Para **combinar** el ranking semántico y el de BM25 se usa **Reciprocal Rank Fusion** (Cormack et al., 2009), la misma fusión que multi-query en la Clase 5:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + r(d)}$$

con $k = 60$, el valor que los autores fijaron en una prueba piloto y encontraron casi óptimo, aunque "no crítico". La constante mitiga el peso de los primeros puestos de un ranking aislado. RRF solo usa **posiciones**, así que no hace falta normalizar puntajes que vienen en escalas distintas.

```mermaid
flowchart LR
    Q["Pregunta"] --> S[("Búsqueda semántica")]
    Q --> B["BM25 (palabras clave)"]
    S --> F["Fusión RRF<br/>(por posiciones)"]
    B --> F
    F --> R["Ranking combinado"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class S ret
```

### 10.2 Reranking

La búsqueda semántica compara la consulta y cada chunk **por separado**: los embebe por su lado y mide la distancia. Un **reranker** recibe la consulta y el chunk **juntos** y estima su relevancia; es más preciso, pero mucho más caro, así que se aplica solo a unos pocos candidatos:

```mermaid
flowchart LR
    Q["Pregunta"] --> R1[("Búsqueda semántica<br/>top-20, barata")]
    R1 --> R2["Reranker<br/>consulta + chunk juntos"]
    R2 --> T["Top-3 reordenado"]
    classDef ret fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    class R1 ret
```

En BEIR, BM25 seguido de un reranker de este tipo (BM25+CE) rindió en promedio un 11 % más que BM25 solo (Figura 3). En Bedrock, el reranking se hace con la operación `Rerank` del cliente `bedrock-agent-runtime`, con modelos como **Cohere Rerank 3.5** (`cohere.rerank-v3-5:0`, disponible en us-east-1): se le pasa la consulta y los textos candidatos, y devuelve el índice y un puntaje de relevancia por candidato.

Las dos mejoras cuestan: la híbrida casi nada (BM25 es barato), el reranking una llamada extra por pregunta. Por eso se miden.

Y no siempre mejoran. En el notebook, con preguntas redactadas como las haría un usuario, el reranking mejora la recuperación y la búsqueda híbrida la **empeora**: BM25 agrega ruido cuando la consulta casi no comparte palabras con el corpus. La híbrida rinde con términos exactos (códigos, nombres de parámetros); con lenguaje coloquial, no. Ninguna mejora es universal.

> **▶ Práctica** — notebook, sección 10: búsqueda híbrida con BM25 y RRF, y reranking con Cohere Rerank 3.5 en Bedrock, cada una medida con las métricas de la sección 5.

---

## 11. Comparar versiones

### 11.1 Una cosa por vez

El patrón (*criterio del curso*): medir la versión base, cambiar **una sola cosa**, volver a medir sobre el mismo dataset, y comparar calidad, costo y latencia juntos. Si se cambian dos cosas a la vez, no se sabe cuál produjo el efecto.

### 11.2 ¿La diferencia es real o es ruido?

Con 20 preguntas, que el hit rate pase de 0,85 a 0,90 puede ser una sola pregunta. Para saber cuánto confiar en una diferencia se usa el **bootstrap**:

![Esquema del bootstrap: del dataset se sacan muchas muestras con reemplazo, en cada una se calcula la diferencia entre versiones, y con esas diferencias se arma un intervalo](img/bootstrap.svg)

*Figura 4. El bootstrap pareado para comparar dos versiones (esquema).*

1. Se toman, **con reemplazo**, tantas preguntas como tiene el dataset (algunas se repiten, otras quedan afuera).
2. Sobre esa muestra se calcula la diferencia de la métrica entre las dos versiones, **pregunta por pregunta** (por eso se llama pareado).
3. Se repite muchas veces (por ejemplo, 2.000) y se toma el intervalo que deja afuera el 2,5 % más bajo y el 2,5 % más alto: es un intervalo del 95 % para la diferencia.

Si el intervalo **incluye el cero**, con ese dataset no se puede afirmar que una versión sea mejor que la otra. La salida no es forzar la conclusión, sino **agregar preguntas**: el intervalo se achica a medida que crece el dataset. El bootstrap se usa en la evaluación de recuperación de información para analizar métricas y diferencias entre sistemas (por ejemplo, Sakai, 2006).

### 11.3 De medir a corregir

El mismo juez que mide puede ir **dentro** del pipeline: después de recuperar, un evaluador decide si la evidencia alcanza y, si no, se reformula y se vuelve a buscar. Es la topología "evaluar y corregir" de la Clase 4 (Corrective RAG). Cuesta llamadas extra en cada pregunta, y conviene evaluarla con el mismo procedimiento de esta sección antes de adoptarla.

> **▶ Práctica** — notebook, sección 11: informe de la versión base, la híbrida y la de reranking, con el intervalo bootstrap de la diferencia de hit rate.

---

## 12. Laboratorio: evaluar tu sistema

Sobre **tu corpus** y tu pipeline de la Clase 5:

1. Partí del dataset generado en la Clase 3. Curalo (sección 4.2) hasta tener al menos 20 preguntas, con single-chunk, multi-chunk y al menos 3 fuera de dominio. Congelalo.
2. Medí la versión base: métricas de recuperación (global y por tipo), fidelidad, relevancia, abstención, tokens y latencia.
3. Validá el juez de fidelidad con al menos 10 respuestas que revises a mano.
4. Clasificá por etapa las preguntas que fallan.
5. Elegí **una** mejora justificada por ese recuento (híbrida, reranking, ajuste de k o de umbral, query rewriting) y volvé a medir.
6. Armá el informe antes y después, con el intervalo bootstrap de la diferencia.

**Criterio de éxito:**

- Cada métrica tiene un número, no una impresión.
- El informe muestra calidad, costo y latencia juntos.
- Dice explícitamente si el intervalo de la diferencia incluye el cero, y qué implica.
- La mejora elegida está justificada por el análisis de errores por etapa.

---

## Errores comunes (checklist rápido)

- [ ] Cambiar el dataset entre una medición y otra.
- [ ] Usar el dataset generado sin curarlo.
- [ ] Reportar solo el promedio y no mirar por tipo de pregunta.
- [ ] Confiar en el juez sin haberlo validado con una muestra etiquetada.
- [ ] Comparar de a pares sin invertir el orden de las respuestas.
- [ ] Cambiar dos cosas a la vez y atribuirle el efecto a una.
- [ ] Declarar una mejora sin mirar costo y latencia.
- [ ] Declarar una mejora cuando el intervalo de la diferencia incluye el cero.

## Para autoevaluarte

1. ¿Por qué hacen falta tres tipos de pregunta en el dataset?
2. Un sistema tiene hit rate 0,95 y recall 0,60 en las multi-chunk. ¿Qué está pasando?
3. ¿Qué mide la fidelidad de RAGAS y cómo se calcula?
4. ¿Por qué la relevancia de la respuesta de RAGAS no dice si la respuesta es correcta?
5. ¿Qué es el sesgo de posición de un juez y cómo se mitiga?
6. ¿Por qué BM25 sigue siendo útil si hay embeddings?
7. ¿Qué ventaja tiene RRF frente a sumar los puntajes de dos buscadores?
8. El intervalo bootstrap de la diferencia de hit rate entre dos versiones va de −0,05 a +0,15. ¿Qué concluís?

<details>
<summary>Respuestas orientativas</summary>

1. Single-chunk mide si llega el chunk correcto y qué tan arriba; multi-chunk, si llegan todos los necesarios; fuera de dominio, si el sistema se abstiene.
2. Casi siempre llega *algún* chunk correcto, pero faltan otros necesarios: las respuestas pueden quedar incompletas. Conviene subir k o probar multi-query o búsqueda híbrida.
3. Si lo que dice la respuesta está en el contexto: se descompone la respuesta en afirmaciones, se verifica cada una contra el contexto, y el puntaje es la fracción verificada.
4. Porque compara la pregunta original con preguntas generadas desde la respuesta: mide si la respuesta apunta a lo que se preguntó, no si es verdadera.
5. Preferir una respuesta por su lugar (por ejemplo, la primera). Se mitiga evaluando en los dos órdenes y aceptando la preferencia solo si se mantiene.
6. Porque encuentra términos exactos que la búsqueda semántica puede perder, y es robusto fuera de dominio (BEIR). Por eso se combinan.
7. Usa solo posiciones, así que no hace falta normalizar puntajes que vienen en escalas distintas.
8. Que con ese dataset no se puede afirmar que la versión nueva sea mejor: el intervalo incluye el cero. Hace falta un dataset más grande.
</details>

## Glosario

| Término | Significado |
|---|---|
| **Dataset de evaluación** | Conjunto fijo de preguntas con lo que se espera de cada una. |
| **Hit rate@k** | Fracción de preguntas en las que llegó al menos un chunk esperado al top-k. |
| **Recall@k** | Fracción de los chunks esperados que llegaron al top-k. |
| **MRR** | Promedio de 1 / posición del primer chunk correcto. |
| **Fidelidad** | Fracción de las afirmaciones de la respuesta que están sostenidas por el contexto. |
| **LLM-as-a-Judge** | Usar un modelo para evaluar respuestas. |
| **Sesgo de posición** | Tendencia de un juez a preferir una respuesta por el lugar en que aparece. |
| **BM25** | Puntaje clásico de búsqueda por palabras clave. |
| **Búsqueda híbrida** | Combinar búsqueda por palabras clave y semántica. |
| **Reranker** | Modelo que reordena candidatos evaluando consulta y texto juntos. |
| **Bootstrap** | Remuestreo con reemplazo para estimar la incertidumbre de una métrica. |

## Para ampliar

Para saber qué aporta cada lectura antes de elegirla, ver el [anexo de fuentes](#anexo-fuentes-y-por-qué-importan).

**Introductorio**

- Es et al., [*RAGAS*](https://arxiv.org/abs/2309.15217): las métricas de la sección 6, explicadas por sus autores.
- Zheng et al., [*Judging LLM-as-a-Judge*](https://arxiv.org/abs/2306.05685): qué tan bien juzga un modelo y en qué se equivoca.

**Intermedio**

- Thakur et al., [*BEIR*](https://arxiv.org/abs/2104.08663); Cormack et al., [*Reciprocal Rank Fusion*](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf).
- AWS, [reranking en Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/rerank.html).
- Saad-Falcon et al., [*ARES*](https://arxiv.org/abs/2311.09476).

**Avanzado**

- Sarthi et al., [*RAPTOR*](https://arxiv.org/abs/2401.18059); Edge et al., [*GraphRAG*](https://arxiv.org/abs/2404.16130).
- Wang et al., [*Large Language Models are not Fair Evaluators*](https://arxiv.org/abs/2305.17926).
- Sakai, [*Evaluating evaluation metrics based on the bootstrap*](https://ir.webis.de/anthology/2006.sigirconf_conference-2006.69) (SIGIR 2006).

---

## Anexo: fuentes y por qué importan

Cada entrada indica cómo se revisó:

- **Leída**: se leyó la fuente primaria y lo citado sale de su texto.
- **Abstract leído**: se leyó el abstract en la página del paper; el resto, no.
- **Código**: se verificó en el código de la librería instalada.
- **Referencia bibliográfica**: solo se verificaron los datos de la publicación.

### 1. Recuperación para corpus grandes

#### Sarthi et al. — *RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval* (2024)
[arXiv:2401.18059](https://arxiv.org/abs/2401.18059) · Revisión: leída (método y primeros resultados)

- **Qué dice:** construye un árbol embebiendo, agrupando y resumiendo chunks de forma recursiva; buscar sobre todos los nodos a la vez (*collapsed tree*) funcionó mejor que recorrerlo por niveles; con GPT-4 mejora en 20 puntos absolutos el mejor resultado previo en QuALITY.
- **Por qué importa:** es la versión elaborada de la recuperación jerárquica de la sección 2.
- **Dónde aparece:** sección 2.

#### Edge et al. — *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* (Microsoft, 2024)
[arXiv:2404.16130](https://arxiv.org/abs/2404.16130) · Revisión: leída (método); resultados, abstract leído

- **Qué dice:** la búsqueda vectorial falla en preguntas globales sobre todo el corpus; propone extraer un grafo de entidades con un LLM, detectar comunidades, resumirlas y responder con map-reduce sobre esos resúmenes; reporta mejoras sustanciales en lo completas y diversas que son las respuestas.
- **Por qué importa:** muestra cuándo la similitud entre chunks no alcanza, y cuánto cuesta la alternativa.
- **Dónde aparece:** sección 3.

### 2. Métricas y jueces

#### Es et al. — *Ragas: Automated Evaluation of Retrieval Augmented Generation*
[arXiv:2309.15217](https://arxiv.org/abs/2309.15217) · Revisión: leída

- **Qué dice:** define fidelidad, relevancia de la respuesta y relevancia del contexto sin necesitar respuestas de referencia; en su dataset WikiEval, sus métricas acuerdan con anotadores humanos en el 95 %, 78 % y 70 % de las comparaciones, por encima de pedirle a ChatGPT un puntaje.
- **Por qué importa:** es la base de las métricas de generación del notebook.
- **Dónde aparece:** sección 6.1 y Figura 1.

#### Saad-Falcon et al. — *ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems* (NAACL 2024)
[arXiv:2311.09476](https://arxiv.org/abs/2311.09476) · Revisión: leída (método)

- **Qué dice:** evalúa relevancia del contexto, fidelidad y relevancia de la respuesta con jueces livianos entrenados con datos sintéticos, y usa unas 150 anotaciones humanas o más para corregir sus errores y dar intervalos de confianza.
- **Por qué importa:** muestra cómo combinar un juez automático con una muestra humana chica.
- **Dónde aparece:** sección 7.

#### Zheng et al. — *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023)
[arXiv:2306.05685](https://arxiv.org/abs/2306.05685) · Revisión: leída (secciones 3 y 4)

- **Qué dice:** GPT-4 como juez acuerda con humanos en el 85 % de las comparaciones sin empates, más que dos humanos entre sí (81 %); identifica sesgos de posición, verbosidad y autopreferencia, y propone mitigaciones (invertir el orden, ejemplos, referencias).
- **Por qué importa:** da los números para decidir cuánto confiar en un juez y cómo usarlo.
- **Dónde aparece:** sección 7 y Figura 2.

#### Wang et al. — *Large Language Models are not Fair Evaluators* (2023)
[arXiv:2305.17926](https://arxiv.org/abs/2305.17926) · Revisión: abstract leído

- **Qué dice:** el ranking de un juez se puede manipular cambiando solo el orden de las respuestas; propone generar evidencia antes del puntaje, promediar sobre órdenes y pedir ayuda humana en los casos difíciles.
- **Por qué importa:** muestra el sesgo de posición en su forma extrema.
- **Dónde aparece:** sección 7.

### 3. Búsqueda híbrida y reranking

#### Thakur et al. — *BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models* (2021)
[arXiv:2104.08663](https://arxiv.org/abs/2104.08663) · Revisión: leída (Tabla 2)

- **Qué dice:** fuera de dominio, BM25 es un baseline muy robusto; en promedio, DPR rinde 47,7 % menos y TAS-B 2,8 % menos que BM25, y BM25 con reranking, 11 % más.
- **Por qué importa:** justifica combinar palabras clave y semántica, y aplicar reranking.
- **Dónde aparece:** sección 10 y Figura 3.

#### Cormack, Clarke y Büttcher — *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* (SIGIR 2009)
[PDF](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) · Revisión: leída

- **Qué dice:** la fórmula de RRF, con k = 60 fijado en una prueba piloto y descripto como casi óptimo pero no crítico; supera a cada sistema individual y a otros métodos de fusión.
- **Por qué importa:** es la fusión de la búsqueda híbrida (y de multi-query, en la Clase 5).
- **Dónde aparece:** sección 10.1.

#### `rank_bm25` (librería de Python)
Versión 0.2.2 · Revisión: código

- **Qué es:** la implementación de BM25 que usa el notebook (`BM25Okapi`), con $k_1 = 1{,}5$ y $b = 0{,}75$ por defecto.
- **Por qué importa:** la fórmula de la sección 10.1 es la que corre en el notebook.
- **Dónde aparece:** sección 10.1.

#### AWS — Reranking en Amazon Bedrock
[Guía](https://docs.aws.amazon.com/bedrock/latest/userguide/rerank.html) · [API `Rerank`](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html) · Revisión: leída

- **Qué dice:** la operación `Rerank` del cliente `bedrock-agent-runtime` recibe una consulta y hasta 1.000 textos, y devuelve índice y puntaje de relevancia; Cohere Rerank 3.5 está disponible en us-east-1.
- **Por qué importa:** es la API del reranking del notebook.
- **Dónde aparece:** sección 10.2.

### 4. Comparación de versiones

#### Sakai — *Evaluating evaluation metrics based on the bootstrap* (SIGIR 2006)
[Registro](https://ir.webis.de/anthology/2006.sigirconf_conference-2006.69) · Revisión: referencia bibliográfica

- **Qué es:** un trabajo que aplica el bootstrap a la evaluación de métricas de recuperación de información.
- **Por qué importa:** muestra que el bootstrap es una herramienta establecida en el área; el procedimiento del apunte es el bootstrap pareado estándar.
- **Dónde aparece:** sección 11.2.

### 5. De clases anteriores

- **Barnett et al.** (*Seven Failure Points*), **UAEval4RAG** y **Corrective RAG**: ver los anexos de las Clases 4 y 5.
