# Asistente de Compras Multimodal con RAG (Amazon AI)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![AI](https://img.shields.io/badge/GenAI-Gemini-orange)
![Framework](https://img.shields.io/badge/UI-Gradio-purple)

Este proyecto implementa un sistema avanzado de **Recuperación de Información Multimodal** y **Generación Aumentada por Recuperación (RAG)**. El sistema permite a los usuarios buscar productos en un inventario de Amazon utilizando tanto consultas de texto natural (Español/Inglés) como imágenes, proporcionando respuestas conversacionales fundamentadas en los datos recuperados.

---

## 🚀 Funcionalidades Principales

El proyecto integra múltiples etapas de un pipeline de IR (Information Retrieval) moderno:

### 1. Codificación e Indexación Multimodal
Se procesó un corpus de reseñas de Amazon (~34k registros) consolidándolos en productos únicos.
* **Embeddings de Imagen:** Utilizamos el modelo **CLIP (ViT-B-32)** para proyectar las imágenes de los productos en un espacio vectorial denso.
* **Embeddings de Texto:** Se utiliza un modelo CLIP Multilingüe para alinear consultas de texto en el mismo espacio vectorial.
* **Indexación:** Los vectores generados se indexan utilizando **FAISS (Facebook AI Similarity Search)** para una recuperación de similitud eficiente basada en producto punto (Inner Product).

### 2. Búsqueda Híbrida (Texto e Imagen)
El sistema soporta dos modalidades de entrada:
* **Texto-a-Producto:** El usuario describe lo que busca (ej. "tablet para niños"). El sistema traduce/codifica la consulta y recupera los vectores más cercanos.
* **Imagen-a-Producto:** El usuario sube una foto (ej. una pila AA). El sistema genera el embedding de la imagen y busca productos visualmente similares en el inventario.

### 3. Re-ranking (Reordenamiento)
Para mejorar la precisión de las consultas de texto, se implementó una etapa de re-ranking utilizando **Cross-Encoders (`ms-marco-MiniLM-L-6-v2`)**.
* Los Top-20 resultados de FAISS se re-evalúan comparando la consulta y el documento par-a-par, reordenándolos por relevancia semántica estricta.

### 4. RAG (Retrieval Augmented Generation)
Una vez recuperados los mejores productos (Top-5), se construye un contexto enriquecido que se envía a un **LLM (Google Gemini 2.0 Flash / Gemma)**.
* El modelo actúa como un "Vendedor Experto", explicando por qué los productos recuperados coinciden con la intención o la imagen del usuario.
* Incluye mecanismos de **Fallback** (Respaldo) para cambiar de modelo automáticamente si se agota la cuota de API.

### 5. Interfaz Conversacional (Gradio)
* **Memoria:** El chat mantiene el contexto de la conversación (Multi-turn conversation).
* **UI Moderna:** Interfaz desarrollada con Gradio, CSS personalizado, tipografía *Poppins*, modo oscuro y diseño responsivo.

---

## 📊 Sobre el Dataset

* **Fuente:** `Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv`
* **Procesamiento:** El dataset original contiene **34,660 reseñas**. Se realizó un proceso de limpieza y agregación por `ASIN` (Amazon Standard Identification Number), resultando en un inventario de **~70 productos únicos** con imágenes verificadas y reseñas concatenadas para el contexto.

---

## 🛠️ Instalación y Despliegue Local

Sigue estos pasos para ejecutar el proyecto en tu máquina:

### 1. Clonar el repositorio
```bash
git clone <URL_DE_TU_REPO>
cd amazon-rag-multimodal
```

### 2. Configurar entorno virtual
```bash
python -m venv venv
.\venv\Scripts\activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Descomprimir los datos
Para facilitar la transferencia en la clonación del repositorio, el dataset está comprimido en un archivo `.zip`
* Ve a la carpeta `data/`.
* Descomprime el archivo `.zip` en esa misma ubicación.
* Asegúrate de que el archivo `.csv` quede visible en `data/`.

### 5. Configurar API Key
Crea un archivo `.env` en la raíz del proyecto y agrega tu clave de Google AI Studio:
```bash
GOOGLE_API_KEY=tu_clave_aqui
```

### 6. Ejecutar
```bash
python main.py
```

El sistema descargará las imágenes para indexarlas (solo la primera vez tarda un poco) y lanzará la interfaz en http://127.0.0.1:7860.

## 🧠 Arquitectura de Modelos

| Componente | Modelo Utilizado | Función |
| :--- | :--- | :--- |
| **Visión Encoder** | clip-ViT-B-32 (OpenAI) | Entender imágenes subidas y del catálogo. |
| **Texto Encoder** | clip-ViT-B-32-multilingual-v1 | Entender consultas en Español/Inglés. |
| **Re-ranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 | Refinar la precisión de búsqueda textual. |
| **Generación** | Gemini 2.0 Flash / Gemma 3 | Generar respuestas en lenguaje natural. |
| **Vector DB** | FAISS (FlatIP) | Búsqueda de similitud de alta velocidad. |

---
## 👤 Autor
Proyecto desarrollado para la asignatura de Recuperación de Información - 2do Bimestre.

**Desarrollado por:** 
- [Ozzy Loachamín](https://github.com/OzzyJames11)
- [Nelson Casa](https://github.com/NelsonCasa12)



