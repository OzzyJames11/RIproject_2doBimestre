import os
import gradio as gr
import google.generativeai as genai
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
from dotenv import load_dotenv
import requests
from PIL import Image
from io import BytesIO
from tqdm import tqdm

# --- IMPORTACIÓN DE MÓDULOS PROPIOS (Compartidos) ---
import ui_assets
import utils

# ==========================================
# 1. CONFIGURACIÓN INICIAL
# ==========================================
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise ValueError("❌ No se encontró la API Key. Revisa tu archivo .env")

genai.configure(api_key=API_KEY)

# Configuración de Rutas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv")
LOGO_PATH = os.path.join(BASE_DIR, "assets", "logo_V3.png")
SLOGAN = "Tu Asistente de Compras Inteligente en Amazon"

# ==========================================
# 2. CARGA DE MODELOS Y DATOS
# ==========================================
print("⏳ Cargando modelos de IA...")
text_model = SentenceTransformer('sentence-transformers/clip-ViT-B-32-multilingual-v1')
img_model = SentenceTransformer('clip-ViT-B-32')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ No encuentro el CSV en: {DATA_PATH}")

df_full = pd.read_csv(DATA_PATH, low_memory=False)

# Preprocesamiento (Agrupación por Producto)
def aggregate_product(x):
    img_url = None
    if 'imageURLs' in x.columns:
        valid_imgs = x['imageURLs'].dropna()
        if not valid_imgs.empty:
            img_url = valid_imgs.iloc[0].split(',')[0]
    return pd.Series({
        'name': x['name'].iloc[0] if 'name' in x.columns else "Sin nombre",
        'categories': x['categories'].iloc[0] if 'categories' in x.columns else "General",
        'image_url': img_url,
        'combined_text': " ".join([str(r) for r in x['reviews.text'].head(5) if pd.notna(r)])
    })

print("📊 Procesando inventario...")
products_df = df_full.groupby('asins').apply(aggregate_product, include_groups=False).reset_index()
final_df = products_df.dropna(subset=['image_url']).reset_index(drop=True)

# ==========================================
# 3. INDEXACIÓN VISUAL REAL (Descarga de Imágenes)
# ==========================================
print("🧠 Generando índice visual de alta precisión...")

image_objects = []
valid_indices = []

# Descarga de imágenes para precisión visual idéntica a Kaggle
for idx, row in tqdm(final_df.iterrows(), total=len(final_df), desc="Descargando imágenes"):
    try:
        response = requests.get(row['image_url'], timeout=3)
        img = Image.open(BytesIO(response.content)).convert('RGB')
        image_objects.append(img)
        valid_indices.append(idx)
    except:
        continue

final_df = final_df.iloc[valid_indices].reset_index(drop=True)

# Crear Embeddings Visuales
corpus_embeddings = img_model.encode(image_objects, batch_size=32, show_progress_bar=True)
corpus_embeddings = corpus_embeddings / np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)

# Crear Índice FAISS
d_dimension = corpus_embeddings.shape[1]
index = faiss.IndexFlatIP(d_dimension)
index.add(corpus_embeddings.astype('float32'))

print(f"✅ Sistema V2 listo con {len(final_df)} productos verificados.")

# ==========================================
# 4. LÓGICA DE BÚSQUEDA (CON FILTRO DE UMBRAL)
# ==========================================
def search_system(query_input, query_type='text', apply_rerank=True):
    k_retrieval = 20
    k_final = 5
    
    # --- CONFIGURACIÓN DEL UMBRAL (Anti-Alucinación) ---
    # Si el score es menor a esto, asumimos que NO existe el producto.
    # Ajusta entre 0.20 y 0.26 según tus pruebas.
    SIMILARITY_THRESHOLD = 0.22 
    
    # 1. Codificación
    if query_type == 'text':
        query_emb = text_model.encode([query_input])
    else:
        query_emb = img_model.encode([query_input])
    
    # 2. Búsqueda Vectorial
    query_emb = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
    D, I = index.search(query_emb.astype('float32'), k_retrieval)
    
    # 3. FILTRO DE CALIDAD
    best_score = float(D[0][0])
    print(f"🔍 Consulta: {query_type} | Mejor Score: {best_score:.4f}") # Log para ti

    if best_score < SIMILARITY_THRESHOLD:
        print("⛔ Score insuficiente. Activando protocolo de no-alucinación.")
        return [] # Retorna lista vacía = No hay resultados
    
    # 4. Recuperación de Candidatos
    initial_candidates = []
    for idx, score in zip(I[0], D[0]):
        if idx != -1:
            item = final_df.iloc[idx].to_dict()
            item['initial_score'] = float(score)
            initial_candidates.append(item)
            
    if not initial_candidates: return []

    # 5. Re-ranking (Solo Texto)
    final_results = initial_candidates
    if apply_rerank and query_type == 'text':
        try:
            pairs = [[query_input, item['combined_text']] for item in initial_candidates]
            rerank_scores = reranker.predict(pairs)
            for i, item in enumerate(initial_candidates):
                item['rerank_score'] = float(rerank_scores[i])
            final_results = sorted(initial_candidates, key=lambda x: x['rerank_score'], reverse=True)
        except: pass
        
    return final_results[:k_final]

# ==========================================
# 5. GENERACIÓN RAG (HONESTA)
# ==========================================
def generate_rag_answer(query_text, top_products, history_context="", search_source="text"):
    # CASO: No se encontraron productos (Filtro activado)
    if not top_products:
        return "❌ Lo siento, no encontré ningún producto en nuestro inventario que coincida con lo que buscas. Nuestro catálogo actual es limitado (principalmente electrónica de Amazon como Kindles, Echo, Baterías y Cables). ¿Te gustaría ver alguno de esos?"
    
    context_str = ""
    for i, p in enumerate(top_products, 1):
        context_str += f"OPCIÓN {i}: {p['name']}\nCategoría: {p['categories']}\nDetalles: {p['combined_text'][:400]}...\n\n"

    mission = "El sistema visual identificó estos productos." if search_source == "image" else "Recomienda el mejor producto."

    prompt = f"""
    Eres un asistente de ventas honesto y preciso de Amazon. {mission}
    
    CONTEXTO PREVIO: {history_context}
    
    INVENTARIO ENCONTRADO (EVIDENCIA):
    {context_str}
    
    CONSULTA DEL USUARIO: "{query_text}"
    
    INSTRUCCIONES DE SEGURIDAD:
    1. Si el usuario pide algo (ej. "Refrigeradora") y el inventario solo muestra cosas distintas (ej. "Kindles"), NO intentes vender el Kindle como si fuera una refrigeradora.
    2. Di claramente: "No tenemos refrigeradoras, pero encontré estos productos que podrían interesarte".
    3. Basa tu recomendación EXCLUSIVAMENTE en la evidencia.
    """

    model_options = ['models/gemma-3-27b-it', 'models/gemini-2.0-flash-lite-001', 'models/gemini-flash-latest']

    for model_name in model_options:
        try:
            model_gen = genai.GenerativeModel(model_name)
            return model_gen.generate_content(prompt).text
        except: continue
    return "⚠️ Error de conexión con el modelo de lenguaje."

# ==========================================
# 6. CONTROLADOR GRADIO
# ==========================================
def gradio_controller(text_input, image_input, chat_history, current_products_state):
    if chat_history is None: chat_history = []
    
    image_input = utils.process_upload_button(image_input)
    user_msg, bot_msg = "", ""

    if image_input is not None:
        user_msg = "📷 [Imagen enviada]"
        results = search_system(image_input, query_type='image', apply_rerank=False)
        current_products_state = results 
        bot_msg = generate_rag_answer("Usuario subió imagen.", results, search_source="image")
        
    elif text_input and text_input.strip() != "":
        user_msg = text_input
        if not current_products_state:
            results = search_system(text_input, query_type='text', apply_rerank=True)
            current_products_state = results
            bot_msg = generate_rag_answer(text_input, results)
        else:
            history_text = "\n".join([f"U: {m['content']}" for m in chat_history[-2:] if m['role']=='user'])
            bot_msg = generate_rag_answer(text_input, current_products_state, history_context=history_text)
    else:
        return chat_history, current_products_state, None

    chat_history.append({"role": "user", "content": user_msg})
    chat_history.append({"role": "assistant", "content": bot_msg})
    
    gallery_data = []
    if current_products_state:
        gallery_data = [(p['image_url'], p['name'][:30]) for p in current_products_state]
    
    return chat_history, current_products_state, gallery_data

# ==========================================
# 7. LANZAMIENTO UI
# ==========================================
logo_src = utils.encode_image_to_base64(LOGO_PATH)

dark_theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate").set(
    body_background_fill="#0b0f19",
    body_text_color="#f3f4f6",
    block_background_fill="#111827",
    block_border_color="#374151",
    input_background_fill="#1f2937"
)

# Nota: Cambié el título a V2 para que sepas que estás en el nuevo
with gr.Blocks(theme=dark_theme, css=ui_assets.CUSTOM_CSS, title="Amazon AI - V2") as demo:
    products_state = gr.State([]) 
    gr.HTML(ui_assets.get_header_html(logo_src, SLOGAN))
    
    with gr.Row():
        with gr.Column(scale=7):
            chatbot = gr.Chatbot(elem_id="chatbot", label="Chat", show_label=False,
                               avatar_images=(None, "https://www.gstatic.com/lamda/images/gemini_sparkle_v002_d4735304ff6292a690345.svg"))
            with gr.Row():
                upload_btn = gr.UploadButton("📷 Imagen", file_types=["image"], variant="secondary", size="lg", scale=1)
                txt_input = gr.Textbox(show_label=False, placeholder="Consulta...", container=False, scale=5, autofocus=True)
                btn_send = gr.Button("Enviar ➤", variant="primary", scale=1)
        with gr.Column(scale=3):
            gr.Markdown("### 📦 Resultados")
            gallery = gr.Gallery(elem_id="gallery", label="Productos", columns=2, rows=3, object_fit="contain")
            btn_clear = gr.Button("🗑️ Limpiar", variant="secondary")

    args = [txt_input, upload_btn, chatbot, products_state]
    outs = [chatbot, products_state, gallery]
    txt_input.submit(gradio_controller, args, outs).then(lambda: (None, None), None, [txt_input, upload_btn])
    btn_send.click(gradio_controller, args, outs).then(lambda: (None, None), None, [txt_input, upload_btn])
    upload_btn.upload(gradio_controller, args, outs).then(lambda: (None, None), None, [txt_input, upload_btn])
    btn_clear.click(lambda: ([], [], None), None, outs)

if __name__ == "__main__":
    demo.launch()