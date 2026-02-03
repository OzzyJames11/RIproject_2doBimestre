"""
Módulo de configuración visual para la interfaz de Amazon AI.
Contiene: CSS personalizado, Templates HTML y configuración de temas.
"""

# 1. CSS Personalizado (Estilo ChatGPT / Gemini)
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500&display=swap');

/* Aplicar fuente Poppins globalmente */
body, .gradio-container, .prose, input, button, textarea, span, div, h1, h2, h3 {
    font-family: 'Poppins', sans-serif !important;
}

/* Ajustes de botones */
button { font-weight: 400 !important; }
button.primary { font-weight: 500 !important; }

/* Layout de Pantalla Completa */
.gradio-container {
    max-width: 100% !important;
    min-height: 100vh !important;
    display: flex;
    flex-direction: column;
}

/* Encabezado */
.header-container {
    padding: 15px 30px;
    border-bottom: 1px solid #374151;
    display: flex;
    align-items: center;
    gap: 20px;
    background-color: #1f2937;
}

.logo-img {
    max-height: 55px;
    width: auto;
    object-fit: contain;
}

.slogan-text {
    font-weight: 300;
    color: #e5e7eb;
    font-size: 1.1rem;
    letter-spacing: 0.5px;
    border-left: 1px solid #4b5563;
    padding-left: 20px;
}

/* Chatbot y Galería */
#chatbot {
    height: 72vh !important; 
    border: 1px solid #374151;
    background-color: #111827;
}
#gallery {
    height: 72vh !important;
    overflow-y: auto;
}
"""

# 2. Template HTML para el Header
def get_header_html(logo_src, slogan_text):
    """
    Genera el código HTML para el encabezado con logo y slogan.
    Args:
        logo_src (str): Cadena Base64 de la imagen o URL.
        slogan_text (str): Texto del slogan.
    """
    return f"""
    <div class="header-container">
        <img src="{logo_src}" class="logo-img" alt="Logo del Proyecto">
        <div class="slogan-text">{slogan_text}</div>
    </div>
    """