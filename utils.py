"""
Módulo de utilidades generales para procesamiento de imágenes y archivos.
"""
import base64
import os
from PIL import Image

def encode_image_to_base64(image_path):
    """
    Lee una imagen local y la convierte a una cadena Base64 para incrustarla en HTML.
    
    Args:
        image_path (str): Ruta local del archivo de imagen.
        
    Returns:
        str: Cadena formateada 'data:image/png;base64,...' o URL de respaldo si falla.
    """
    # URL de respaldo (Icono genérico) por si no se encuentra el archivo
    fallback_url = "https://cdn-icons-png.flaticon.com/512/6165/6165573.png"
    
    if not os.path.exists(image_path):
        return fallback_url
        
    try:
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:image/png;base64,{encoded_string}"
    except Exception as e:
        print(f"Error codificando imagen: {e}")
        return fallback_url

def process_upload_button(image_input):
    """
    Convierte la entrada del botón de carga (que puede ser str) a objeto PIL Image.
    """
    if image_input is not None and isinstance(image_input, str):
        try:
            return Image.open(image_input).convert("RGB")
        except:
            return None
    return image_input