# archivo para probar la conexión con Gemini y lectura de la clave

# import os
# from dotenv import load_dotenv
# import google.generativeai as genai

# # Cargar el archivo .env
# load_dotenv()

# # Obtener la clave
# api_key = os.getenv("GOOGLE_API_KEY")

# if api_key:
#     print(f"✅ Clave encontrada: {api_key[:5]}********")
#     # Configurar la IA
#     genai.configure(api_key=api_key)
#     model = genai.GenerativeModel('gemini-1.5-flash')
#     print("🤖 Conexión con Gemini exitosa.")
# else:
#     print("❌ No se encontró la GOOGLE_API_KEY en el archivo .env")