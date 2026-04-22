import whisper

# 1. Configuración: Escribe aquí el nombre de tu archivo
archivo_mp3 = "audio.mp3" 

# 2. Cargar el modelo (el modelo 'base' es rápido y preciso para español)
print("Cargando IA...")
modelo = whisper.load_model("base")

# 3. Hacer la transcripción
print(f"Transcribiendo '{archivo_mp3}'... Ten paciencia, depende de la duración del audio.")
resultado = modelo.transcribe(archivo_mp3, fp16=False, language="es")

# 4. Mostrar el resultado en pantalla
print("\n--- TEXTO TRANSCRITO ---")
print(resultado["text"])
print("------------------------\n")

# 5. Guardar automáticamente en un archivo de texto
with open("resultado_transcripcion.txt", "w", encoding="utf-8") as f:
    f.write(resultado["text"])

print("¡Listo! El texto se ha guardado en 'resultado_transcripcion.txt'")
