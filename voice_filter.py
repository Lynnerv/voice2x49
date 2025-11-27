import sounddevice as sd
import numpy as np

# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================
# Aquí puedes cambiar cosas generales de audio si hace falta.
FS = 44100        # Frecuencia de muestreo (44.1 kHz es estándar)
BLOCKSIZE = 1024  # Tamaño de bloque: 512, 1024, 2048... (afecta la latencia)

# Estas variables se llenan cuando eliges una voz
PITCH_FACTOR = 1.0
STYLE = "none"


# ============================================================
# 2. PERFILES DE VOZ
# ============================================================
# AQUÍ es donde defines las "voces" disponibles.
# Cada voz tiene:
#  - name  -> nombre que verás en el menú
#  - pitch -> factor de tono (1.0 = normal, <1 grave, >1 agudo)
#  - style -> tipo de efecto que se aplicará en apply_style()
VOICES = {
    "1": {"name": "Normal",           "pitch": 1.0,  "style": "none"},
    "2": {"name": "Grave misterio",   "pitch": 0.85, "style": "dark"},
    "3": {"name": "Aguda ligera",     "pitch": 1.2,  "style": "bright"},
    "4": {"name": "L style",          "pitch": 1.05, "style": "L"},
    "5": {"name": "Daft-style robot", "pitch": 1.0,  "style": "robot"},
    "6": {"name": "Trippy Tame",      "pitch": 0.98, "style": "trippy"},
    # ====================================================
    # EJEMPLO para agregar más adelante:
    # "7": {"name": "Ultra grave demonio", "pitch": 0.7, "style": "dark"},
    # "8": {"name": "Chipmunk loco",      "pitch": 1.6, "style": "bright"},
    # ====================================================
}


# ============================================================
# 3. FUNCIÓN PARA ELEGIR VOZ AL INICIO
# ============================================================
def select_voice():
    """
    Muestra el menú de voces, pide una opción
    y configura PITCH_FACTOR y STYLE globales.
    """
    global PITCH_FACTOR, STYLE  # Usamos las variables de arriba

    print("====================================")
    print("   LABORATORIO DE VOCES PYTHON 🎙️")
    print("====================================\n")
    print("Selecciona un perfil de voz:\n")

    for key, cfg in VOICES.items():
        print(f"{key} - {cfg['name']} (pitch={cfg['pitch']}, style={cfg['style']})")

    choice = input("\nEscribe el número de la voz y presiona Enter: ").strip()

    if choice not in VOICES:
        print("Opción no válida, usando voz normal (1).")
        choice = "1"

    cfg_voice = VOICES[choice]
    PITCH_FACTOR = cfg_voice["pitch"]
    STYLE = cfg_voice["style"]

    print(f"\n✅ Voz seleccionada: {cfg_voice['name']}")
    print(f"   -> Pitch: {PITCH_FACTOR}")
    print(f"   -> Estilo: {STYLE}\n")


# ============================================================
# 4. EFECTO DE PITCH (CAMBIAR TONO)
# ============================================================
def apply_pitch_shift(data: np.ndarray, pitch_factor: float) -> np.ndarray:
    """
    Cambia el pitch re-muestreando los datos.
    pitch_factor < 1 => más grave
    pitch_factor > 1 => más agudo
    """
    if pitch_factor == 1.0:
        return data

    # Creamos índices reescalados
    indices = np.arange(0, len(data), pitch_factor)
    indices = indices[indices < len(data)].astype(int)

    pitched = data[indices]

    # Ajustamos tamaño al original para que no falle el callback
    if len(pitched) < len(data):
        out = np.zeros_like(data)
        out[:len(pitched)] = pitched
        return out
    else:
        return pitched[:len(data)]


# ============================================================
# 5. ESTILOS / FILTROS ADICIONALES
# ============================================================
def apply_style(data: np.ndarray, style: str) -> np.ndarray:
    """
    Aplica un estilo extra según la voz elegida.
    Aquí es donde puedes inventar efectos nuevos.
    """
    # --- Estilo L (ligera compresión / control) ---
    if style == "L":
        # tanh comprime los picos (efecto suave tipo compresor)
        processed = np.tanh(2.0 * data) * 0.7
        return processed

    # --- Estilo oscuro (grave misterio) ---
    if style == "dark":
        # Simplemente bajamos un poco la energía general
        return data * 0.9

    # --- Estilo brillante (aguda ligera) ---
    if style == "bright":
        # Subimos algo la presencia, con límite para no saturar
        return np.clip(data * 1.1, -1.0, 1.0)

    # --- Estilo robot (inspirado Daft Punk) ---
    if style == "robot":
        # Cuantización: hace el sonido más digital/robótico
        levels = 16  # Puedes probar 8, 16, 32...
        quantized = np.round(data * levels) / levels

        # Compresión fuerte para que todo suene más plano (robot)
        robot = np.tanh(3.0 * quantized) * 0.6
        return robot

    # --- Estilo trippy (inspirado Tame Impala) ---
    if style == "trippy":
        # Filtro de suavizado (como pasar por un "efecto")
        kernel_size = 5  # Puedes probar 3, 5, 7...
        kernel = np.ones(kernel_size) / kernel_size
        smoothed = np.convolve(data, kernel, mode="same")

        # Un poco más de presencia sin romper mucho
        trippy = np.clip(smoothed * 1.1, -1.0, 1.0)
        return trippy

    # --- Sin estilo extra ---
    return data


# ============================================================
# 6. CALLBACK DE AUDIO (SE EJECUTA EN TIEMPO REAL)
# ============================================================
def audio_callback(indata, outdata, frames, time, status):
    """
    Esta función la llama sounddevice continuamente.
    - indata: audio que entra desde el micrófono
    - outdata: lo que mandamos a los parlantes/audífonos
    """
    if status:
        print("Estado del stream:", status)

    # indata: (frames, canales) -> usamos solo el canal 0 (mono)
    mono = indata[:, 0]

    # 1) Cambiar el pitch según la voz elegida
    pitched = apply_pitch_shift(mono, PITCH_FACTOR)

    # 2) Aplicar estilo (L, robot, trippy, etc.)
    processed = apply_style(pitched, STYLE)

    # Asegurar que el tamaño coincida con frames
    if len(processed) < frames:
        temp = np.zeros(frames, dtype=processed.dtype)
        temp[:len(processed)] = processed
        processed = temp
    elif len(processed) > frames:
        processed = processed[:frames]

    # Devolvemos el audio procesado en el canal 0
    outdata[:, 0] = processed


# ============================================================
# 7. PROGRAMA PRINCIPAL
# ============================================================
if __name__ == "__main__":
    try:
        # 1) Elegir la voz antes de iniciar el stream
        select_voice()

        print("Iniciando stream de audio...")
        print("Habla al micrófono con audífonos puestos. 🎧")
        print("Pulsa Ctrl+C en la terminal para salir.\n")

        # IMPORTANTE:
        # - channels=1 => mono.
        # Si tienes problemas, puedes probar channels=2
        # o ajustar el dispositivo con sd.Stream(device=(in, out), ...)
        with sd.Stream(channels=1,
                       samplerate=FS,
                       blocksize=BLOCKSIZE,
                       callback=audio_callback):

            # Mantener el programa vivo
            while True:
                sd.sleep(1000)

    except KeyboardInterrupt:
        print("\nSaliendo... 👋")
    except Exception as e:
        print("\n❌ Error:", e)
        print("Revisa:")
        print("- Que tu micrófono predeterminado esté bien configurado en Windows.")
        print("- Probar otro valor de blocksize (512, 2048).")
        print("- Probar con audífonos para evitar eco.")
