# VoiceStudio

Estudio local de narración y clonación de voz en español construido en **Rust (`axum`) + Qwen3-TTS 1.7B (CUDA Graph + Batch GPU)**. Corre 100% en tu PC sin suscripciones ni límites de caracteres.

## Qué incluye

- **Editor limpio con etiquetas de actuación inline** (`[thoughtful]`, `[tense]`, `[dramatic]`, `[whisper]`, `[sarcastic]`, `[pause 600ms]`, etc.) y autocompletado al escribir `[`.
- **Limpiador editorial + etiquetado automático** en Rust (`< 20 ms`, `0 VRAM`): elimina basura de guiones (intros de IA, encabezados `Escena 1:`, `Narrador:`, acotaciones de música/cámara, timestamps, emojis, hashtags, saltos rotos) y dirige las etiquetas con variedad.
- **Separación automática 1.ª / 3.ª persona**: aísla diálogos entre comillas `«...»` con micro-pausas naturales y expresividad dinámica por frase.
- **Clonación de voz en segundos** desde archivo (MP3/WAV/M4A/OGG/FLAC) o **grabando directo desde el micrófono**, con transcripción automática local (`faster-whisper`).
- **Masterizado de estudio** (48 kHz mono, `atempo` WSOLA limpio en `0.75× – 1.25×`, EBU R128) y exportación a `WAV`, `MP3`, `SRT`, `VTT` y `JSON`.

## Requisitos

- **Windows 10/11** con GPU **NVIDIA (8 GB VRAM recomendados)** y drivers CUDA recientes.
- **Rust** (`rustup` / `cargo`) + **Visual Studio C++ Build Tools** (MSVC).
- **Python 3.11** (requerido para las ruedas CUDA de PyTorch / `qwen-tts`).
- **FFmpeg** disponible en el `PATH`.
- **Microsoft Edge WebView2 Runtime** (preinstalado en Windows 11).

## Instalación rápida (PC nueva desde 0)

Desde PowerShell en la carpeta del repo:

```powershell
.\scripts\setup.ps1
```

El script valida espacio libre (`>= 12 GB`), GPU NVIDIA, Python `3.11`, FFmpeg, MSVC y WebView2; crea `data\engines\qwen3_tts\.venv`; instala PyTorch CUDA + `qwen-tts` + `faster-whisper` con timeouts y reintentos; **pre-descarga los modelos** (`Qwen3-TTS-12Hz-1.7B-Base` ~3.5 GB y `faster-whisper-small` ~480 MB) para evitar esperas o congelamientos en la primera toma; y compila `vs-studio.exe` en modo release con su ícono.

> Si preferís saltar la pre-descarga de modelos durante el setup, ejecutá `.\scripts\setup.ps1 -SkipModels` (la app los descargará sola con progreso visible y 3 reintentos la primera vez que generes).

## Uso

Doble clic en **`vs-studio.exe`**: se abre directamente como aplicación de escritorio (ventana nativa, sin consola negra ni navegador externo). Al cerrar la ventana, el servidor local se apaga y libera la VRAM automáticamente.

Si preferís modo servidor/navegador, ejecutá `.\vs-studio.exe serve` (`http://127.0.0.1:3950`).

### Probar con tu propia voz

1. Entrá a **Voces → + Clonar voz (MP3/WAV)**.
2. Grabá **10–20 segundos** limpios (o subí un audio sin música de fondo) con tu entonación natural.
3. Dejá la transcripción vacía: se autogenera con Whisper local.
4. Volvé a **Estudio**, elegí tu voz, pegá un guion, tocá **Etiquetar automáticamente** y luego **Generar discurso**.

## Notas del repositorio

Por privacidad y tamaño, el `.gitignore` excluye `target/`, `vs-studio.exe`, entornos Python, modelos descargados, tu base `data/studio.db`, proyectos generados y paquetes de voces personales (`data/voices_packs/`).
