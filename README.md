# Tesitura

Estudio local de narración y clonación de voz en español construido en **Rust (`axum`) + Qwen3-TTS 1.7B (CUDA Graph + Batch GPU + LoRA por voz)**. Corre 100% en tu PC sin suscripciones ni límites de caracteres.

## Qué incluye

- **Editor limpio con etiquetas de actuación inline** (`[thoughtful]`, `[tense]`, `[dramatic]`, `[whisper]`, `[sarcastic]`, `[awed]`, `[pause 400ms]`, etc.) y autocompletado al escribir `[`.
- **Limpiador editorial + etiquetado automático** en Rust (`< 20 ms`, `0 VRAM`): elimina basura de guiones (intros de IA, encabezados `Escena 1:`, `Narrador:`, acotaciones de música/cámara, timestamps, emojis, hashtags, saltos rotos) y dirige las etiquetas con variedad.
- **Separación automática 1.ª / 3.ª persona**: aísla diálogos entre comillas `«...»` con micro-pausas naturales y expresividad dinámica por frase.
- **Clonación desde Audio o Video (streaming hasta 1.5 GB)**: arrastrá directo `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm` (sin convertir aparte) o **grabá desde el micrófono**, con transcripción automática local (`faster-whisper`).
- **LoRA por voz (puro PyTorch, sin `peft`)**: con 5+ min de audio o video limpio y emociones reales podés entrenar un adaptador de `~70 MB` por voz en GPU y cambiar entre voces con restauración bit-exacta del modelo base.
- **Masterizado de estudio** (48 kHz mono, `atempo` WSOLA limpio en `0.75× – 1.25×`, EBU R128) y exportación a `WAV`, `MP3`, `SRT`, `VTT` y `JSON`.
- **Servidor MCP nativo (`vs-studio.exe mcp`)**: conectá agentes de IA por stdio para generar audios cortos/medianos (`<= 8000` chars) reutilizando la app abierta o corriendo standalone offline.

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

El script valida espacio libre (`>= 12 GB`), GPU NVIDIA, Python `3.11`, FFmpeg, MSVC y WebView2; crea `data\engines\qwen3_tts\.venv`; instala PyTorch CUDA + `qwen-tts` + `faster-whisper` con timeouts y reintentos; **pre-descarga los modelos** (`Qwen3-TTS-12Hz-1.7B-Base` ~3.5 GB y `faster-whisper-small` ~480 MB); y compila `vs-studio.exe` en modo release con su ícono.

> Si preferís saltar la pre-descarga de modelos durante el setup, ejecutá `.\scripts\setup.ps1 -SkipModels` (la app los descargará sola con progreso visible y 3 reintentos la primera vez que generes).

## Uso

Doble clic en **`vs-studio.exe`**: se abre directamente como aplicación de escritorio (ventana nativa, sin consola negra ni navegador externo). Al cerrar la ventana, el servidor local se apaga y libera la VRAM automáticamente.

Si preferís modo servidor/navegador, ejecutá `.\vs-studio.exe serve` (`http://127.0.0.1:3950`).

### Probar con tu propia voz

1. Entrá a **Voces → + Clonar voz (Audio / Video)**.
2. Subí un audio o video (`.mp4`, `.mov`, `.mp3`, `.wav`, etc.) de **10–20 segundos** limpios (o grabate con el micrófono). Si tenés **5+ min** limpios con emociones reales, marcá **Entrenar LoRA de esta voz**.
3. Dejá la transcripción vacía: se autogenera con Whisper local.
4. Volvé a **Estudio**, elegí tu voz, pegá un guion (o probá el ejemplo multi-emoción de 119 palabras) y tocá **Generar discurso**.

## Servidor MCP (para agentes de IA)

`vs-studio.exe mcp` expone un servidor MCP JSON-RPC 2.0 sobre stdio (`protocolVersion: "2024-11-05"`):

- Si Tesitura ya está abierto en `127.0.0.1:3950`, actúa en **modo proxy** y comparte una sola instancia de GPU (sin duplicar VRAM).
- Si no está abierto, corre **standalone offline** y libera VRAM al cerrarse.

```json
{
  "mcpServers": {
    "tesitura": {
      "command": "C:\\ruta\\a\\vs-studio.exe",
      "args": ["mcp"]
    }
  }
}
```

Tools disponibles:
- `tesitura_status` — estado GPU/VRAM, Qwen3-TTS, FFmpeg, cantidad de voces y modo (`proxy` / `standalone`).
- `tesitura_list_voices` — lista de voces con idioma, estado LoRA, estilos y reacciones.
- `tesitura_auto_tag` — limpia y etiqueta un guion en español automáticamente.
- `tesitura_generate_audio` — genera `wav` o `mp3` (opcional `.srt` y `output_path`) para clips cortos/medianos (`<= 8000` caracteres).
- `tesitura_evict_vram` — descarga el modelo para liberar VRAM de inmediato.

## Notas del repositorio

Por privacidad y tamaño, el `.gitignore` excluye `target/`, `vs-studio.exe`, entornos Python, modelos descargados, tu base `data/studio.db`, proyectos generados y paquetes de voces personales (`data/voices_packs/`).
