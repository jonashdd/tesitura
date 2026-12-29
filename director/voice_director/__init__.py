"""voice-director: dirección de voz por nicho para Shorts, con VoiceStudio local.

Pipeline: guion -> Director (contexto/nicho/emoción) -> VoiceScript JSON ->
Compilador (capacidades por engine) -> RenderPlan -> render VoiceStudio ->
master + reporte (WPM, LUFS, timeline).
"""

__version__ = "0.1.0"
