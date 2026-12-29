# voice-director

Dirección de voz por nicho para **Shorts de TikTok / Facebook** con **VoiceStudio local**.
Toma un guion, detecta el nicho (terror, animado, curiosidad, dilema, historia real), arma un plan de dirección por segmento (emoción, intensidad, ritmo, pausas, énfasis, susurro, reacciones) y lo compila a lo que cada engine de VoiceStudio realmente entiende. Después renderiza, ensambla con pausas reales, masteriza loudness y mide WPM.

```
guion.txt
  → Director (contexto/nicho/emoción)      → voice_script.json
  → Compilador (capacidades por engine)    → render_plan.json
  → VoiceStudio local (/generate, :3900)   → segments/seg_XX.wav
  → ffmpeg (pausas + loudnorm + medición)  → narration.wav + report.json + captions.json
```

## Estructura

```
voice-director/
├─ voice_director/
│  ├─ director.py     # clasificación de nicho + dirección por segmento (LLM o heurística offline)
│  ├─ llm.py          # cliente OpenAI-compatible (LM Studio local u OpenAI) en stdlib
│  ├─ playbooks.py    # carga de playbooks de nicho
│  ├─ models.py       # validación/normalización del VoiceScript
│  ├─ engines.py      # matriz de capacidades por engine (emoción, instruct, reacciones, markup)
│  ├─ compiler.py     # VoiceScript -> RenderPlan (nunca manda tags literales no soportados)
│  ├─ voicestudio.py  # cliente HTTP de la API local de VoiceStudio
│  ├─ renderer.py     # render por segmentos, caché, ensamblado, master, reporte, timeline
│  ├─ audio.py        # ffmpeg/ffprobe: normalizar, silencios, concat, loudnorm, atempo
│  ├─ text_utils.py   # split de oraciones, conteo de palabras, énfasis
│  └─ cli.py          # CLI: doctor, niches, direct, compile, render, run
├─ playbooks/         # terror.json, animado.json, curiosidad.json, dilema.json, historia_real.json
├─ examples/          # 3 guiones de ejemplo (terror, animado, curiosidad)
├─ tests/             # 33 tests (sin red; los de audio requieren ffmpeg)
├─ scripts/           # start-backend.ps1 / stop-backend.ps1
├─ .vscode/tasks.json # tareas listas para VS Code
└─ pyproject.toml
```

## Requisitos (ya instalados en esta máquina)

- **VoiceStudio 0.6.1** en `%LOCALAPPDATA%\Programs\VoiceStudio` (la app se abre normal; también instalá el runtime/modelos desde la UI si querés usar el editor visual).
- **Runtime Python del backend** en `C:\Users\josel\Documents\voicestudios\runtime\project\.venv` (Python 3.11 + PyTorch CUDA, GPU RTX 4060 verificada).
- **ffmpeg / ffprobe** en PATH.
- **Python 3.10+** para el CLI de `voice-director` (es stdlib puro; no requiere instalar nada).
- Opcional: **LM Studio** en `http://127.0.0.1:1234/v1` para que el Director use LLM. Si no está, usa el director heurístico offline.

## Arranque rápido (PowerShell, desde `voice-director/`)

```powershell
# 1) Levantar el backend local de VoiceStudio en http://127.0.0.1:3900
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start-backend.ps1

# 2) Ver estado de backend, engines, ffmpeg y LLM
python -m voice_director doctor

# 3) Tests
python -m unittest discover -s tests -v

# 4) Plan en seco (no renderiza; sirve para revisar nicho y dirección)
python -m voice_director run examples\terror_la_casa.txt --title "La casa de la esquina" --out out\demo_terror --skip-render --director heuristic

# 5) Render real con VoxCPM2 y un audio de referencia (8-15 s, la entrega que quieras clonar)
python -m voice_director run examples\terror_la_casa.txt --title "La casa de la esquina" --out out\demo_terror --engine voxcpm2 --ref-audio C:\ruta\referencia_terror.wav --fit-wpm

# 6) Apagar el backend
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop-backend.ps1
```

Salida del render: `out\<demo>\audio\narration.wav` (masterizado), `report.json` (WPM, LUFS, True Peak, por segmento), `captions.json` (timeline por segmento para subtítulos) y `segments\seg_XXX.wav`.

## Voces de referencia (`refs/`)

La palanca más grande para la naturalidad es el clip de referencia (8–15 s, con la entrega que quieras). Ya hay tres referencias generadas por voice design con VoxCPM2: `refs/terror.wav`, `refs/animado.wav`, `refs/curiosidad.wav`. Para regenerarlas o crear otras:

```powershell
python scripts\make_reference.py --out refs\terror.wav --text-file refs\terror_ref.txt --description-file refs\terror_desc.txt --language es
```

(`--text`/`--description` también sirven; los `-file` leen UTF-8 y preservan acentos.) Para una voz propia, grabá 8–15 s con la entrega deseada y pasala directo con `--ref-audio`.

## En VS Code

Abrí **la carpeta `voice-director`** en VS Code (`File → Open Folder…`). Después `Terminal → Run Task…` (o `Ctrl+Shift+P` → `Tasks: Run Task`) y elegí:

- `VoiceStudio: iniciar backend` / `VoiceStudio: detener backend`
- `voice-director: doctor`
- `voice-director: tests`
- `voice-director: plan terror (sin render)` (y animado / curiosidad)

Para el render real usá la terminal integrada con los comandos de arriba (necesitás pasar `--ref-audio` o `--profile-id`).

## CLI

```
python -m voice_director doctor
python -m voice_director niches
python -m voice_director direct GUION.txt [--title ...] [--niche auto|terror|animado|curiosidad|dilema|historia_real]
                                       [--director auto|llm|heuristic] [--engine ...] [--platform ...] [--series ...] [--audience ...]
python -m voice_director compile voice_script.json [--engine ...] [--out render_plan.json]
python -m voice_director render render_plan.json [--out audio] [--profile-id ID | --ref-audio WAV [--ref-text TXT]]
                                         [--seed N] [--force] [--fit-wpm]
python -m voice_director run GUION.txt [opciones de direct + render] [--skip-render]
```

- `--director auto`: usa LLM si hay proveedor configurado/LM Studio; si no, heurística.
- `--director llm`: exige LLM (falla si no hay).
- `--director heuristic`: offline, determinista.
- `--fit-wpm`: si el WPM total queda fuera del rango del nicho, aplica `atempo` suave (0.90–1.12) y lo informa.
- Caché: cada segmento se guarda por hash de sus parámetros; `--force` lo ignora.

## Nichos (playbooks)

| Nicho | WPM objetivo | LUFS | Reacciones | Susurro | Engine default |
|---|---|---|---|---|---|
| terror | 135–155 | -14.4 | breath, sigh, laugh | sí | voxcpm2 |
| animado | 205–230 | -14.1 | laugh, breath, sigh | no | voxcpm2 |
| curiosidad | 155–178 | -14.4 | breath, sigh, laugh | no | voxcpm2 |
| dilema | 148–162 | -14.4 | breath, sigh, laugh | no | voxcpm2 |
| historia_real | 158–180 | -14.2 | breath, sigh, laugh | no | voxcpm2 |

Cada playbook define además pausas (hook/base/mín/máx), guía para el LLM, brief de entrega y sugerencia de voz de referencia. Se pueden editar los JSON de `playbooks/` sin tocar código.

## Engines y qué soporta cada uno

| Engine (CLI) | id API VoiceStudio | Emoción | Dirección escrita (`instruct`) | Susurro inline | Reacciones nativas |
|---|---|---|---|---|---|
| `omnivoice` | `omnivoice` | no | no | no (diseñar voz `whisper`) | `[sigh]`, `[laughter]` |
| `voxcpm2` | `voxcpm2` | por dirección | sí | sí (vía instruct) | ninguna (se omiten con aviso) |
| `cosyvoice3` | `cosyvoice` | por dirección | sí | sí (vía instruct) | `[breath]`, `[laughter]` |
| `indextts2` | `indextts2` | graduada (vector 8 emociones o descripción+intensidad) | no | no (referencia susurrada) | ninguna |

El compilador **nunca** manda un tag literal que el engine no entiende (se leería en voz alta): lo traduce a `instruct`/`emo_vector`/`emo_text` o lo descarta y lo registra en `warnings`.

## Variables de entorno

| Variable | Uso |
|---|---|
| `VOICESTUDIO_URL` | URL del backend (default `http://127.0.0.1:3900`) |
| `OMNIVOICE_API_KEY` | key del backend si lo exponés fuera de loopback |
| `VOICE_DIRECTOR_LLM` | `off` para forzar heurística |
| `VOICE_DIRECTOR_LLM_BASE_URL` / `OPENAI_BASE_URL` | endpoint OpenAI-compatible |
| `VOICE_DIRECTOR_LLM_API_KEY` / `OPENAI_API_KEY` | credencial |
| `VOICE_DIRECTOR_LLM_MODEL` / `OPENAI_MODEL` | modelo (si falta, autodetecta `/models`) |
| `VOICE_DIRECTOR_LLM_TIMEOUT` | segundos (default 300) |
| `VOICE_DIRECTOR_LLM_REASONING_EFFORT` | `none` por defecto en LM Studio (evita el modo "thinking" lento) |

## Estado actual y próximos pasos

- [x] Pipeline completo (Director → Compilador → Render → Master → Reporte) y 33 tests pasando.
- [x] VoiceStudio instalado + runtime local + backend verificados en esta máquina.
- [x] VoxCPM2 sidecar instalado y disponible en CUDA (`doctor` → `voxcpm2 OK`).
- [x] Referencias de voz por nicho generadas (`refs/terror.wav`, `refs/animado.wav`, `refs/curiosidad.wav`).
- [ ] Primer render real verificado (WPM/LUFS) y seeds fijas por voz.
- [ ] Adapter **MiniMax Speech 2.8** (nube: `emotion`, `speed`, clonación) como backend alternativo de pago.
- [ ] Integración con el pipeline de video/Remotion para consumir `captions.json` y `narration.wav`.

## Notas

- VoiceStudio `voxcpm2` en 8 GB de VRAM va justo: cerrá LM Studio/juegos antes de renderizar; si pide OOM, usá el camino CPU o un engine más liviano.
- Para usar la **app visual** de VoiceStudio, abrila normal (`VoiceStudio.exe`); si el backend de este runtime está corriendo en :3900, la app se attacha; si no, su asistente de primer uso te ofrece instalar el runtime de la app (descarga aparte).
