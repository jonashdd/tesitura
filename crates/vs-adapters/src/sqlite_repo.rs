use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::Utc;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use uuid::Uuid;
use vs_domain::error::DomainError;
use vs_domain::ports::{
    ProjectRepositoryPort, SpeechRecord, VoicePatch, VoiceProfileRecord, VoiceStyleClip,
};

pub struct SqliteProjectRepository {
    conn: Mutex<Connection>,
    refs_dir: PathBuf,
    voices_starter_dir: PathBuf,
    voices_packs_dir: PathBuf,
    legacy_omnivoice_db: PathBuf,
    legacy_voices_dir: PathBuf,
}

fn sql_err(e: rusqlite::Error) -> DomainError {
    DomainError::Adapter(format!("SQLite error: {e}"))
}

fn now_iso() -> String {
    Utc::now().to_rfc3339()
}

impl SqliteProjectRepository {
    pub fn open(
        db_path: PathBuf,
        refs_dir: PathBuf,
        legacy_omnivoice_db: PathBuf,
        legacy_voices_dir: PathBuf,
    ) -> Result<Self, DomainError> {
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent).map_err(|e| DomainError::Io(e.to_string()))?;
        }
        let conn = Connection::open(&db_path).map_err(sql_err)?;
        conn.execute_batch(
            r#"
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS voices (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source TEXT NOT NULL,
                ref_audio_path TEXT NOT NULL,
                ref_text TEXT,
                description TEXT,
                instruct TEXT,
                language TEXT NOT NULL DEFAULT 'es',
                seed INTEGER,
                lora_adapter_path TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS voice_styles (
                voice_id TEXT NOT NULL,
                style_key TEXT NOT NULL,
                wav_path TEXT NOT NULL,
                ref_text TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (voice_id, style_key),
                FOREIGN KEY (voice_id) REFERENCES voices(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS voice_reactions (
                voice_id TEXT NOT NULL,
                reaction_key TEXT NOT NULL,
                wav_path TEXT NOT NULL,
                PRIMARY KEY (voice_id, reaction_key),
                FOREIGN KEY (voice_id) REFERENCES voices(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS speeches (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                raw_tagged_text TEXT NOT NULL,
                voice_id TEXT NOT NULL,
                engine TEXT NOT NULL DEFAULT 'voxcpm2',
                niche TEXT NOT NULL,
                accent TEXT NOT NULL DEFAULT 'auto',
                quality_mode TEXT NOT NULL DEFAULT 'studio',
                guidance_scale REAL NOT NULL DEFAULT 2.1,
                stability REAL NOT NULL,
                similarity REAL NOT NULL,
                speed REAL NOT NULL,
                seed INTEGER,
                master_enabled INTEGER NOT NULL DEFAULT 1,
                audio_path TEXT NOT NULL,
                captions_path TEXT NOT NULL,
                duration_seconds REAL NOT NULL,
                wpm REAL NOT NULL,
                lufs REAL NOT NULL,
                phrases_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            "#,
        )
        .map_err(sql_err)?;

        Self::migrate_speeches_columns(&conn)?;
        Self::migrate_voices_columns(&conn)?;

        let voices_starter_dir = legacy_voices_dir
            .parent()
            .map(|p| p.join("voices_starter"))
            .unwrap_or_else(|| PathBuf::from("voices_starter"));
        let voices_packs_dir = legacy_voices_dir
            .parent()
            .map(|p| p.join("voices_packs"))
            .unwrap_or_else(|| PathBuf::from("voices_packs"));

        Ok(Self {
            conn: Mutex::new(conn),
            refs_dir,
            voices_starter_dir,
            voices_packs_dir,
            legacy_omnivoice_db,
            legacy_voices_dir,
        })
    }

    fn migrate_speeches_columns(conn: &Connection) -> Result<(), DomainError> {
        let mut stmt = conn
            .prepare("PRAGMA table_info(speeches)")
            .map_err(sql_err)?;
        let cols: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(sql_err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(sql_err)?;

        if !cols.iter().any(|c| c == "engine") {
            conn.execute(
                "ALTER TABLE speeches ADD COLUMN engine TEXT NOT NULL DEFAULT 'voxcpm2'",
                [],
            )
            .map_err(sql_err)?;
        }
        if !cols.iter().any(|c| c == "accent") {
            conn.execute(
                "ALTER TABLE speeches ADD COLUMN accent TEXT NOT NULL DEFAULT 'auto'",
                [],
            )
            .map_err(sql_err)?;
        }
        if !cols.iter().any(|c| c == "quality_mode") {
            conn.execute(
                "ALTER TABLE speeches ADD COLUMN quality_mode TEXT NOT NULL DEFAULT 'balanced'",
                [],
            )
            .map_err(sql_err)?;
        }
        if !cols.iter().any(|c| c == "guidance_scale") {
            conn.execute(
                "ALTER TABLE speeches ADD COLUMN guidance_scale REAL NOT NULL DEFAULT 2.1",
                [],
            )
            .map_err(sql_err)?;
        }
        Ok(())
    }

    fn migrate_voices_columns(conn: &Connection) -> Result<(), DomainError> {
        let mut stmt = conn
            .prepare("PRAGMA table_info(voices)")
            .map_err(sql_err)?;
        let cols: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(sql_err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(sql_err)?;

        if !cols.iter().any(|c| c == "lora_adapter_path") {
            conn.execute("ALTER TABLE voices ADD COLUMN lora_adapter_path TEXT", [])
                .map_err(sql_err)?;
        }
        Ok(())
    }

    fn lora_weights_exist(raw_path: &str) -> bool {
        let p = Path::new(raw_path.trim());
        if p.is_dir() {
            p.join("adapter_model.safetensors").is_file()
        } else {
            p.is_file()
        }
    }

    fn read_optional_txt(path: &Path) -> Option<String> {
        fs::read_to_string(path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    fn load_voice_styles(
        conn: &Connection,
        voice_id: &str,
    ) -> Result<HashMap<String, VoiceStyleClip>, DomainError> {
        let mut stmt = conn
            .prepare("SELECT style_key, wav_path, ref_text FROM voice_styles WHERE voice_id = ?1")
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![voice_id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    VoiceStyleClip {
                        wav_path: row.get(1)?,
                        ref_text: row.get(2)?,
                    },
                ))
            })
            .map_err(sql_err)?;
        let mut map = HashMap::new();
        for item in rows {
            let (k, v) = item.map_err(sql_err)?;
            map.insert(k, v);
        }
        Ok(map)
    }

    fn load_voice_reactions(
        conn: &Connection,
        voice_id: &str,
    ) -> Result<HashMap<String, String>, DomainError> {
        let mut stmt = conn
            .prepare("SELECT reaction_key, wav_path FROM voice_reactions WHERE voice_id = ?1")
            .map_err(sql_err)?;
        let rows = stmt
            .query_map(params![voice_id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(sql_err)?;
        let mut map = HashMap::new();
        for item in rows {
            let (k, v) = item.map_err(sql_err)?;
            map.insert(k, v);
        }
        Ok(map)
    }
}

impl ProjectRepositoryPort for SqliteProjectRepository {
    fn bootstrap_voices(&self) -> Result<usize, DomainError> {
        let mut candidates: Vec<VoiceProfileRecord> = Vec::new();
        let ts = now_iso();

        // -1. Multi-style voice packs in data\voices_packs\<pack_id>\ (e.g. narrador_david_mx)
        if self.voices_packs_dir.is_dir() {
            if let Ok(entries) = fs::read_dir(&self.voices_packs_dir) {
                let mut dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                dirs.sort();

                for pack_dir in dirs {
                    let Some(pack_id) = pack_dir.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    let default_wav = pack_dir.join("style_default.wav");
                    if !default_wav.is_file() {
                        continue;
                    }
                    let default_ref_txt =
                        Self::read_optional_txt(&pack_dir.join("style_default_ref.txt"));

                    let mut styles = HashMap::new();
                    for style_key in ["default", "whisper", "dramatic", "amused"] {
                        let wav = pack_dir.join(format!("style_{style_key}.wav"));
                        if wav.is_file() {
                            let ref_text = Self::read_optional_txt(
                                &pack_dir.join(format!("style_{style_key}_ref.txt")),
                            )
                            .unwrap_or_default();
                            styles.insert(
                                style_key.to_string(),
                                VoiceStyleClip {
                                    wav_path: wav.to_string_lossy().into_owned(),
                                    ref_text,
                                },
                            );
                        }
                    }

                    let mut reactions = HashMap::new();
                    for reaction_key in ["sigh", "breath", "chuckle"] {
                        let wav = pack_dir.join(format!("react_{reaction_key}.wav"));
                        if wav.is_file() {
                            reactions.insert(
                                reaction_key.to_string(),
                                wav.to_string_lossy().into_owned(),
                            );
                        }
                    }

                    let (display_name, lang, desc) = match pack_id {
                        "narrador_david_mx" => (
                            "David — Narrador Misterio (Multi-Estilo)".to_string(),
                            "es-MX".to_string(),
                            Some(
                                "Pack multi-estilo mexicano con 4 actuaciones reales (narrador, susurro, dramático, burlón) + suspiro, respiración y risa reales"
                                    .to_string(),
                            ),
                        ),
                        "narrador_curiosidades_mx" => (
                            "Carlos — Narrador Curiosidades MX (Multi-Estilo)".to_string(),
                            "es-MX".to_string(),
                            Some(
                                "Pack multi-estilo mexicano dinámico para curiosidades, datos y storytelling (narrador, dramático, divertido, susurro)"
                                    .to_string(),
                            ),
                        ),
                        other => (
                            format!("Pack {other} (Multi-Estilo)"),
                            "es-MX".to_string(),
                            Some("Pack multi-estilo local con clips por actuación".to_string()),
                        ),
                    };

                    let lora_dir = pack_dir.join("lora_adapter");
                    let lora_adapter_path = if lora_dir.join("adapter_model.safetensors").is_file() {
                        Some(lora_dir.to_string_lossy().into_owned())
                    } else {
                        None
                    };

                    candidates.push(VoiceProfileRecord {
                        id: pack_id.to_string(),
                        name: display_name,
                        source: "voice_pack".to_string(),
                        ref_audio_path: default_wav.to_string_lossy().into_owned(),
                        ref_text: default_ref_txt,
                        description: desc,
                        instruct: None,
                        language: lang,
                        seed: None,
                        created_at: ts.clone(),
                        styles,
                        reactions,
                        lora_adapter_path,
                    });
                }
            }
        }

        // 0. Authentic Mexican & LatAm starter voices in data\voices_starter\*.wav
        if self.voices_starter_dir.is_dir() {
            let starter_meta: &[(&str, &str, &str, &str)] = &[
                (
                    "locutor_mx_jorge",
                    "Locutor Mexicano (Jorge)",
                    "es-MX",
                    "Voz masculina mexicana profunda y clara para narración",
                ),
                (
                    "locutora_mx_dalia",
                    "Locutora Mexicana (Dalia)",
                    "es-MX",
                    "Voz femenina mexicana cálida y comercial",
                ),
                (
                    "locutor_latam_alonso",
                    "Locutor Latino Comercial (Alonso)",
                    "es-419",
                    "Locutor latino neutro estilo broadcast y documental",
                ),
                (
                    "locutor_co_gonzalo",
                    "Locutor Colombiano (Gonzalo)",
                    "es-CO",
                    "Narrador colombiano cálido y expresivo",
                ),
                (
                    "locutor_ar_tomas",
                    "Locutor Rioplatense (Tomás)",
                    "es-AR",
                    "Narrador argentino rioplatense cercano",
                ),
            ];

            if let Ok(entries) = fs::read_dir(&self.voices_starter_dir) {
                let mut paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
                    .collect();
                paths.sort();

                for wav_path in paths {
                    let Some(stem) = wav_path.file_stem().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    let ref_txt = Self::read_optional_txt(
                        &self.voices_starter_dir.join(format!("{stem}_ref.txt")),
                    );
                    let (display_name, lang, desc) = starter_meta
                        .iter()
                        .find(|(id, _, _, _)| *id == stem)
                        .map(|(_, n, l, d)| ((*n).to_string(), (*l).to_string(), Some((*d).to_string())))
                        .unwrap_or_else(|| (format!("Voz {stem}"), "es-419".to_string(), None));

                    candidates.push(VoiceProfileRecord {
                        id: stem.to_string(),
                        name: display_name,
                        source: "starter_latam".to_string(),
                        ref_audio_path: wav_path.to_string_lossy().into_owned(),
                        ref_text: ref_txt,
                        description: desc,
                        instruct: None,
                        language: lang,
                        seed: None,
                        created_at: ts.clone(),
                        styles: HashMap::new(),
                        reactions: HashMap::new(),
                        lora_adapter_path: None,
                    });
                }
            }
        }

        // 1. Built-in niche reference WAVs in director\refs\*.wav (Peninsular Spanish)
        if self.refs_dir.is_dir() {
            if let Ok(entries) = fs::read_dir(&self.refs_dir) {
                let mut paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
                    .collect();
                paths.sort();

                for wav_path in paths {
                    let Some(stem) = wav_path.file_stem().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    let ref_txt =
                        Self::read_optional_txt(&self.refs_dir.join(format!("{stem}_ref.txt")));
                    let desc_txt =
                        Self::read_optional_txt(&self.refs_dir.join(format!("{stem}_desc.txt")));
                    let display_name = match stem {
                        "terror" => "Narrador Terror (España)".to_string(),
                        "animado" => "Narrador Animado (España)".to_string(),
                        "curiosidad" => "Narrador Curiosidad (España)".to_string(),
                        other => format!("Narrador {other} (España)"),
                    };
                    candidates.push(VoiceProfileRecord {
                        id: stem.to_string(),
                        name: display_name,
                        source: "director_refs".to_string(),
                        ref_audio_path: wav_path.to_string_lossy().into_owned(),
                        ref_text: ref_txt,
                        description: desc_txt,
                        instruct: None,
                        language: "es-ES".to_string(),
                        seed: None,
                        created_at: ts.clone(),
                        styles: HashMap::new(),
                        reactions: HashMap::new(),
                        lora_adapter_path: None,
                    });
                }
            }
        }

        // 2. Read-only import from legacy data\omnivoice.db::voice_profiles
        if self.legacy_omnivoice_db.is_file() {
            if let Ok(legacy_conn) = Connection::open_with_flags(
                &self.legacy_omnivoice_db,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            ) {
                if let Ok(mut stmt) = legacy_conn.prepare(
                    "SELECT id, name, ref_audio_path, ref_text, instruct, language, seed, description FROM voice_profiles",
                ) {
                    if let Ok(rows) = stmt.query_map([], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, Option<String>>(2)?,
                            row.get::<_, Option<String>>(3)?,
                            row.get::<_, Option<String>>(4)?,
                            row.get::<_, Option<String>>(5)?,
                            row.get::<_, Option<i64>>(6)?,
                            row.get::<_, Option<String>>(7)?,
                        ))
                    }) {
                        for r in rows.flatten() {
                            let (id, name, raw_audio, ref_text, instruct, lang, seed, desc) = r;
                            let Some(raw_audio_str) =
                                raw_audio.filter(|s| !s.trim().is_empty())
                            else {
                                continue;
                            };
                            let candidate_path = PathBuf::from(&raw_audio_str);
                            let resolved = if candidate_path.is_absolute() {
                                candidate_path
                            } else {
                                self.legacy_voices_dir.join(&raw_audio_str)
                            };
                            if !resolved.is_file() {
                                continue;
                            }
                            let norm_lang = match lang.as_deref().unwrap_or("es").to_lowercase().as_str() {
                                "english" | "en" => "en".to_string(),
                                "spanish" | "es" => "es".to_string(),
                                "auto" | "" => "es".to_string(),
                                other => other.to_string(),
                            };
                            candidates.push(VoiceProfileRecord {
                                id,
                                name,
                                source: "omnivoice_db".to_string(),
                                ref_audio_path: resolved.to_string_lossy().into_owned(),
                                ref_text: ref_text.filter(|s| !s.trim().is_empty()),
                                description: desc.filter(|s| !s.trim().is_empty()),
                                instruct: instruct.filter(|s| !s.trim().is_empty()),
                                language: norm_lang,
                                seed,
                                created_at: ts.clone(),
                                styles: HashMap::new(),
                                reactions: HashMap::new(),
                                lora_adapter_path: None,
                            });
                        }
                    }
                }
            }
        }

        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let mut inserted = 0usize;
        for v in candidates {
            let changed = conn
                .execute(
                    r#"
                    INSERT OR IGNORE INTO voices (
                        id, name, source, ref_audio_path, ref_text, description, instruct, language, seed, lora_adapter_path, created_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                    "#,
                    params![
                        v.id,
                        v.name,
                        v.source,
                        v.ref_audio_path,
                        v.ref_text,
                        v.description,
                        v.instruct,
                        v.language,
                        v.seed,
                        v.lora_adapter_path,
                        v.created_at
                    ],
                )
                .map_err(sql_err)?;
            inserted += changed;

            if v.source == "voice_pack" {
                conn.execute(
                    r#"
                    UPDATE voices
                    SET name = ?2, ref_audio_path = ?3, ref_text = ?4, description = ?5, language = ?6
                    WHERE id = ?1 AND source = 'voice_pack'
                    "#,
                    params![
                        v.id,
                        v.name,
                        v.ref_audio_path,
                        v.ref_text,
                        v.description,
                        v.language
                    ],
                )
                .map_err(sql_err)?;
                if let Some(ref pack_lora) = v.lora_adapter_path {
                    let existing_lora: Option<String> = conn
                        .query_row(
                            "SELECT lora_adapter_path FROM voices WHERE id = ?1",
                            params![v.id],
                            |row| row.get(0),
                        )
                        .optional()
                        .map_err(sql_err)?
                        .flatten();
                    let needs_attach = existing_lora
                        .as_deref()
                        .map(|s| s.trim().is_empty() || !Self::lora_weights_exist(s))
                        .unwrap_or(true);
                    if needs_attach {
                        conn.execute(
                            "UPDATE voices SET lora_adapter_path = ?2 WHERE id = ?1",
                            params![v.id, pack_lora],
                        )
                        .map_err(sql_err)?;
                    }
                }
                for (style_key, clip) in &v.styles {
                    conn.execute(
                        r#"
                        INSERT INTO voice_styles (voice_id, style_key, wav_path, ref_text)
                        VALUES (?1, ?2, ?3, ?4)
                        ON CONFLICT(voice_id, style_key) DO UPDATE SET
                            wav_path = excluded.wav_path,
                            ref_text = excluded.ref_text
                        "#,
                        params![v.id, style_key, clip.wav_path, clip.ref_text],
                    )
                    .map_err(sql_err)?;
                }
                for (reaction_key, wav_path) in &v.reactions {
                    conn.execute(
                        r#"
                        INSERT INTO voice_reactions (voice_id, reaction_key, wav_path)
                        VALUES (?1, ?2, ?3)
                        ON CONFLICT(voice_id, reaction_key) DO UPDATE SET
                            wav_path = excluded.wav_path
                        "#,
                        params![v.id, reaction_key, wav_path],
                    )
                    .map_err(sql_err)?;
                }
            } else {
                for (style_key, clip) in &v.styles {
                    let _ = conn.execute(
                        r#"
                        INSERT OR IGNORE INTO voice_styles (voice_id, style_key, wav_path, ref_text)
                        VALUES (?1, ?2, ?3, ?4)
                        "#,
                        params![v.id, style_key, clip.wav_path, clip.ref_text],
                    );
                }
                for (reaction_key, wav_path) in &v.reactions {
                    let _ = conn.execute(
                        r#"
                        INSERT OR IGNORE INTO voice_reactions (voice_id, reaction_key, wav_path)
                        VALUES (?1, ?2, ?3)
                        "#,
                        params![v.id, reaction_key, wav_path],
                    );
                }
            }
        }

        // Idempotently clarify Peninsular Spanish accent on untouched legacy director_refs rows
        for (id, new_name) in [
            ("terror", "Narrador Terror (España)"),
            ("animado", "Narrador Animado (España)"),
            ("curiosidad", "Narrador Curiosidad (España)"),
        ] {
            let _ = conn.execute(
                "UPDATE voices SET name = ?1, language = 'es-ES' WHERE id = ?2 AND source = 'director_refs' AND name LIKE 'Referencia %'",
                params![new_name, id],
            );
        }

        Ok(inserted)
    }

    fn list_voices(&self) -> Result<Vec<VoiceProfileRecord>, DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let mut stmt = conn
            .prepare(
                r#"
                SELECT id, name, source, ref_audio_path, ref_text, description, instruct, language, seed, created_at, lora_adapter_path
                FROM voices
                ORDER BY
                    CASE
                        WHEN id = 'narrador_david_mx' THEN 0
                        WHEN source = 'voice_pack' THEN 1
                        WHEN EXISTS (SELECT 1 FROM voice_styles vs WHERE vs.voice_id = voices.id) THEN 2
                        WHEN id = 'locutor_mx_jorge' THEN 3
                        WHEN source = 'starter_latam' THEN 4
                        WHEN source IN ('uploaded', 'ai_designed', 'custom') THEN 5
                        WHEN source = 'director_refs' THEN 6
                        ELSE 7
                    END ASC,
                    id ASC
                "#,
            )
            .map_err(sql_err)?;
        let mut voices: Vec<VoiceProfileRecord> = stmt
            .query_map([], |row| {
                Ok(VoiceProfileRecord {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    source: row.get(2)?,
                    ref_audio_path: row.get(3)?,
                    ref_text: row.get(4)?,
                    description: row.get(5)?,
                    instruct: row.get(6)?,
                    language: row.get(7)?,
                    seed: row.get(8)?,
                    created_at: row.get(9)?,
                    styles: HashMap::new(),
                    reactions: HashMap::new(),
                    lora_adapter_path: row.get(10)?,
                })
            })
            .map_err(sql_err)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(sql_err)?;

        // Bulk-load styles and reactions in 2 queries instead of 2*N per voice.
        let mut styles_by_voice: HashMap<String, HashMap<String, VoiceStyleClip>> = HashMap::new();
        {
            let mut s_stmt = conn
                .prepare("SELECT voice_id, style_key, wav_path, ref_text FROM voice_styles")
                .map_err(sql_err)?;
            let s_rows = s_stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        VoiceStyleClip {
                            wav_path: row.get(2)?,
                            ref_text: row.get(3)?,
                        },
                    ))
                })
                .map_err(sql_err)?;
            for item in s_rows {
                let (vid, skey, clip) = item.map_err(sql_err)?;
                styles_by_voice.entry(vid).or_default().insert(skey, clip);
            }
        }
        let mut reactions_by_voice: HashMap<String, HashMap<String, String>> = HashMap::new();
        {
            let mut r_stmt = conn
                .prepare("SELECT voice_id, reaction_key, wav_path FROM voice_reactions")
                .map_err(sql_err)?;
            let r_rows = r_stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                })
                .map_err(sql_err)?;
            for item in r_rows {
                let (vid, rkey, path) = item.map_err(sql_err)?;
                reactions_by_voice.entry(vid).or_default().insert(rkey, path);
            }
        }
        for voice in &mut voices {
            if let Some(s) = styles_by_voice.remove(&voice.id) {
                voice.styles = s;
            }
            if let Some(r) = reactions_by_voice.remove(&voice.id) {
                voice.reactions = r;
            }
        }

        Ok(voices)
    }

    fn get_voice(&self, id: &str) -> Result<Option<VoiceProfileRecord>, DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let mut found = conn
            .query_row(
                "SELECT id, name, source, ref_audio_path, ref_text, description, instruct, language, seed, created_at, lora_adapter_path FROM voices WHERE id = ?1",
                params![id],
                |row| {
                    Ok(VoiceProfileRecord {
                        id: row.get(0)?,
                        name: row.get(1)?,
                        source: row.get(2)?,
                        ref_audio_path: row.get(3)?,
                        ref_text: row.get(4)?,
                        description: row.get(5)?,
                        instruct: row.get(6)?,
                        language: row.get(7)?,
                        seed: row.get(8)?,
                        created_at: row.get(9)?,
                        styles: HashMap::new(),
                        reactions: HashMap::new(),
                        lora_adapter_path: row.get(10)?,
                    })
                },
            )
            .optional()
            .map_err(sql_err)?;

        if let Some(ref mut voice) = found {
            voice.styles = Self::load_voice_styles(&conn, &voice.id)?;
            voice.reactions = Self::load_voice_reactions(&conn, &voice.id)?;
        }

        Ok(found)
    }

    fn upsert_voice(&self, voice: &VoiceProfileRecord) -> Result<(), DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let ts = if voice.created_at.is_empty() {
            now_iso()
        } else {
            voice.created_at.clone()
        };
        conn.execute(
            r#"
            INSERT INTO voices (
                id, name, source, ref_audio_path, ref_text, description, instruct, language, seed, lora_adapter_path, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                source = excluded.source,
                ref_audio_path = excluded.ref_audio_path,
                ref_text = excluded.ref_text,
                description = excluded.description,
                instruct = excluded.instruct,
                language = excluded.language,
                seed = excluded.seed,
                lora_adapter_path = excluded.lora_adapter_path
            "#,
            params![
                voice.id,
                voice.name,
                voice.source,
                voice.ref_audio_path,
                voice.ref_text,
                voice.description,
                voice.instruct,
                voice.language,
                voice.seed,
                voice.lora_adapter_path,
                ts
            ],
        )
        .map_err(sql_err)?;
        Ok(())
    }

    fn update_voice(
        &self,
        id: &str,
        patch: &VoicePatch,
    ) -> Result<Option<VoiceProfileRecord>, DomainError> {
        let existing = match self.get_voice(id)? {
            Some(v) => v,
            None => return Ok(None),
        };

        let clean_opt = |o: Option<String>| -> Option<String> {
            o.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
        };

        let name = match &patch.name {
            Some(n) => {
                let trimmed = n.trim().to_string();
                if trimmed.is_empty() {
                    return Err(DomainError::Validation(
                        "El nombre de la voz no puede estar vacío.".into(),
                    ));
                }
                trimmed
            }
            None => existing.name,
        };
        let language = match &patch.language {
            Some(l) if !l.trim().is_empty() => l.trim().to_string(),
            _ => existing.language,
        };
        let description = match &patch.description {
            Some(d) => clean_opt(d.clone()),
            None => existing.description,
        };
        let instruct = match &patch.instruct {
            Some(i) => clean_opt(i.clone()),
            None => existing.instruct,
        };
        let ref_text = match &patch.ref_text {
            Some(rt) => clean_opt(rt.clone()),
            None => existing.ref_text,
        };

        {
            let conn = self
                .conn
                .lock()
                .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
            conn.execute(
                r#"
                UPDATE voices SET
                    name = ?1,
                    language = ?2,
                    description = ?3,
                    instruct = ?4,
                    ref_text = ?5
                WHERE id = ?6
                "#,
                params![name, language, description, instruct, ref_text, id],
            )
            .map_err(sql_err)?;
        }

        self.get_voice(id)
    }

    fn delete_voice(&self, id: &str) -> Result<Option<VoiceProfileRecord>, DomainError> {
        let existing = match self.get_voice(id)? {
            Some(v) => v,
            None => return Ok(None),
        };
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let _ = conn.execute("DELETE FROM voice_styles WHERE voice_id = ?1", params![id]);
        let _ = conn.execute(
            "DELETE FROM voice_reactions WHERE voice_id = ?1",
            params![id],
        );
        let deleted = conn
            .execute("DELETE FROM voices WHERE id = ?1", params![id])
            .map_err(sql_err)?;
        if deleted > 0 {
            Ok(Some(existing))
        } else {
            Ok(None)
        }
    }

    fn upsert_voice_style(
        &self,
        voice_id: &str,
        style_key: &str,
        clip: &VoiceStyleClip,
    ) -> Result<(), DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        conn.execute(
            r#"
            INSERT INTO voice_styles (voice_id, style_key, wav_path, ref_text)
            VALUES (?1, ?2, ?3, ?4)
            ON CONFLICT(voice_id, style_key) DO UPDATE SET
                wav_path = excluded.wav_path,
                ref_text = excluded.ref_text
            "#,
            params![voice_id, style_key, clip.wav_path, clip.ref_text],
        )
        .map_err(sql_err)?;
        Ok(())
    }

    fn delete_voice_style(&self, voice_id: &str, style_key: &str) -> Result<(), DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        conn.execute(
            "DELETE FROM voice_styles WHERE voice_id = ?1 AND style_key = ?2",
            params![voice_id, style_key],
        )
        .map_err(sql_err)?;
        Ok(())
    }

    fn upsert_voice_reaction(
        &self,
        voice_id: &str,
        reaction_key: &str,
        wav_path: &str,
    ) -> Result<(), DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        conn.execute(
            r#"
            INSERT INTO voice_reactions (voice_id, reaction_key, wav_path)
            VALUES (?1, ?2, ?3)
            ON CONFLICT(voice_id, reaction_key) DO UPDATE SET
                wav_path = excluded.wav_path
            "#,
            params![voice_id, reaction_key, wav_path],
        )
        .map_err(sql_err)?;
        Ok(())
    }

    fn delete_voice_reaction(&self, voice_id: &str, reaction_key: &str) -> Result<(), DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        conn.execute(
            "DELETE FROM voice_reactions WHERE voice_id = ?1 AND reaction_key = ?2",
            params![voice_id, reaction_key],
        )
        .map_err(sql_err)?;
        Ok(())
    }

    fn set_voice_lora(&self, voice_id: &str, lora_path: Option<&str>) -> Result<(), DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let cleaned = lora_path
            .map(str::trim)
            .filter(|s| !s.is_empty());
        conn.execute(
            "UPDATE voices SET lora_adapter_path = ?1 WHERE id = ?2",
            params![cleaned, voice_id],
        )
        .map_err(sql_err)?;
        Ok(())
    }

    fn save_speech(&self, speech: &SpeechRecord) -> Result<SpeechRecord, DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let id = if speech.id.trim().is_empty() {
            Uuid::new_v4().to_string()
        } else {
            speech.id.clone()
        };
        let ts = if speech.created_at.trim().is_empty() {
            now_iso()
        } else {
            speech.created_at.clone()
        };
        let engine = if speech.engine.trim().is_empty() {
            "voxcpm2".to_string()
        } else {
            speech.engine.clone()
        };
        let accent = if speech.accent.trim().is_empty() {
            "auto".to_string()
        } else {
            speech.accent.clone()
        };
        let quality_mode = if speech.quality_mode.trim().is_empty() {
            "studio".to_string()
        } else {
            speech.quality_mode.clone()
        };
        let guidance_scale = if speech.guidance_scale.is_finite() && speech.guidance_scale > 0.0 {
            speech.guidance_scale
        } else {
            2.1
        };
        conn.execute(
            r#"
            INSERT INTO speeches (
                id, title, raw_tagged_text, voice_id, engine, niche, accent, quality_mode, guidance_scale,
                stability, similarity, speed, seed, master_enabled, audio_path, captions_path,
                duration_seconds, wpm, lufs, phrases_json, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                raw_tagged_text = excluded.raw_tagged_text,
                voice_id = excluded.voice_id,
                engine = excluded.engine,
                niche = excluded.niche,
                accent = excluded.accent,
                quality_mode = excluded.quality_mode,
                guidance_scale = excluded.guidance_scale,
                stability = excluded.stability,
                similarity = excluded.similarity,
                speed = excluded.speed,
                seed = excluded.seed,
                master_enabled = excluded.master_enabled,
                audio_path = excluded.audio_path,
                captions_path = excluded.captions_path,
                duration_seconds = excluded.duration_seconds,
                wpm = excluded.wpm,
                lufs = excluded.lufs,
                phrases_json = excluded.phrases_json
            "#,
            params![
                id,
                speech.title,
                speech.raw_tagged_text,
                speech.voice_id,
                engine,
                speech.niche,
                accent,
                quality_mode,
                guidance_scale,
                speech.stability,
                speech.similarity,
                speech.speed,
                speech.seed,
                if speech.master_enabled { 1 } else { 0 },
                speech.audio_path,
                speech.captions_path,
                speech.duration_seconds,
                speech.wpm,
                speech.lufs,
                speech.phrases_json,
                ts
            ],
        )
        .map_err(sql_err)?;

        let mut saved = speech.clone();
        saved.id = id;
        saved.engine = engine;
        saved.accent = accent;
        saved.quality_mode = quality_mode;
        saved.guidance_scale = guidance_scale;
        saved.created_at = ts;
        Ok(saved)
    }

    fn update_speech(&self, speech: &SpeechRecord) -> Result<SpeechRecord, DomainError> {
        {
            let conn = self
                .conn
                .lock()
                .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
            let changed = conn
                .execute(
                    r#"
                    UPDATE speeches SET
                        duration_seconds = ?1,
                        wpm = ?2,
                        lufs = ?3,
                        phrases_json = ?4
                    WHERE id = ?5
                    "#,
                    params![
                        speech.duration_seconds,
                        speech.wpm,
                        speech.lufs,
                        speech.phrases_json,
                        speech.id
                    ],
                )
                .map_err(sql_err)?;
            if changed == 0 {
                return Err(DomainError::Validation(format!(
                    "Discurso '{}' no encontrado para actualizar.",
                    speech.id
                )));
            }
        }
        self.get_speech(&speech.id)?
            .ok_or_else(|| DomainError::Adapter("Discurso desapareció tras actualizar.".into()))
    }

    fn list_speeches(&self) -> Result<Vec<SpeechRecord>, DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let mut stmt = conn
            .prepare(
                r#"
                SELECT id, title, raw_tagged_text, voice_id, engine, niche, accent, quality_mode, guidance_scale,
                       stability, similarity, speed, seed, master_enabled, audio_path, captions_path,
                       duration_seconds, wpm, lufs, phrases_json, created_at
                FROM speeches
                ORDER BY created_at DESC, rowid DESC
                "#,
            )
            .map_err(sql_err)?;
        let rows = stmt
            .query_map([], |row| {
                Ok(SpeechRecord {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    raw_tagged_text: row.get(2)?,
                    voice_id: row.get(3)?,
                    engine: row.get(4)?,
                    niche: row.get(5)?,
                    accent: row.get(6)?,
                    quality_mode: row.get(7)?,
                    guidance_scale: row.get(8)?,
                    stability: row.get(9)?,
                    similarity: row.get(10)?,
                    speed: row.get(11)?,
                    seed: row.get(12)?,
                    master_enabled: row.get::<_, i64>(13)? != 0,
                    audio_path: row.get(14)?,
                    captions_path: row.get(15)?,
                    duration_seconds: row.get(16)?,
                    wpm: row.get(17)?,
                    lufs: row.get(18)?,
                    phrases_json: row.get(19)?,
                    created_at: row.get(20)?,
                })
            })
            .map_err(sql_err)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(sql_err)
    }

    fn get_speech(&self, id: &str) -> Result<Option<SpeechRecord>, DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        conn.query_row(
            r#"
            SELECT id, title, raw_tagged_text, voice_id, engine, niche, accent, quality_mode, guidance_scale,
                   stability, similarity, speed, seed, master_enabled, audio_path, captions_path,
                   duration_seconds, wpm, lufs, phrases_json, created_at
            FROM speeches
            WHERE id = ?1
            "#,
            params![id],
            |row| {
                Ok(SpeechRecord {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    raw_tagged_text: row.get(2)?,
                    voice_id: row.get(3)?,
                    engine: row.get(4)?,
                    niche: row.get(5)?,
                    accent: row.get(6)?,
                    quality_mode: row.get(7)?,
                    guidance_scale: row.get(8)?,
                    stability: row.get(9)?,
                    similarity: row.get(10)?,
                    speed: row.get(11)?,
                    seed: row.get(12)?,
                    master_enabled: row.get::<_, i64>(13)? != 0,
                    audio_path: row.get(14)?,
                    captions_path: row.get(15)?,
                    duration_seconds: row.get(16)?,
                    wpm: row.get(17)?,
                    lufs: row.get(18)?,
                    phrases_json: row.get(19)?,
                    created_at: row.get(20)?,
                })
            },
        )
        .optional()
        .map_err(sql_err)
    }

    fn delete_speech(&self, id: &str) -> Result<bool, DomainError> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| DomainError::Adapter("Mutex SQLite envenenado".into()))?;
        let deleted = conn
            .execute("DELETE FROM speeches WHERE id = ?1", params![id])
            .map_err(sql_err)?;
        Ok(deleted > 0)
    }
}
