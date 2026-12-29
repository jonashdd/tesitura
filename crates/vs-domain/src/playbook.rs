use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::DomainError;
use crate::text::strip_accents_lower;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DetectionRules {
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub patterns: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Playbook {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub description: String,
    pub language_hint: String,
    pub detection: DetectionRules,
    pub target_wpm: [f32; 2],
    pub loudness_lufs: f32,
    pub true_peak_db: f32,
    pub default_engine: String,
    pub fallback_engine: String,
    pub default_pause_ms: u32,
    pub hook_pause_ms: u32,
    pub min_pause_ms: u32,
    pub max_pause_ms: u32,
    #[serde(default)]
    pub allowed_reactions: Vec<String>,
    pub allows_whisper: bool,
    pub default_direction_en: String,
    pub delivery_brief: String,
    #[serde(default)]
    pub llm_guidance: Vec<String>,
    #[serde(default)]
    pub reference_hint: String,
}

#[derive(Debug, Clone, Default)]
pub struct PlaybookCatalog {
    pub books: HashMap<String, Playbook>,
    alias_map: HashMap<String, String>,
}

fn compact_key(s: &str) -> String {
    strip_accents_lower(s)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

impl PlaybookCatalog {
    pub fn from_playbooks(list: Vec<Playbook>) -> Self {
        let mut books = HashMap::new();
        let mut alias_map = HashMap::new();
        for pb in list {
            alias_map.insert(compact_key(&pb.id), pb.id.clone());
            alias_map.insert(compact_key(&pb.name), pb.id.clone());
            for alias in &pb.aliases {
                alias_map.insert(compact_key(alias), pb.id.clone());
            }
            books.insert(pb.id.clone(), pb);
        }
        Self { books, alias_map }
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self, DomainError> {
        let entries = fs::read_dir(dir)
            .map_err(|e| DomainError::Io(format!("No se pudo leer {}: {e}", dir.display())))?;
        let mut list = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| DomainError::Io(e.to_string()))?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let raw = fs::read_to_string(&path)
                .map_err(|e| DomainError::Io(format!("Error leyendo {}: {e}", path.display())))?;
            let pb: Playbook = serde_json::from_str(&raw).map_err(|e| {
                DomainError::Validation(format!("Playbook inválido {}: {e}", path.display()))
            })?;
            list.push(pb);
        }
        if list.is_empty() {
            return Err(DomainError::Validation(format!(
                "No se encontraron playbooks JSON en {}",
                dir.display()
            )));
        }
        Ok(Self::from_playbooks(list))
    }

    pub fn resolve(&self, raw: &str) -> Option<&Playbook> {
        let key = compact_key(raw);
        if key.is_empty() {
            return None;
        }
        let id = self.alias_map.get(&key)?;
        self.books.get(id)
    }

    pub fn ordered(&self) -> Vec<&Playbook> {
        let mut v: Vec<&Playbook> = self.books.values().collect();
        v.sort_by(|a, b| a.id.cmp(&b.id));
        v
    }
}
