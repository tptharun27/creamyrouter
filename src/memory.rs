use std::collections::HashMap;
use std::path::PathBuf;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::compression::cosine_similarity_text;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryItem {
    pub key: String,
    pub value: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemorySearchHit {
    pub key: String,
    pub value: String,
    pub score: f64,
    pub updated_at: DateTime<Utc>,
}

pub struct PersistentMemoryStore {
    entries: HashMap<String, MemoryItem>,
    persist_path: Option<PathBuf>,
}

impl PersistentMemoryStore {
    pub fn new(persist_path: Option<PathBuf>) -> Self {
        let mut entries = HashMap::new();
        if let Some(p) = &persist_path {
            if p.exists() {
                if let Ok(raw) = std::fs::read_to_string(p) {
                    if let Ok(loaded) = serde_json::from_str::<HashMap<String, MemoryItem>>(&raw) {
                        entries = loaded;
                    }
                }
            }
        }
        Self {
            entries,
            persist_path,
        }
    }

    pub fn set(&mut self, key: String, value: String, tags: Vec<String>) {
        self.entries.insert(
            key.clone(),
            MemoryItem {
                key,
                value,
                tags,
                updated_at: Utc::now(),
            },
        );
        self.save();
    }

    pub fn get(&self, key: &str) -> Option<&MemoryItem> {
        self.entries.get(key)
    }

    pub fn delete(&mut self, key: &str) -> bool {
        let removed = self.entries.remove(key).is_some();
        if removed {
            self.save();
        }
        removed
    }

    pub fn list(&self) -> Vec<MemoryItem> {
        let mut items: Vec<MemoryItem> = self.entries.values().cloned().collect();
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        items
    }

    /// Combines BM25-like exact keyword overlap + cosine trigram similarity for persistent FTS+semantic retrieval.
    pub fn search(&self, query: &str, limit: usize) -> Vec<MemorySearchHit> {
        let q_lower = query.to_lowercase();
        let q_terms: Vec<&str> = q_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 2)
            .collect();

        let mut hits: Vec<MemorySearchHit> = self
            .entries
            .values()
            .filter_map(|item| {
                let haystack = format!("{} {} {}", item.key, item.tags.join(" "), item.value);
                let h_lower = haystack.to_lowercase();
                let kw_hits = q_terms.iter().filter(|t| h_lower.contains(**t)).count() as f64;
                let kw_score = if q_terms.is_empty() {
                    0.0
                } else {
                    kw_hits / q_terms.len() as f64
                };
                let cos_score = cosine_similarity_text(query, &haystack);
                let combined = (kw_score * 0.65) + (cos_score * 0.35);
                if combined > 0.05 {
                    Some(MemorySearchHit {
                        key: item.key.clone(),
                        value: item.value.clone(),
                        score: (combined * 1000.0).round() / 1000.0,
                        updated_at: item.updated_at,
                    })
                } else {
                    None
                }
            })
            .collect();

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(limit.max(1));
        hits
    }

    fn save(&self) {
        let Some(p) = &self.persist_path else {
            return;
        };
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.entries) {
            let _ = std::fs::write(p, json);
        }
    }
}
