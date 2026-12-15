use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::compression::cosine_similarity_text;
use crate::types::{ChatCompletionRequest, ChatCompletionResponse, RouterClassification};

#[derive(Debug, Clone)]
struct CacheEntry<V> {
    value: V,
    expires_at: Instant,
    prompt_sig: String,
    model_scope: String,
    has_tools: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedResponseEntry {
    key: String,
    prompt_sig: String,
    model_scope: String,
    has_tools: bool,
    expires_epoch_secs: i64,
    value: ChatCompletionResponse,
}

pub struct TtlCache<V: Clone> {
    max_entries: usize,
    ttl: Duration,
    map: HashMap<String, CacheEntry<V>>,
    order: VecDeque<String>,
}

impl<V: Clone> TtlCache<V> {
    pub fn new(max_entries: usize, ttl_secs: u64) -> Self {
        Self {
            max_entries: max_entries.max(16),
            ttl: Duration::from_secs(ttl_secs.max(10)),
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn get(&mut self, key: &str) -> Option<V> {
        let now = Instant::now();
        if let Some(entry) = self.map.get(key) {
            if entry.expires_at > now {
                return Some(entry.value.clone());
            }
        }
        self.map.remove(key);
        None
    }

    pub fn insert(&mut self, key: String, value: V) {
        self.insert_with_meta(key, value, String::new(), String::new(), false);
    }

    pub fn insert_with_meta(
        &mut self,
        key: String,
        value: V,
        prompt_sig: String,
        model_scope: String,
        has_tools: bool,
    ) {
        let now = Instant::now();
        if !self.map.contains_key(&key) {
            while self.map.len() >= self.max_entries {
                if let Some(oldest) = self.order.pop_front() {
                    self.map.remove(&oldest);
                } else {
                    break;
                }
            }
            self.order.push_back(key.clone());
        }
        self.map.insert(
            key,
            CacheEntry {
                value,
                expires_at: now + self.ttl,
                prompt_sig,
                model_scope,
                has_tools,
            },
        );
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }

    pub fn len(&self) -> usize {
        let now = Instant::now();
        self.map.values().filter(|v| v.expires_at > now).count()
    }
}

pub struct PersistentResponseCache {
    inner: TtlCache<ChatCompletionResponse>,
    persist_path: Option<PathBuf>,
}

impl PersistentResponseCache {
    pub fn new(max_entries: usize, ttl_secs: u64, persist_path: Option<PathBuf>) -> Self {
        let mut inner = TtlCache::new(max_entries, ttl_secs);
        if let Some(p) = &persist_path {
            if p.exists() {
                if let Ok(raw) = std::fs::read_to_string(p) {
                    if let Ok(entries) = serde_json::from_str::<Vec<PersistedResponseEntry>>(&raw) {
                        let now_epoch = Utc::now().timestamp();
                        for e in entries {
                            let rem = e.expires_epoch_secs - now_epoch;
                            if rem > 0 {
                                inner.map.insert(
                                    e.key.clone(),
                                    CacheEntry {
                                        value: e.value,
                                        expires_at: Instant::now() + Duration::from_secs(rem as u64),
                                        prompt_sig: e.prompt_sig,
                                        model_scope: e.model_scope,
                                        has_tools: e.has_tools,
                                    },
                                );
                                inner.order.push_back(e.key);
                            }
                        }
                    }
                }
            }
        }
        Self {
            inner,
            persist_path,
        }
    }

    pub fn get_exact(&mut self, key: &str) -> Option<ChatCompletionResponse> {
        self.inner.get(key)
    }

    pub fn get_semantic(
        &mut self,
        prompt_sig: &str,
        model_scope: &str,
        has_tools: bool,
        threshold: f64,
    ) -> Option<(ChatCompletionResponse, f64)> {
        if prompt_sig.trim().len() < 16 {
            return None;
        }
        let now = Instant::now();
        let mut best: Option<(f64, ChatCompletionResponse)> = None;
        for entry in self.inner.map.values() {
            if entry.expires_at <= now
                || entry.has_tools != has_tools
                || entry.model_scope != model_scope
                || entry.prompt_sig.is_empty()
            {
                continue;
            }
            let sim = cosine_similarity_text(prompt_sig, &entry.prompt_sig);
            if sim >= threshold && best.as_ref().is_none_or(|(b, _)| sim > *b) {
                best = Some((sim, entry.value.clone()));
            }
        }
        best.map(|(s, v)| (v, s))
    }

    pub fn insert(
        &mut self,
        key: String,
        value: ChatCompletionResponse,
        prompt_sig: String,
        model_scope: String,
        has_tools: bool,
    ) {
        self.inner
            .insert_with_meta(key, value, prompt_sig, model_scope, has_tools);
        self.save();
    }

    pub fn clear(&mut self) {
        self.inner.clear();
        self.save();
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    fn save(&self) {
        let Some(p) = &self.persist_path else {
            return;
        };
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let now = Instant::now();
        let now_epoch = Utc::now().timestamp();
        let entries: Vec<PersistedResponseEntry> = self
            .inner
            .map
            .iter()
            .filter_map(|(k, v)| {
                if v.expires_at <= now {
                    return None;
                }
                let rem = v.expires_at.saturating_duration_since(now).as_secs() as i64;
                Some(PersistedResponseEntry {
                    key: k.clone(),
                    prompt_sig: v.prompt_sig.clone(),
                    model_scope: v.model_scope.clone(),
                    has_tools: v.has_tools,
                    expires_epoch_secs: now_epoch + rem,
                    value: v.value.clone(),
                })
            })
            .collect();
        if let Ok(json) = serde_json::to_string(&entries) {
            let _ = std::fs::write(p, json);
        }
    }
}

pub fn completion_cache_key(req: &ChatCompletionRequest, strategy_name: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(req.model.trim().as_bytes());
    hasher.update(b"|");
    hasher.update(strategy_name.as_bytes());
    hasher.update(b"|");
    for msg in &req.messages {
        hasher.update(msg.role.as_bytes());
        hasher.update(b":");
        hasher.update(msg.text_content().trim().as_bytes());
        hasher.update(b"\n");
    }
    if let Some(tools) = &req.tools {
        if let Ok(json) = serde_json::to_string(tools) {
            hasher.update(json.as_bytes());
        }
    }
    hex::encode(hasher.finalize())
}

pub fn classification_cache_key(prompt: &str, has_tools: bool) -> String {
    let mut hasher = Sha256::new();
    let normalized = prompt.trim().to_lowercase();
    hasher.update(normalized.as_bytes());
    hasher.update(if has_tools {
        b"|tools".as_slice()
    } else {
        b"|notools".as_slice()
    });
    hex::encode(hasher.finalize())
}

pub type ClassificationCache = TtlCache<RouterClassification>;
