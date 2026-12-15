use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::types::ChatMessage;

/// Lightweight multi-stage prompt compressor:
/// - Collapses excessive whitespace and blank lines
/// - Removes repeated identical sentences across messages
/// - Minifies raw JSON blobs when embedded in tool responses
pub fn compress_messages(messages: &[ChatMessage]) -> (Vec<ChatMessage>, usize) {
    let before_chars: usize = messages.iter().map(|m| m.text_content().len()).sum();
    let mut seen_sentences: HashSet<String> = HashSet::new();

    let compressed: Vec<ChatMessage> = messages
        .iter()
        .map(|msg| {
            let raw = msg.text_content();
            if raw.is_empty() {
                return msg.clone();
            }

            let mut out_lines = Vec::new();
            let mut prev_blank = false;

            for line in raw.lines() {
                let trimmed = line.trim_end();
                if trimmed.is_empty() {
                    if !prev_blank {
                        out_lines.push(String::new());
                    }
                    prev_blank = true;
                    continue;
                }
                prev_blank = false;

                // Collapse repeated boilerplate sentences >= 48 chars across non-user/code blocks
                let norm = trimmed.trim().to_lowercase();
                if msg.role != "assistant"
                    && norm.len() >= 48
                    && !trimmed.starts_with("```")
                    && !seen_sentences.insert(norm)
                {
                    continue;
                }

                // Collapse excessive internal spaces outside code lines
                let collapsed = if trimmed.starts_with("  ") || trimmed.contains('\t') {
                    trimmed.to_string()
                } else {
                    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
                };
                out_lines.push(collapsed);
            }

            let mut joined = out_lines.join("\n").trim().to_string();
            if msg.role == "tool" {
                if let Ok(val) = serde_json::from_str::<Value>(&joined) {
                    joined = val.to_string();
                }
            }

            let mut next = msg.clone();
            if joined.len() < raw.len() {
                next.content = Some(Value::String(joined));
            }
            next
        })
        .collect();

    let after_chars: usize = compressed.iter().map(|m| m.text_content().len()).sum();
    (compressed, before_chars.saturating_sub(after_chars))
}

/// Computes normalized word + character-trigram TF cosine similarity in [0.0, 1.0].
pub fn cosine_similarity_text(a: &str, b: &str) -> f64 {
    let va = term_freq_vector(a);
    let vb = term_freq_vector(b);
    if va.is_empty() || vb.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;

    for (k, wa) in &va {
        norm_a += wa * wa;
        if let Some(wb) = vb.get(k) {
            dot += wa * wb;
        }
    }
    for wb in vb.values() {
        norm_b += wb * wb;
    }

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt())
}

fn term_freq_vector(text: &str) -> HashMap<String, f64> {
    let mut freq: HashMap<String, f64> = HashMap::new();
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .collect();

    for w in &words {
        *freq.entry(format!("w:{w}")).or_insert(0.0) += 1.0;
    }
    for pair in words.windows(2) {
        *freq.entry(format!("b:{}_{}", pair[0], pair[1])).or_insert(0.0) += 1.2;
    }
    freq
}
