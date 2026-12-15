use std::collections::{HashMap, HashSet};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::types::{ChatMessage, ToolDefinition};

#[derive(Debug, Clone)]
struct RoundPair {
    call_sig: String,
    result_sig: String,
    is_error: bool,
}

fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let inner: Vec<String> = keys
                .into_iter()
                .map(|k| format!("{}:{}", serde_json::to_string(k).unwrap_or_default(), canonical_json(&map[k])))
                .collect();
            format!("{{{}}}", inner.join(","))
        }
        Value::Array(arr) => {
            let inner: Vec<String> = arr.iter().map(canonical_json).collect();
            format!("[{}]", inner.join(","))
        }
        other => other.to_string(),
    }
}

fn is_tool_error(text: &str) -> bool {
    let trimmed = text.trim();
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
        if map.get("error").is_some_and(|v| !v.is_null()) {
            return true;
        }
    }
    let lower = trimmed.to_lowercase();
    lower.starts_with("error:") || lower.contains("\"error\":")
}

/// OmniRoute-inspired Agentic Loop Guard:
/// Inspects completed tool rounds in the active user turn and detects:
/// 1) Identical tool calls returning identical results across 2 consecutive rounds
/// 2) Two consecutive rounds where every tool call resulted in an error
pub fn stalled_tool_loop_reason(messages: &[ChatMessage]) -> Option<String> {
    let start_idx = messages
        .iter()
        .rposition(|m| m.role == "user")
        .map(|i| i + 1)
        .unwrap_or(0);

    let active = &messages[start_idx..];
    let mut rounds: Vec<Vec<RoundPair>> = Vec::new();
    let mut pending_calls: HashMap<String, String> = HashMap::new();
    let mut current_pairs: Vec<RoundPair> = Vec::new();

    for msg in active {
        if msg.role == "assistant" {
            if !current_pairs.is_empty() {
                rounds.push(std::mem::take(&mut current_pairs));
            }
            pending_calls.clear();
            if let Some(tcs) = &msg.tool_calls {
                for tc in tcs {
                    let args_val = serde_json::from_str::<Value>(&tc.function.arguments)
                        .unwrap_or_else(|_| Value::String(tc.function.arguments.clone()));
                    let sig = format!("{}:{}", tc.function.name, canonical_json(&args_val));
                    pending_calls.insert(tc.id.clone(), sig);
                }
            }
        } else if msg.role == "tool" {
            let id = msg.tool_call_id.clone().unwrap_or_default();
            if let Some(call_sig) = pending_calls.remove(&id) {
                let text = msg.text_content();
                current_pairs.push(RoundPair {
                    call_sig,
                    result_sig: text.trim().to_string(),
                    is_error: is_tool_error(&text),
                });
            }
        }
    }
    if !current_pairs.is_empty() {
        rounds.push(current_pairs);
    }

    if rounds.len() < 2 {
        return None;
    }
    let prev = &rounds[rounds.len() - 2];
    let curr = &rounds[rounds.len() - 1];
    if prev.is_empty() || curr.is_empty() {
        return None;
    }

    if prev.iter().all(|p| p.is_error) && curr.iter().all(|p| p.is_error) {
        return Some("Two consecutive tool rounds failed with errors".to_string());
    }

    let mut prev_sigs: Vec<String> = prev
        .iter()
        .map(|p| format!("{}={}", p.call_sig, p.result_sig))
        .collect();
    let mut curr_sigs: Vec<String> = curr
        .iter()
        .map(|p| format!("{}={}", p.call_sig, p.result_sig))
        .collect();
    prev_sigs.sort();
    curr_sigs.sort();

    if prev_sigs == curr_sigs {
        return Some(
            "Repeated tool calls returned identical results in two consecutive rounds".to_string(),
        );
    }

    None
}

fn compact_text_with_digest(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars || max_chars < 120 {
        return text.to_string();
    }
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = hex::encode(hasher.finalize());
    let short = &digest[..12];
    let marker = format!("\n...[compacted; sha256={short}]...\n");
    let budget = max_chars.saturating_sub(marker.len());
    let head_len = budget / 2;
    let tail_len = budget - head_len;
    let head: String = text.chars().take(head_len).collect();
    let tail_chars: Vec<char> = text.chars().collect();
    let tail: String = tail_chars
        .iter()
        .skip(tail_chars.len().saturating_sub(tail_len))
        .collect();
    format!("{head}{marker}{tail}")
}

/// OmniRoute-inspired Agentic Context Compaction:
/// 1) Deduplicates identical tool definitions
/// 2) Compacts oversized `tool` outputs with a sha256 digest marker
/// 3) Drops oldest non-system middle messages when exceeding `max_total_chars`
pub fn compact_messages_and_tools(
    messages: &[ChatMessage],
    tools: Option<&Vec<ToolDefinition>>,
    max_total_chars: usize,
    tool_result_max_chars: usize,
) -> (Vec<ChatMessage>, Option<Vec<ToolDefinition>>, usize) {
    let original_chars: usize = messages.iter().map(|m| m.text_content().len()).sum();

    let deduped_tools = tools.map(|list| {
        let mut seen = HashSet::new();
        list.iter()
            .filter(|t| {
                let sig = serde_json::to_string(t).unwrap_or_default();
                seen.insert(sig)
            })
            .cloned()
            .collect::<Vec<_>>()
    });

    let mut compacted: Vec<ChatMessage> = messages
        .iter()
        .map(|m| {
            if m.role == "tool" {
                let text = m.text_content();
                if text.len() > tool_result_max_chars {
                    let mut cloned = m.clone();
                    cloned.content = Some(Value::String(compact_text_with_digest(
                        &text,
                        tool_result_max_chars,
                    )));
                    return cloned;
                }
            }
            m.clone()
        })
        .collect();

    // Trim oldest middle conversation turns if total exceeds max_total_chars
    let mut total_chars: usize = compacted.iter().map(|m| m.text_content().len()).sum();
    if total_chars > max_total_chars && compacted.len() > 6 {
        let has_sys = compacted.first().is_some_and(|m| m.role == "system");
        let keep_head = if has_sys { 1 } else { 0 };
        let keep_tail = 4usize.min(compacted.len().saturating_sub(keep_head));
        let idx = keep_head;
        while total_chars > max_total_chars && compacted.len() > keep_head + keep_tail {
            // Never split an assistant tool_calls message from its tool responses
            let removed = compacted.remove(idx);
            total_chars = total_chars.saturating_sub(removed.text_content().len());
            if removed.tool_calls.is_some() {
                while idx < compacted.len().saturating_sub(keep_tail)
                    && compacted[idx].role == "tool"
                {
                    let tr = compacted.remove(idx);
                    total_chars = total_chars.saturating_sub(tr.text_content().len());
                }
            }
        }
    }

    let final_chars: usize = compacted.iter().map(|m| m.text_content().len()).sum();
    let saved = original_chars.saturating_sub(final_chars);
    (compacted, deduped_tools, saved)
}

/// Redacts common API key/secret prefixes and email addresses when PII guardrail is enabled.
pub fn redact_sensitive_text(input: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut count = 0usize;

    for token in input.split_inclusive(char::is_whitespace) {
        let trimmed = token.trim_end_matches(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '"' | '\''));
        let suffix = &token[trimmed.len()..];

        let looks_like_secret = (trimmed.starts_with("sk-") && trimmed.len() > 16)
            || (trimmed.starts_with("cr_live_") && trimmed.len() > 16)
            || (trimmed.starts_with("tok_") && trimmed.len() > 16)
            || (trimmed.contains("_live_") && trimmed.len() > 20)
            || (trimmed.len() >= 32
                && trimmed.contains('_')
                && trimmed.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'));

        let looks_like_email = trimmed.contains('@')
            && trimmed.contains('.')
            && !trimmed.contains('/')
            && trimmed.len() >= 6;

        if looks_like_secret {
            out.push_str("[REDACTED_KEY]");
            out.push_str(suffix);
            count += 1;
        } else if looks_like_email {
            out.push_str("[REDACTED_EMAIL]");
            out.push_str(suffix);
            count += 1;
        } else {
            out.push_str(token);
        }
    }

    (out, count)
}
