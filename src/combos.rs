use crate::types::{ModelTier, RoutingStrategy};

#[derive(Debug, Clone)]
pub struct AutoRouteSpec {
    pub channel: String,
    pub category: Option<String>,
    pub tier_pref: Option<ModelTier>,
    pub strategy_override: Option<RoutingStrategy>,
    pub free_only: bool,
    pub is_chaos: bool,
}

/// Parses OmniRoute-compatible `auto`, `auto/<category>[:<tier>]`, and legacy shorthand aliases.
pub fn parse_auto_route(model: &str) -> Option<AutoRouteSpec> {
    let trimmed = model.trim().to_lowercase();
    match trimmed.as_str() {
        "auto" => {
            return Some(AutoRouteSpec {
                channel: "auto".to_string(),
                category: None,
                tier_pref: None,
                strategy_override: None,
                free_only: false,
                is_chaos: false,
            })
        }
        "fast" => {
            return Some(AutoRouteSpec {
                channel: "auto/fast".to_string(),
                category: Some("fast_chat".to_string()),
                tier_pref: Some(ModelTier::Fast),
                strategy_override: Some(RoutingStrategy::Fastest),
                free_only: false,
                is_chaos: false,
            })
        }
        "balanced" => {
            return Some(AutoRouteSpec {
                channel: "auto/balanced".to_string(),
                category: Some("fast_chat".to_string()),
                tier_pref: Some(ModelTier::Balanced),
                strategy_override: None,
                free_only: false,
                is_chaos: false,
            })
        }
        "coding" => {
            return Some(AutoRouteSpec {
                channel: "auto/coding".to_string(),
                category: Some("coding".to_string()),
                tier_pref: Some(ModelTier::Heavy),
                strategy_override: None,
                free_only: false,
                is_chaos: false,
            })
        }
        "reasoning" => {
            return Some(AutoRouteSpec {
                channel: "auto/reasoning".to_string(),
                category: Some("reasoning".to_string()),
                tier_pref: Some(ModelTier::Heavy),
                strategy_override: None,
                free_only: false,
                is_chaos: false,
            })
        }
        _ => {}
    }

    let suffix = trimmed.strip_prefix("auto/")?;
    let (cat_raw, tier_raw) = match suffix.split_once(':') {
        Some((c, t)) => (c, Some(t)),
        None => (suffix, None),
    };

    let mut spec = AutoRouteSpec {
        channel: trimmed.clone(),
        category: None,
        tier_pref: None,
        strategy_override: None,
        free_only: false,
        is_chaos: false,
    };

    match cat_raw {
        "fast" => {
            spec.tier_pref = Some(ModelTier::Fast);
            spec.strategy_override = Some(RoutingStrategy::Fastest);
        }
        "cheap" | "floor" | "thrifty" => {
            spec.strategy_override = Some(RoutingStrategy::CostSaver);
        }
        "coding" | "code" => {
            spec.category = Some("coding".to_string());
            spec.tier_pref = Some(ModelTier::Heavy);
        }
        "reasoning" | "analysis" => {
            spec.category = Some("reasoning".to_string());
            spec.tier_pref = Some(ModelTier::Heavy);
        }
        "chat" => {
            spec.category = Some("fast_chat".to_string());
            spec.tier_pref = Some(ModelTier::Balanced);
        }
        "smart" => {
            spec.strategy_override = Some(RoutingStrategy::Smart);
        }
        "lkgp" => {
            spec.strategy_override = Some(RoutingStrategy::Lkgp);
        }
        "offline" | "resilient" | "reliable" => {
            spec.strategy_override = Some(RoutingStrategy::Resilient);
        }
        "chaos" | "fusion" => {
            spec.is_chaos = true;
            spec.strategy_override = Some(RoutingStrategy::Fusion);
        }
        other if !other.is_empty() => {
            spec.category = Some(other.to_string());
        }
        _ => {}
    }

    if let Some(t) = tier_raw {
        match t {
            "fast" => {
                spec.tier_pref = Some(ModelTier::Fast);
                spec.strategy_override = Some(RoutingStrategy::Fastest);
            }
            "cheap" | "floor" => {
                spec.strategy_override = Some(RoutingStrategy::CostSaver);
            }
            "free" => {
                spec.free_only = true;
                spec.strategy_override = Some(RoutingStrategy::CostSaver);
            }
            "pro" | "heavy" => {
                spec.tier_pref = Some(ModelTier::Heavy);
            }
            "balanced" => {
                spec.tier_pref = Some(ModelTier::Balanced);
            }
            "reliable" => {
                spec.strategy_override = Some(RoutingStrategy::Resilient);
            }
            _ => {}
        }
    }

    Some(spec)
}

pub fn build_fusion_judge_prompt(answers: &[String]) -> String {
    let panel = answers
        .iter()
        .enumerate()
        .map(|(i, text)| format!("[Source {}]\n{}", i + 1, text.trim()))
        .collect::<Vec<_>>()
        .join("\n\n");

    format!(
        "You are the JUDGE in a model-fusion panel. {} expert models independently answered the user's most recent request. Their responses are below, anonymized by source.\n\n\
Do NOT mention that multiple models were used, and do NOT refer to the sources. Produce ONE authoritative final answer addressed directly to the user.\n\n\
Analyze consensus, resolve contradictions using your own reasoning, include unique insights from individual sources, and fix blind spots.\n\n\
=== PANEL RESPONSES ===\n{}\n=== END PANEL RESPONSES ===\n\n\
Now write the single best final answer to the user's original request.",
        answers.len(),
        panel
    )
}
