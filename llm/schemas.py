"""
Anthropic tool-use schemas for every structured LLM decision in the pipeline.

We use the LLM's tool-use (function calling) feature to force schema-valid
JSON out of every agent decision, rather than asking the model to "return
JSON" in prose and hoping it parses. Each schema below becomes a single
forced tool call - see llm/llm_client.py:structured_call().
"""

THEME_GENERATION_TOOL = {
    "name": "emit_investor_themes",
    "description": "Return 5-7 candidate investment themes for this investor profile.",
    "input_schema": {
        "type": "object",
        "properties": {
            "themes": {
                "type": "array",
                "minItems": 5,
                "maxItems": 7,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "reasoning": {"type": "string"},
                        "score": {
                            "type": "number",
                            "description": "0-100 fit score against this investor's stated profile",
                        },
                        "sectors": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name", "reasoning", "score", "sectors"],
                },
            }
        },
        "required": ["themes"],
    },
}

COMPANY_JUSTIFICATION_TOOL = {
    "name": "emit_company_justification",
    "description": (
        "Decide whether a candidate company genuinely fits the investor's theme(s) "
        "and constraints, citing only the evidence bundle provided."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string"},
            "include": {"type": "boolean"},
            "theme_alignment_score": {"type": "number", "description": "0-100"},
            "rationale": {"type": "string"},
            "evidence_refs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Which fields of the evidence bundle this decision is grounded in",
            },
        },
        "required": ["symbol", "include", "theme_alignment_score", "rationale", "evidence_refs"],
    },
}

QUANTITATIVE_DECISION_TOOL = {
    "name": "emit_quantitative_decision",
    "description": "Decide BUY/IGNORE for a stock on quantitative grounds only.",
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string"},
            "decision": {"type": "string", "enum": ["BUY", "IGNORE"]},
            "buy_candidate_quantitative": {"type": "boolean"},
            "reason_codes": {"type": "array", "items": {"type": "string"}},
            "rationale_short": {"type": "string"},
            "rationale_detailed": {"type": "string"},
            "confidence_raw": {"type": "number"},
            "needs_review": {"type": "boolean"},
            "missing_data_flags": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "symbol", "decision", "buy_candidate_quantitative", "reason_codes",
            "rationale_short", "rationale_detailed", "confidence_raw",
            "needs_review", "missing_data_flags",
        ],
    },
}

SENTIMENT_ARTICLE_TOOL = {
    "name": "emit_article_sentiment",
    "description": "Classify one article/filing's relevance, event type, and price-impact polarity for the target stock.",
    "input_schema": {
        "type": "object",
        "properties": {
            "article_id": {"type": "string"},
            "relevant_to_target": {"type": "boolean"},
            "event_type": {"type": "string"},
            "polarity": {"type": "string", "enum": ["POSITIVE", "NEGATIVE", "NEUTRAL"]},
            "severity": {"type": "string", "enum": ["LOW", "MEDIUM", "HIGH"]},
            "horizon": {"type": "string", "enum": ["IMMEDIATE", "SHORT", "MEDIUM"]},
            "resolved_status": {"type": "string", "enum": ["RESOLVED", "UNRESOLVED", "UNKNOWN"]},
            "confidence_raw": {"type": "number"},
            "rationale_short": {"type": "string"},
            "evidence_spans": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "article_id", "relevant_to_target", "event_type", "polarity", "severity",
            "horizon", "resolved_status", "confidence_raw", "rationale_short", "evidence_spans",
        ],
    },
}

CRITIC_REVIEW_TOOL = {
    "name": "emit_critic_review",
    "description": "Review a quantitative or sentiment agent decision for inconsistency, unsupported claims, or hallucination risk.",
    "input_schema": {
        "type": "object",
        "properties": {
            "severity": {"type": "integer", "minimum": 1, "maximum": 10},
            "issues_found": {"type": "array", "items": {"type": "string"}},
            "recommend_rerun": {"type": "boolean"},
            "notes": {"type": "string"},
        },
        "required": ["severity", "issues_found", "recommend_rerun", "notes"],
    },
}

NARRATIVE_TOOL = {
    "name": "emit_portfolio_narrative",
    "description": "Produce the final human-readable, investor-specific portfolio narrative.",
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "allocation_buckets": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "weight_pct": {"type": "number"},
                        "tickers": {"type": "array", "items": {"type": "string"}},
                        "reasoning": {"type": "string"},
                    },
                    "required": ["label", "weight_pct", "tickers", "reasoning"],
                },
            },
            "full_report": {"type": "string"},
        },
        "required": ["summary", "allocation_buckets", "full_report"],
    },
}
