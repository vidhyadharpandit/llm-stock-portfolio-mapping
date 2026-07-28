"""
Seed ontology for the Company List Agent's theme-to-company expansion.

This is a deliberately small, hand-curated starting set covering common
Indian-market investment themes. It is NOT exhaustive - extend it as you
validate the pipeline against real investor profiles. The structure
mirrors the thesis doc's node/relation types:

    InvestorTheme --THEME_HAS_SECTOR--> Sector
    InvestorTheme --THEME_HAS_KEYWORD--> Keyword
    Sector --SECTOR_HAS_INDUSTRY--> Industry

Swap-out note: this networkx graph is an in-process stand-in for the
Neo4j + FIBO-backed ontology described in the thesis. It exposes the
same query surface (expand_theme), so migrating to a real graph
database later only means replacing ontology/theme_graph.py's storage
backend, not any calling code.
"""

THEMES: dict[str, dict] = {
    "Renewable Energy Transition": {
        "sectors": ["Utilities", "Capital Goods", "Technology", "Materials"],
        "industries": ["Solar EPC", "Wind Turbines", "Power Transmission",
                        "Battery Materials", "Smart Grid Software"],
        "keywords": ["solar module", "inverter", "electrolyser", "HVDC",
                     "energy storage", "renewable EPC", "green hydrogen"],
    },
    "Digital India Infrastructure": {
        "sectors": ["Technology", "Telecommunications", "Industrials"],
        "industries": ["Data Centers", "Cloud Infrastructure", "Telecom Towers",
                        "Fibre Networks", "Payments Infrastructure"],
        "keywords": ["data center", "digital payments", "UPI", "fibre rollout",
                      "cloud services", "telecom infrastructure"],
    },
    "AI Digital Transformation": {
        "sectors": ["Technology", "Financial Services"],
        "industries": ["IT Services", "Software Products", "Semiconductor Design",
                        "Fintech"],
        "keywords": ["artificial intelligence", "automation", "generative AI",
                     "IT services", "SaaS", "cloud migration"],
    },
    "Healthcare Innovation": {
        "sectors": ["Healthcare", "Pharmaceuticals"],
        "industries": ["Hospitals", "Diagnostics", "Generic Pharma",
                        "Specialty Pharma", "Medical Devices"],
        "keywords": ["hospital chain", "diagnostics", "generic drugs",
                     "biosimilars", "healthcare infrastructure"],
    },
    "Large Cap Quality Compounders": {
        "sectors": ["Financial Services", "Consumer Staples", "Technology"],
        "industries": ["Private Banks", "FMCG", "IT Services"],
        "keywords": ["market leader", "consistent ROE", "low debt", "brand moat"],
    },
    "Conservative Dividend Growth": {
        "sectors": ["Utilities", "Energy", "Financial Services"],
        "industries": ["Power Generation", "Oil & Gas Marketing", "PSU Banks",
                        "Insurance"],
        "keywords": ["dividend yield", "stable cash flow", "regulated returns"],
    },
    "Manufacturing & PLI": {
        "sectors": ["Industrials", "Materials", "Consumer Discretionary"],
        "industries": ["Electronics Manufacturing", "Auto Components",
                        "Specialty Chemicals", "Defence Manufacturing"],
        "keywords": ["PLI scheme", "import substitution", "China plus one",
                     "defence indigenisation", "auto ancillary"],
    },
    "Banking & Financial Services": {
        "sectors": ["Financial Services"],
        "industries": ["Private Banks", "NBFC", "Insurance", "Capital Markets"],
        "keywords": ["credit growth", "asset quality", "NIM", "financial inclusion"],
    },
}
