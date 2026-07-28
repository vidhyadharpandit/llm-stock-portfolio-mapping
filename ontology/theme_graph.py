"""
Theme -> Sector/Industry/Keyword ontology, built as a networkx DiGraph.

This is the in-process stand-in for the Neo4j/FIBO-backed knowledge graph
described in the thesis (see module docstring in seed_data.py for the
swap-out note). It's deliberately simple: a handful of typed nodes and
edges, queried by one function (`expand_theme`) that the Company List
Agent calls to turn an investor theme into concrete retrieval constraints
(sector names, industry names, keywords) for the data-source connectors.
"""
from __future__ import annotations

import networkx as nx

from ontology.seed_data import THEMES


def build_graph() -> nx.DiGraph:
    g = nx.DiGraph()
    for theme, expansion in THEMES.items():
        g.add_node(theme, kind="InvestorTheme")
        for sector in expansion["sectors"]:
            g.add_node(sector, kind="Sector")
            g.add_edge(theme, sector, relation="THEME_HAS_SECTOR")
        for industry in expansion["industries"]:
            g.add_node(industry, kind="Industry")
            g.add_edge(theme, industry, relation="THEME_HAS_INDUSTRY")
            # loosely attach every industry under this theme to every sector
            # of this theme too, since our seed data doesn't hand-map
            # industry->sector 1:1 (a real ontology build would).
            for sector in expansion["sectors"]:
                g.add_edge(sector, industry, relation="SECTOR_HAS_INDUSTRY")
        for kw in expansion["keywords"]:
            g.add_node(kw, kind="Keyword")
            g.add_edge(theme, kw, relation="THEME_HAS_KEYWORD")
    return g


class ThemeGraph:
    def __init__(self):
        self.graph = build_graph()

    def known_themes(self) -> list[str]:
        return [n for n, d in self.graph.nodes(data=True) if d.get("kind") == "InvestorTheme"]

    def closest_known_theme(self, free_text_theme: str) -> str | None:
        """Very simple containment/overlap match between an LLM-generated
        theme name and our seed taxonomy, so novel theme names (e.g. from
        the Investor Profiling Agent's free-form generation) still map to
        an ontology entry. Falls back to None if nothing overlaps at all,
        in which case the caller should rely on keyword/sector fields the
        LLM also returned rather than the ontology."""
        ft = free_text_theme.lower()
        best, best_score = None, 0
        for theme in self.known_themes():
            score = sum(1 for word in theme.lower().split() if word in ft)
            if score > best_score:
                best, best_score = theme, score
        return best

    def expand_theme(self, theme_name: str) -> dict[str, list[str]]:
        """Return the sectors/industries/keywords attached to a theme node.
        If the exact theme isn't in the ontology, tries a fuzzy match first."""
        theme = theme_name if theme_name in self.graph else self.closest_known_theme(theme_name)
        if theme is None or theme not in self.graph:
            return {"sectors": [], "industries": [], "keywords": []}

        sectors, industries, keywords = [], [], []
        for _, target, data in self.graph.edges(theme, data=True):
            rel = data.get("relation")
            if rel == "THEME_HAS_SECTOR":
                sectors.append(target)
            elif rel == "THEME_HAS_INDUSTRY":
                industries.append(target)
            elif rel == "THEME_HAS_KEYWORD":
                keywords.append(target)
        return {"sectors": sectors, "industries": industries, "keywords": keywords}
