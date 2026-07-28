from ontology.theme_graph import ThemeGraph


def test_known_theme_expands():
    tg = ThemeGraph()
    expansion = tg.expand_theme("Renewable Energy Transition")
    assert "Utilities" in expansion["sectors"]
    assert len(expansion["keywords"]) > 0


def test_unknown_theme_fuzzy_matches():
    tg = ThemeGraph()
    expansion = tg.expand_theme("Digital transformation with AI focus")
    assert "Technology" in expansion["sectors"]


def test_completely_novel_theme_returns_empty():
    tg = ThemeGraph()
    expansion = tg.expand_theme("Zzyzx Quantum Underwater Basket Weaving")
    assert expansion == {"sectors": [], "industries": [], "keywords": []}
