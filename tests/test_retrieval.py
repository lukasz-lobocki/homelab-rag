"""Hybrid retrieval: query building, grouping of hits, and the two formatters."""

from __future__ import annotations

from rag.db import Hit
from rag.retrieval import (
    Place,
    Source,
    build_tsquery,
    cited_numbers,
    format_context,
    format_sources_markdown,
    retrieve,
)
from rag.sources import source_url
from tests.doubles import FakeDatabase


def make_source(number: int = 1, document_id: int = 7, title: str = "Faktura 2/2024", **overrides) -> Source:
    defaults = {
        "places": [
            Place(
                source="paperless",
                label="Paperless-ngx",
                url="http://dock.lan:8081/documents/12/details",
                title=title,
                path=None,
                metadata={"date": "2024-03-02"},
            )
        ],
        "excerpts": [(0, "Treść faktury.")],
        "score": 0.9,
        "similarity": 0.8,
    }
    defaults.update(overrides)
    return Source(number=number, document_id=document_id, title=title, **defaults)


# ---- the keyword leg --------------------------------------------------------


def test_query_words_are_or_ed_together():
    assert build_tsquery("Ile kosztowała drukarka?") == "ile | kosztowała | drukarka"


def test_words_shorter_than_three_characters_are_dropped_unless_they_hold_a_digit():
    assert build_tsquery("co to jest 42 x VAT") == "jest | 42 | vat"


def test_a_query_of_only_short_words_has_no_keyword_leg():
    assert build_tsquery("is it ok") is None


def test_empty_query_has_no_keyword_leg():
    assert build_tsquery("") is None


def test_words_are_deduplicated_and_capped():
    query = build_tsquery("raport raport " + " ".join(f"slowo{i}" for i in range(30)))
    assert query is not None
    assert query.split(" | ").count("raport") == 1
    assert len(query.split(" | ")) == 16


def test_punctuation_never_reaches_to_tsquery():
    query = build_tsquery("faktura <b>' OR </b> noc! #tag & amp")
    assert query is not None
    assert set("<>&#'!") & set(query) == set()


# ---- links back to the sources ---------------------------------------------


def test_paperless_link_points_at_the_document_view(settings):
    assert source_url(settings, "paperless", "12") == "http://dock.lan:8081/documents/12/details"


def test_nextcloud_link_uses_the_file_id(settings):
    assert source_url(settings, "nextcloud", "4711") == "http://dock.lan:8780/index.php/f/4711"


def test_a_nextcloud_path_fallback_has_no_link(make_settings):
    """Older rows stored the path instead of a file id; there is nothing to link to."""
    settings = make_settings(NEXTCLOUD_PUBLIC_URL="https://cloud.example")
    assert source_url(settings, "nextcloud", "/Dokumenty/note.md") == ""


def test_an_unknown_source_has_no_link(settings):
    assert source_url(settings, "dropbox", "1") == ""


# ---- retrieve ---------------------------------------------------------------


class FakeLLM:
    """Stands in for the inference server: one fixed vector per query."""

    def __init__(self, vector: list[float] | None = None):
        self.queries: list[str] = []
        self.vector = vector or [0.0, 0.0]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self.vector

    def close(self) -> None:
        pass


def locations(*rows: dict) -> list[dict]:
    base = {"source": "paperless", "source_id": "12", "title": "Faktura", "path": None, "metadata": {}, "source_modified": None}
    return [{**base, **row} for row in rows]


def test_a_blank_query_does_not_even_embed(settings):
    db, llm = FakeDatabase(settings), FakeLLM()
    assert retrieve(settings, db, llm, "   ") == []
    assert llm.queries == []


def test_no_hits_means_no_sources(settings):
    db = FakeDatabase(settings, search_hits=[])
    assert retrieve(settings, db, FakeLLM(), "faktura") == []


def test_hits_are_grouped_into_one_source_with_its_places(settings):
    db = FakeDatabase(
        settings,
        search_hits=[
            Hit(11, 7, 0, "Pierwszy fragment.", 0.033, 0.81),
            Hit(12, 7, 2, "Drugi fragment.", 0.031, 0.79),
            Hit(20, 9, 0, "Inny dokument.", 0.028, 0.70),
        ],
        doc_info={
            7: {
                "title": "Dokument z bazy",
                "locations": locations(
                    {"source": "paperless", "title": "Faktura 2/2024"},
                    {"source": "nextcloud", "source_id": "4711", "title": "f2", "path": "/Faktury/f2.pdf"},
                ),
            },
            9: {"title": "Regulamin", "locations": locations({"source": "nextcloud", "source_id": "55", "title": "regulamin", "path": "/regulamin.md"})},
        },
    )
    sources = retrieve(settings, db, FakeLLM(), "faktura")

    assert [s.number for s in sources] == [1, 2]
    assert [s.document_id for s in sources] == [7, 9]
    assert sources[0].title == "Faktura 2/2024", "the first place names the document"
    assert [p.label for p in sources[0].places] == ["Paperless-ngx", "Nextcloud"]
    assert sources[0].url == "http://dock.lan:8081/documents/12/details"
    assert [idx for idx, _text in sources[0].excerpts] == [0, 2], "excerpts are ordered by chunk"


def test_search_parameters_come_from_settings(settings, make_settings):
    tuned = make_settings(TOP_K="3", CANDIDATES="77", RRF_K="11")
    db = FakeDatabase(tuned, search_hits=[])
    retrieve(tuned, db, FakeLLM(), "faktura")
    _vector, tsquery, top_k, candidates, rrf_k = db.calls[0][1]
    assert (tsquery, top_k, candidates, rrf_k) == ("faktura", 3, 77, 11)


def test_top_k_argument_overrides_the_setting(settings):
    db = FakeDatabase(settings, search_hits=[])
    retrieve(settings, db, FakeLLM(), "faktura", top_k=42)
    assert db.calls[0][1][2] == 42


def test_the_vector_literal_is_passed_through(settings):
    db = FakeDatabase(settings, search_hits=[])
    retrieve(settings, db, FakeLLM([1.0, -0.5]), "faktura")
    assert db.calls[0][1][0] == "[1,-0.5]"


def test_a_document_without_locations_falls_back_to_its_title(settings):
    db = FakeDatabase(
        settings,
        search_hits=[Hit(1, 3, 0, "Fragment.", 0.03, 0.6)],
        doc_info={3: {"title": "Bez lokalizacji", "locations": []}},
    )
    sources = retrieve(settings, db, FakeLLM(), "frag")
    assert sources[0].title == "Bez lokalizacji"
    assert sources[0].places == []
    assert sources[0].url == ""


def test_a_hit_for_an_unknown_document_still_gets_a_placeholder(settings):
    db = FakeDatabase(settings, search_hits=[Hit(1, 99, 0, "Fragment.", 0.03, 0.6)])
    sources = retrieve(settings, db, FakeLLM(), "frag")
    assert sources[0].title == "Untitled"


def test_the_context_budget_keeps_the_best_excerpt_even_if_too_long(make_settings):
    limited = make_settings(MAX_CONTEXT_CHARS="10")
    db = FakeDatabase(
        limited,
        search_hits=[
            Hit(1, 1, 0, "x" * 50, 0.033, 0.9),
            Hit(2, 2, 0, "y" * 5, 0.032, 0.8),
            Hit(3, 3, 0, "z" * 5, 0.031, 0.7),
        ],
        doc_info={i: {"title": f"D{i}", "locations": []} for i in (1, 2, 3)},
    )
    sources = retrieve(limited, db, FakeLLM(), "frag")
    assert [s.document_id for s in sources] == [1]


def test_the_context_budget_stops_at_the_first_exceedance(make_settings):
    limited = make_settings(MAX_CONTEXT_CHARS="12")
    db = FakeDatabase(
        limited,
        search_hits=[
            Hit(1, 1, 0, "aaaa", 0.033, 0.9),
            Hit(2, 2, 0, "bbbb", 0.032, 0.8),
            Hit(3, 3, 0, "c" * 20, 0.031, 0.7),
            Hit(4, 4, 0, "dddd", 0.030, 0.6),
        ],
        doc_info={i: {"title": f"D{i}", "locations": []} for i in (1, 2, 3, 4)},
    )
    assert [s.document_id for s in retrieve(limited, db, FakeLLM(), "frag")] == [1, 2]


# ---- the context block ------------------------------------------------------


def test_context_lists_number_title_metadata_and_excerpts(settings):
    source = make_source(
        number=1,
        places=[
            Place("paperless", "Paperless-ngx", "http://p/12", "Faktura 2/2024", None,
                  {"date": "2024-03-02", "correspondent": "Orange", "document_type": "Faktura", "tags": ["biuro", "2024"]})
        ],
        excerpts=[(0, "Kwota 100 zł."), (1, "Termin 30 dni.")],
    )
    context = format_context([source])
    assert context.startswith("[1] Faktura 2/2024\n")
    assert "Date: 2024-03-02" in context
    assert "Correspondent: Orange" in context
    assert "Type: Faktura" in context
    assert "Tags: biuro, 2024" in context
    assert context.count("Excerpt:\n") == 2
    assert "Kwota 100 zł." in context


def test_context_shows_the_path_of_a_nextcloud_file():
    source = make_source(
        places=[Place("nextcloud", "Nextcloud", "http://n/f/1", "notatka", "/Dokumenty/notatka.md", {})]
    )
    assert "Nextcloud: /Dokumenty/notatka.md" in format_context([source])


def test_documents_are_separated_by_a_rule():
    context = format_context([make_source(1, 7), make_source(2, 8, title="Regulamin")])
    assert "\n\n-----\n\n" in context
    assert "[2] Regulamin" in context


def test_an_empty_result_formats_to_nothing():
    assert format_context([]) == ""


# ---- citations --------------------------------------------------------------


def test_cited_numbers_are_collected_from_the_answer():
    assert cited_numbers("Razem [1] i dwa [2][3].") == {1, 2, 3}
    assert cited_numbers("patrz [1, 4] oraz [2; 5]") == {1, 2, 4, 5}


def test_thinking_blocks_do_not_count_as_citations():
    assert cited_numbers("<think>użyłem [7]</think>Odpowiedź [1].") == {1}


def test_non_numeric_brackets_are_ignored():
    assert cited_numbers("[link](http://example) i [1]") == {1}


def test_no_citations_gives_an_empty_set():
    assert cited_numbers("bez przypisów") == set()


# ---- the source list --------------------------------------------------------


def test_no_sources_appends_nothing():
    assert format_sources_markdown([]) == ""
    assert format_sources_markdown([], "odpowiedź [1]") == ""


def test_the_list_is_a_markdown_section():
    text = format_sources_markdown([make_source()], "")
    assert text.startswith("\n\n---\n**Sources**\n")
    assert text.endswith("\n")


def test_a_linked_document_shows_its_second_copy():
    source = make_source(
        places=[
            Place("paperless", "Paperless-ngx", "http://p/12", "Faktura", None, {}),
            Place("nextcloud", "Nextcloud", "http://n/f/9", "Faktura", "/Faktury/f.pdf", {}),
        ]
    )
    line = format_sources_markdown([source], "")
    assert "- **[1]** [Faktura 2/2024](http://p/12) · Paperless-ngx" in line
    assert "also in [Nextcloud](http://n/f/9) `/Faktury/f.pdf`" in line


def test_only_cited_documents_are_listed():
    first, second = make_source(1, 7, title="A"), make_source(2, 8, title="B")
    text = format_sources_markdown([first, second], "Odpowiedź z [2].")
    assert "**[2]**" in text
    assert "**[1]**" not in text


def test_all_documents_are_listed_when_none_is_cited():
    first, second = make_source(1, 7, title="A"), make_source(2, 8, title="B")
    text = format_sources_markdown([first, second], "Odpowiedź bez przypisów.")
    assert "**[1]**" in text and "**[2]**" in text


def test_brackets_in_a_title_cannot_break_the_markdown():
    source = make_source(title="Faktura [2024] \\ ostateczna")
    text = format_sources_markdown([source], "")
    assert r"\[2024\] \\ ostateczna" in text


def test_a_document_without_a_place_is_still_listed_by_number():
    source = make_source(places=[])
    assert "- **[1]** Faktura 2/2024" in format_sources_markdown([source], "")


def test_a_document_without_a_url_is_listed_without_a_link():
    source = make_source(places=[Place("nextcloud", "Nextcloud", "", "notatka", "/a/b.md", {})])
    text = format_sources_markdown([source], "")
    assert "](" not in text
    assert "**[1]** Faktura 2/2024 · Nextcloud `/a/b.md`" in text
