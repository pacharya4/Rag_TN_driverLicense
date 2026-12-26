from app.retrieval.retriever import build_metadata_filter


def test_build_metadata_filter_none_when_empty() -> None:
    assert build_metadata_filter() is None


def test_build_metadata_filter_combines_section_and_page_range() -> None:
    flt = build_metadata_filter(section="Section A", min_page=1, max_page=25)
    assert flt is not None
    assert flt.must is not None
    assert len(flt.must) == 2