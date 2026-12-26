from app.ingestion.indexer import chunk_id_to_point_id


def test_chunk_id_to_point_id_is_deterministic() -> None:
    first = chunk_id_to_point_id("p12_c0_abcdef1234567890")
    second = chunk_id_to_point_id("p12_c0_abcdef1234567890")
    other = chunk_id_to_point_id("p12_c1_abcdef1234567890")
    assert first == second
    assert first != other