from fastapi.testclient import TestClient
from app.generation.generator import Citation, GeneratedAnswer
from app.generation.pipeline import RAGResult
from app.main import app
from app.retrieval.retriever import RetrievedChunk


def test_chat_endpoint_rejects_invalid_page_range() -> None:
    client = TestClient(app)
    res = client.post(
        "/api/chat",
        json={"question": "What are the permit rules?", "min_page": 30, "max_page": 10},
    )
    assert res.status_code == 400


def test_chat_endpoint_returns_structured_rag_response(monkeypatch) -> None:
    fake_chunk = RetrievedChunk(
        chunk_id="p12_c0_abc",
        page_number=12,
        section="Section A",
        chapter="Chapter 2 Permits",
        text="You must be at least 15 years old for a learner permit.",
        score=0.88,
    )
    fake_result = RAGResult(
        question="What is the minimum age for a learner permit?",
        answer=GeneratedAnswer(
            answer="You must be at least 15 years old [Source 1, p. 12].",
            citations=[
                Citation(
                    source_number=1,
                    chunk_id="p12_c0_abc",
                    page_number=12,
                    section="Section A",
                    chapter="Chapter 2 Permits",
                    score=0.88,
                )
            ],
            model="gemini-2.5-flash",
            prompt_tokens=120,
            output_tokens=14,
        ),
        retrieved_chunks=[fake_chunk],
        latency_ms=412.5,
    )

    monkeypatch.setattr("app.api.chat.run_rag_pipeline", lambda *args, **kwargs: fake_result)

    client = TestClient(app)
    res = client.post(
        "/api/chat",
        json={"question": "What is the minimum age for a learner permit?"},
    )
    assert res.status_code == 200
    body = res.json()
    assert "[Source 1, p. 12]" in body["answer"]
    assert body["citations"][0]["page_number"] == 12
    assert len(body["retrieved_chunks"]) == 1
    assert body["latency_ms"] == 412.5