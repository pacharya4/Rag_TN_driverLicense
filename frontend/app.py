
import httpx
import streamlit as st


DEFAULT_API_URL = "http://127.0.0.1:8000"


def _init_state() -> None:
    """Initialize Streamlit session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _render_inspector(payload: dict) -> None:
    """Display retrieval metadata and retrieved chunks."""

    chunks = payload.get("retrieved_chunks", [])
    citations = payload.get("citations", [])
    latency = payload.get("latency_ms")
    in_tok = payload.get("prompt_tokens")
    out_tok = payload.get("output_tokens")

    # Display metadata in three columns.
    meta_cols = st.columns(3)

    meta_cols[0].caption(
        f"Latency: {latency} ms"
        if latency is not None
        else "Latency: n/a"
    )

    meta_cols[1].caption(
        f"Tokens: {in_tok if in_tok is not None else '?'} in / "
        f"{out_tok if out_tok is not None else '?'} out"
    )

    pages = sorted({
        c["page_number"]
        for c in citations
        if c.get("page_number")
    })

    meta_cols[2].caption(
        f"Cited pages: {', '.join(map(str, pages))}"
        if pages
        else "Cited pages: none"
    )

    # Expandable retrieval inspector.
    with st.expander(f"Inspect retrieved context ({len(chunks)} chunks)"):

        if not chunks:
            st.write("No chunks were retrieved for this query.")
            return

        for idx, chunk in enumerate(chunks, start=1):

            header = (
                f"Source {idx} · Page {chunk.get('page_number')} · "
                f"score={chunk.get('score', 0):.3f}"
            )

            if chunk.get("section"):
                header += f" · {chunk['section']}"

            st.markdown(
                f"**{header}** (`{chunk.get('chunk_id')}`)"
            )

            st.code(
                chunk.get("text", ""),
                language=None
            )


def main() -> None:
    """Main Streamlit application."""

    st.set_page_config(
        page_title="TN Driver License RAG",
        page_icon="🚗",
        layout="wide",
    )

    _init_state()

    # Application heading.
    st.title("Tennessee Driver License Manual — RAG Assistant")

    st.caption(
        "Grounded answers with page citations and "
        "an expandable retrieval inspector."
    )

    # Sidebar retrieval controls.
    with st.sidebar:

        st.header("Retrieval Controls")

        api_url = st.text_input(
            "FastAPI Base URL",
            value=DEFAULT_API_URL
        ).rstrip("/")

        top_k = st.slider(
            "Top-K chunks",
            min_value=1,
            max_value=12,
            value=5
        )

        section_choice = st.selectbox(
            "Section filter",
            options=["All", "Section A", "Section B", "Section C"],
            index=0,
        )

        section = (
            None if section_choice == "All"
            else section_choice
        )

        # Optional page-range filtering.
        use_page_range = st.checkbox(
            "Filter by PDF page range",
            value=False
        )

        min_page = max_page = None

        if use_page_range:

            col_a, col_b = st.columns(2)

            min_page = col_a.number_input(
                "Min page",
                min_value=1,
                max_value=200,
                value=1
            )

            max_page = col_b.number_input(
                "Max page",
                min_value=1,
                max_value=200,
                value=30
            )

        # Optional similarity threshold.
        use_threshold = st.checkbox(
            "Apply similarity threshold",
            value=False
        )

        score_threshold = (
            st.slider(
                "Min score",
                min_value=0.0,
                max_value=1.0,
                value=0.45,
                step=0.05
            )
            if use_threshold
            else None
        )

        # Clear conversation history.
        if st.button(
            "Clear conversation",
            use_container_width=True
        ):
            st.session_state.messages = []
            st.rerun()

    # Render previous conversation messages.
    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):

            st.markdown(msg["content"])

            if msg["role"] == "assistant" and "payload" in msg:
                _render_inspector(msg["payload"])

    # Chat input.
    prompt = st.chat_input(
        "Ask a question about Tennessee licensing, permits, or road rules..."
    )

    if not prompt:
        return

    # Add user message to conversation history.
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Construct FastAPI request.
    request_body = {
        "question": prompt,
        "top_k": top_k,
        "section": section,
        "min_page": int(min_page) if min_page is not None else None,
        "max_page": int(max_page) if max_page is not None else None,
        "score_threshold": score_threshold,
    }

    # Call FastAPI and display the response.
    with st.chat_message("assistant"):

        with st.spinner(
            "Retrieving manual passages and generating answer..."
        ):

            try:
                response = httpx.post(
                    f"{api_url}/api/chat",
                    json=request_body,
                    timeout=60.0,
                )

                response.raise_for_status()

                payload = response.json()

            except httpx.HTTPStatusError as exc:

                detail = exc.response.text

                st.error(
                    f"API error ({exc.response.status_code}): {detail}"
                )

                return

            except httpx.RequestError as exc:

                st.error(
                    f"Could not reach FastAPI at {api_url}: {exc}"
                )

                return

        # Extract generated answer.
        answer_text = payload.get("answer", "")

        st.markdown(answer_text)

        # Display retrieval metadata and context.
        _render_inspector(payload)

    # Save assistant response to conversation history.
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "payload": payload,
        }
    )


if __name__ == "__main__":
    main()
