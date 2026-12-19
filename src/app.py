import hashlib
from pathlib import Path

import requests
import streamlit as st

from services.api_client import (
    ask_question,
    process_pdf,
    upload_pdf,
)

st.set_page_config(
    page_title="Academic Research Paper Assistant",
    page_icon="📚",
    layout="wide",
)
# Load custom application styling.
css_path = Path(__file__).resolve().parent / "styles.css"

st.markdown(
    f"<style>{css_path.read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)
# Application header.
st.html(
    """
    <div class="workspace-header">
        <h1>📖 Academic Research Paper Assistant</h1>
        <p>AI-powered question answering for academic research papers using RAG.</p>
        <div class="workspace-features">
            <span>◈ Local AI</span>
            <span>◈ RAG Architecture</span>
            <span>◈ Source Citations</span>
        </div>
    </div>
    """
)
# Main workspace layout.
document_col, question_col = st.columns(
    [2, 3],
    gap="medium",
)
with document_col:
    st.subheader("📂 Research Document")

    uploaded_file = st.file_uploader(
        "Upload research paper",
        type=["pdf"],
        help="Upload a PDF containing selectable text.",
    )

    st.caption("PDF files only · Selectable text required")
# Display guidance before a research paper is uploaded.
if uploaded_file is None:
    st.session_state.pop("uploaded_file_hash", None)
    st.session_state.pop("upload_result", None)
    with question_col:
        st.subheader("💬 Ask AI Assistant")

        st.caption(
            "Ask questions about your research paper "
            "and receive evidence-based answers."
        )

        st.info("Upload a research paper to get started.")

        st.markdown("**How it works**")

        st.markdown(
            """
            1. Upload an academic research paper.
            2. Process the research paper.
            3. Enter your research question.
            4. Select a retrieval method.
            5. Generate an answer with PDF page citations.
            """
        )
if uploaded_file is not None:
    error_col = document_col
    try:
        file_content = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_content).hexdigest()

        if st.session_state.get("uploaded_file_hash") != file_hash:
            upload_result = upload_pdf(
                uploaded_file.name,
                file_content,
            )

            st.session_state["upload_result"] = upload_result
            st.session_state["uploaded_file_hash"] = file_hash

        upload_result = st.session_state["upload_result"]

        source_id = upload_result["source_id"]
        page_count = upload_result["page_count"]
        chunk_count = upload_result["chunk_count"]
        full_text = upload_result["extracted_text"]

        with document_col:
            st.success("PDF opened successfully!")

            if full_text.strip():
                st.markdown("**Document Overview**")
                st.caption(uploaded_file.name)

                col1, col2 = st.columns(2)

                col1.metric("PDF Pages", page_count)
                col2.metric("Text Chunks", chunk_count)

                st.caption(f"Document size: {uploaded_file.size / 1000:.1f} KB")

            else:
                st.warning(
                    "No selectable text was found. The PDF may contain scanned pages."
                )

            if st.button(
                "Process Research Paper",
                type="primary",
                use_container_width=True,
                disabled=not chunk_count,
                help="Generate embeddings and store the paper for retrieval.",
            ):
                if not chunk_count:
                    st.warning("No text chunks were available to store.")
                else:
                    with st.spinner(
                        "Processing research paper and generating embeddings..."
                    ):
                        process_pdf(source_id)

                    st.success("Research paper processed successfully!")

            if full_text.strip():
                with st.expander("View Extracted Text"):
                    st.text_area(
                        "Extracted PDF Text",
                        value=full_text,
                        height=300,
                        disabled=True,
                        label_visibility="collapsed",
                    )

        if not chunk_count:
            with question_col:
                st.subheader("💬 Ask AI Assistant")
                st.caption(
                    "Ask questions about your research paper "
                    "and receive evidence-based answers."
                )
                st.info(
                    "Please upload a valid PDF containing "
                    "selectable text to get started."
                )

        else:
            error_col = question_col

            with question_col:
                st.subheader("💬 Ask AI Assistant")

                st.caption(
                    "Ask questions about your research paper "
                    "and receive evidence-based answers."
                )

                question = st.text_area(
                    "Research Question",
                    placeholder=("e.g., What are the main findings of this study?"),
                    height=120,
                )
                question_feedback = st.empty()

                rag_mode = st.radio(
                    "RAG Mode",
                    ["Traditional RAG", "Agentic RAG"],
                    horizontal=False,
                )

                retrieval_method = "Similarity Search"

                if rag_mode == "Traditional RAG":
                    retrieval_method = st.radio(
                        "Retrieval Method",
                        ["Similarity Search", "MMR", "Hybrid Search"],
                        horizontal=False,
                    )

                    retrieval_descriptions = {
                        "Similarity Search": (
                            "Finds passages that are semantically similar "
                            "to your question."
                        ),
                        "MMR": (
                            "Balances relevance and diversity to reduce "
                            "redundant retrieved passages."
                        ),
                        "Hybrid Search": (
                            "Combines semantic and keyword-based retrieval "
                            "to find relevant passages."
                        ),
                    }

                    st.info(retrieval_descriptions[retrieval_method])

                else:
                    st.info(
                        "**Automatic Retrieval Selection**\n\n"
                        "The AI agent automatically selects the most "
                        "appropriate retrieval tool based on your "
                        "research question."
                    )
                answer_length = st.radio(
                    "Answer Length",
                    ["Concise", "Detailed"],
                    horizontal=True,
                )
                if answer_length == "Concise":
                    st.caption("Short, direct answers with PDF citations.")
                else:
                    st.caption("Comprehensive explanations with PDF citations.")

                generate_clicked = st.button(
                    "Generate Answer",
                    type="primary",
                    use_container_width=True,
                )

            if generate_clicked:
                if not question.strip():
                    question_feedback.warning("Please enter a question.")

                else:
                    with (
                        question_col,
                        st.spinner(
                            "Retrieving evidence and generating an answer. "
                            "This may take a few minutes..."
                        ),
                    ):
                        response = ask_question(
                            source_id=source_id,
                            question=question,
                            rag_mode=rag_mode,
                            retrieval_method=retrieval_method,
                            answer_length=answer_length,
                        )

                    answer = response["answer"]
                    selected_tools = response["selected_tools"]
                    citation_check = response["citation_validation"]
                    retrieval_time = response["retrieval_time"]
                    generation_time = response["generation_time"]
                    results = response["supporting_evidence"]

                    st.divider()
                    st.subheader("📊 Research Results")
                    st.caption(f"RAG Mode: {rag_mode}")

                    if rag_mode == "Agentic RAG":
                        tools_name = {
                            "similarity_search": "Similarity Search",
                            "mmr_search": "MMR",
                            "hybrid_search": "Hybrid Search",
                        }

                        selected_tools_names = [
                            tools_name.get(tool, tool) for tool in selected_tools
                        ]

                        st.info(
                            "**Agent-selected retrieval tools:** "
                            + ", ".join(selected_tools_names)
                        )

                    with st.container(
                        border=True,
                        key="answer_panel",
                    ):
                        st.markdown("**Generated Answer**")
                        st.markdown(answer)

                    if not citation_check["has_citations"]:
                        st.warning(
                            "Citation validation: No PDF page citations were detected."
                        )

                    elif citation_check["invalid_pages"]:
                        st.warning(
                            "Citation validation: The answer cites "
                            "pages outside the retrieved context: "
                            f"{citation_check['invalid_pages']}"
                        )

                    else:
                        st.success(
                            "Citation validation passed. All detected "
                            "page citations refer to retrieved PDF pages."
                        )

                    st.markdown("**Query Performance**")

                    metric1, metric2, metric3 = st.columns(3)

                    metric1.metric(
                        "🤖 Agent + Retrieval Time"
                        if rag_mode == "Agentic RAG"
                        else "⚡ Retrieval Time",
                        f"{retrieval_time:.2f} s",
                    )

                    metric2.metric(
                        "⏱ Generation Time",
                        f"{generation_time:.2f} s",
                    )

                    metric3.metric(
                        "📄 Retrieved Passages",
                        len(results),
                    )

                    st.subheader("📑 Supporting Evidence")

                    st.caption(
                        "Explore the retrieved research passages "
                        "and their original PDF page references."
                    )

                    with st.expander(
                        f"View Retrieved Passages ({len(results)})",
                        expanded=False,
                    ):
                        for index, result in enumerate(results, start=1):
                            with st.container(border=True):
                                st.markdown(
                                    f"**Passage {index} | PDF Page {result['page']}**"
                                )

                                st.write(result["text"])
    except requests.exceptions.ConnectionError:
        error_col.error(
            "Unable to connect to the FastAPI backend. "
            "Please make sure the API server is running."
        )

    except requests.exceptions.Timeout:
        error_col.error("The API request timed out. Please try again.")

    except requests.exceptions.HTTPError as error:
        try:
            detail = error.response.json().get("detail", str(error))
        except ValueError:
            detail = str(error)

        if error_col is question_col and error.response.status_code == 400:
            question_feedback.warning(detail)
        else:
            error_col.error(detail)
    except Exception as error:  # noqa: BLE001
        error_col.error(str(error))

        if error_col is document_col:
            with question_col:
                st.subheader("💬 Ask AI Assistant")
                st.caption(
                    "Ask questions about your research paper "
                    "and receive evidence-based answers."
                )
                st.info(
                    "Please upload a valid PDF containing "
                    "selectable text to get started."
                )
# Application footer.
st.html(
    """
    <div class="workspace-footer">
        <p>COMP 699 · Professional Seminar Software · Rivier University</p>
    </div>
    """
)
