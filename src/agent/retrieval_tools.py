from langchain_core.tools import tool

from retrieval.vector_store import (
    search_hybrid_chunks,
    search_mmr_chunks,
    search_similar_chunks,
)


def create_retrieval_tools(vector_store, source_id):
    """Create retrieval tools for the selected research paper."""

    @tool(response_format="content_and_artifact")
    def similarity_search(question: str):
        """Retrieve semantically relevant passages for focused questions."""
        results = search_similar_chunks(vector_store, question, source_id, k=4)
        return format_passages(results), results

    @tool(response_format="content_and_artifact")
    def mmr_search(question: str):
        """Retrieve relevant and diverse passages for broad questions."""
        results = search_mmr_chunks(vector_store, question, source_id, k=4)
        return format_passages(results), results

    @tool(response_format="content_and_artifact")
    def hybrid_search(question: str):
        """Retrieve passages using semantic and keyword-based search.
        Useful for technical terms, named methods, and specific details.
        """
        results = search_hybrid_chunks(vector_store, question, source_id, k=4)
        return format_passages(results), results

    return [similarity_search, mmr_search, hybrid_search]


def format_passages(results):
    """Format retrieved passages with their PDF page references."""

    if not results:
        return "No relevant passages were found"

    return "\n\n".join(
        f"[Page {doc.metadata['page']}]\n{doc.page_content}" for doc in results
    )
