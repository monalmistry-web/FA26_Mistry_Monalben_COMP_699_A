import re
import time
from itertools import zip_longest

from agent.research_agent import run_research_agent
from generation.answer_generator import generate_answer, validate_answer_citations
from retrieval.vector_store import (
    create_vector_store,
    expand_with_neighbor_chunks,
    search_hybrid_chunks,
    search_mmr_chunks,
    search_similar_chunks,
    split_question_into_queries,
)


def is_reference_list_chunk(text):
    """Identify chunks containing multiple bibliography entries."""
    reference_entries = re.findall(
        r"\[\d{1,3}\]\s+[A-Z][A-Za-zÀ-ÿ.'’-]*\s+[A-Z]",
        text,
    )
    return len(reference_entries) >= 2


def ask_question(
    source_id,
    question,
    rag_mode,
    retrieval_method,
    answer_length,
):
    """Generate an answer using Traditional or Agentic RAG."""
    if not question.strip():
        raise ValueError("Please enter a question.")

    vector_store = create_vector_store()

    if not vector_store.get(
        where={"source_id": source_id},
        limit=1,
        include=[],
    )["ids"]:
        raise ValueError(
            "Please process the research paper before generating an answer."
        )
    retrieval_start = time.perf_counter()

    queries = split_question_into_queries(question)

    results = []
    seen_chunks = set()
    query_results = []
    selected_tools = []

    k_per_query = 4

    for query in queries:
        if rag_mode == "Agentic RAG":
            agent_result = run_research_agent(
                vector_store,
                source_id,
                query,
            )
            retrieved = agent_result["documents"]
            selected_tools.extend(agent_result["selected_tools"])

        elif retrieval_method == "Similarity Search":
            retrieved = search_similar_chunks(
                vector_store,
                query,
                source_id,
                k=k_per_query,
            )

        elif retrieval_method == "MMR":
            retrieved = search_mmr_chunks(
                vector_store,
                query,
                source_id,
                k=k_per_query,
            )

        else:
            retrieved = search_hybrid_chunks(
                vector_store,
                query,
                source_id,
                k=k_per_query,
            )

        retrieved = [
            doc for doc in retrieved if not is_reference_list_chunk(doc.page_content)
        ]

        expanded = expand_with_neighbor_chunks(
            vector_store,
            retrieved,
            source_id,
            max_chunks=20,
        )

        query_results.append(expanded)

    retrieval_time = time.perf_counter() - retrieval_start

    for group in zip_longest(*query_results):
        for result in group:
            if result is None:
                continue

            chunk_key = (
                result.metadata.get("page"),
                result.page_content,
            )

            if chunk_key not in seen_chunks:
                seen_chunks.add(chunk_key)
                results.append(result)

            if len(results) >= 20:
                break

        if len(results) >= 20:
            break

    context_results = [
        result for result in results if not is_reference_list_chunk(result.page_content)
    ]

    if not context_results:
        raise ValueError("No usable passages were found.")

    context = "\n\n".join(
        f"[Page {result.metadata['page']}]\n{result.page_content}"
        for result in context_results
    )

    valid_pages = {result.metadata["page"] for result in context_results}

    generation_start = time.perf_counter()

    if answer_length == "Concise":
        generation_question = (
            f"{question}\n\n"
            "Provide a concise, direct answer with PDF page citations. "
            "Avoid unnecessary explanations and repetition."
        )
    else:
        generation_question = question

    answer = generate_answer(
        generation_question,
        context,
        valid_pages,
    )

    generation_time = time.perf_counter() - generation_start

    citation_check = validate_answer_citations(
        answer,
        valid_pages,
    )

    return {
        "source_id": source_id,
        "question": question,
        "rag_mode": rag_mode,
        "retrieval_method": (
            retrieval_method if rag_mode == "Traditional RAG" else "Automatic"
        ),
        "answer_length": answer_length,
        "answer": answer,
        "selected_tools": list(dict.fromkeys(selected_tools)),
        "citation_validation": citation_check,
        "retrieval_time": round(retrieval_time, 2),
        "generation_time": round(generation_time, 2),
        "total_time": round(retrieval_time + generation_time, 2),
        "retrieved_passage_count": len(results),
        "supporting_evidence": [
            {
                "page": result.metadata["page"],
                "text": result.page_content,
            }
            for result in results
        ],
    }
