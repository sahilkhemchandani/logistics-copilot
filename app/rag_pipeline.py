from app.embedder import LogisticsRetriever
from app.llm_client import LLMClient
from app.prompts import SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE, QUERY_REFORMULATION_PROMPT
class LogisticsCopilot:
    def __init__(self):
        self.retriever = LogisticsRetriever()
        self.llm = LLMClient()

    def _reformat_query(self, query: str) -> str:
        """Use LLM to improve query before retrieval."""
        prompt = QUERY_REFORMULATION_PROMPT.format(question=query)
        return self.llm.generate(prompt, max_tokens=100)

    def _build_context(self, chunks: list[dict]) -> str:
        """Format retrieved chunks into context block."""
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Document {i} | Source: {chunk['source']} | "
                f"Type: {chunk['type']} | Relevance: {chunk['relevance_score']}]\n"
                f"{chunk['text']}"
            )
        return "\n\n".join(context_parts)

    def query(self, user_question: str, top_k: int = 5) -> dict:
        """Full RAG pipeline: retrieve → build context → generate answer."""

        # Step 1: Optionally reformat query for better retrieval
        search_query = self._reformat_query(user_question)

        # Step 2: Retrieve relevant chunks
        chunks = self.retriever.retrieve(search_query, top_k=top_k)

        # Step 3: Build context
        context = self._build_context(chunks)

        # Step 4: Build final prompt
        final_prompt = RAG_PROMPT_TEMPLATE.format(
            system_prompt=SYSTEM_PROMPT,
            context=context,
            question=user_question
        )

        # Step 5: Generate answer
        answer = self.llm.generate(final_prompt)

        return {
            "question": user_question,
            "answer": answer,
            "sources": [c["source"] for c in chunks],
            "chunks_used": len(chunks),
            "search_query_used": search_query
        }

    def stream_query(self, user_question: str, top_k: int = 5):
        """Streaming version for Streamlit real-time display."""
        search_query = self._reformat_query(user_question)
        chunks = self.retriever.retrieve(search_query, top_k=top_k)
        context = self._build_context(chunks)
        final_prompt = RAG_PROMPT_TEMPLATE.format(
            system_prompt=SYSTEM_PROMPT,
            context=context,
            question=user_question
        )

        sources = [c["source"] for c in chunks]
        return self.llm.stream_generate(final_prompt), sources, chunks