import os
from typing import Dict, Any, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.services.milvus_store import MilvusRAGStore


class HealthcareRAG:
    def __init__(self):
        self.store = MilvusRAGStore()
        self.llm = None
        self._init_llm()
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a healthcare policy assistant. Use the retrieved context to answer clearly and safely. Avoid medical diagnosis. If the answer is not present in the context, say you don't know."),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ])

    def _init_llm(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                self.llm = ChatOpenAI(
                    model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
                    temperature=0,
                    api_key=api_key,
                )
            except Exception:
                self.llm = None

    def answer(self, question: str, model: Optional[str] = None, api_key: Optional[str] = None) -> Dict[str, Any]:
        docs = self.store.search(question, limit=3)
        context = "\n\n".join([doc["text"] for doc in docs])
        if api_key or self.llm:
            try:
                llm = self.llm
                if api_key:
                    llm = ChatOpenAI(model=model or os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0, api_key=api_key)
                formatted_prompt = self.prompt.format_messages(question=question, context=context)
                response = llm.invoke(formatted_prompt)
                return {
                    "answer": response.content,
                    "sources": docs,
                }
            except Exception:
                pass
        return {
            "answer": self._fallback_answer(question, context),
            "sources": docs,
        }

    def _fallback_answer(self, question: str, context: str) -> str:
        if not context:
            return "I could not find relevant healthcare or policy details in the indexed data."
        return (
            "Based on the available healthcare records, here is a concise answer: "
            f"{context[:700]}"
        )
