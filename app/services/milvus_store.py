import os
from typing import List, Dict, Any

from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

from app.services.preprocess import build_index_payload, load_documents


class MilvusRAGStore:
    def __init__(self, collection_name: str = "healthcare_rag"):
        self.collection_name = collection_name
        self.uri = os.getenv("MILVUS_URI", "http://localhost:19530")
        self.client = None
        self.embedder = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
        self.indexed_docs: List[Dict[str, Any]] = []
        self._use_milvus = False
        try:
            self.client = MilvusClient(uri=self.uri)
            self._ensure_collection()
            self._use_milvus = True
        except Exception:
            self._use_milvus = False

    def _ensure_collection(self) -> None:
        if not self.client:
            return
        if self.client.has_collection(collection_name=self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            dimension=384,
            auto_id=False,
            consistency_level="Strong",
        )
        self.client.create_index(
            collection_name=self.collection_name,
            field_name="embeddings",
            index_type="FLAT",
            metric_type="L2",
        )

    def load_and_index(self) -> None:
        docs = load_documents()
        payload = build_index_payload(docs)
        if self._use_milvus and self.client:
            data = []
            for item in payload:
                embedding = self.embedder.encode(item["text"], convert_to_numpy=False).tolist()
                data.append({
                    "id": item["id"],
                    "text": item["text"],
                    "embeddings": embedding,
                    "metadata": item["metadata"],
                })
            if self.client.has_collection(collection_name=self.collection_name):
                self.client.drop_collection(collection_name=self.collection_name)
            self.client.create_collection(collection_name=self.collection_name, dimension=384, auto_id=False, consistency_level="Strong")
            self.client.create_index(collection_name=self.collection_name, field_name="embeddings", index_type="FLAT", metric_type="L2")
            self.client.insert(collection_name=self.collection_name, data=data)
            return

        self.indexed_docs = []
        for item in payload:
            embedding = self.embedder.encode(item["text"], convert_to_numpy=False)
            self.indexed_docs.append({
                "id": item["id"],
                "text": item["text"],
                "metadata": item["metadata"],
                "embedding": embedding,
            })

    def add_text(self, text: str, source: str = "upload") -> None:
        embedding = self.embedder.encode(text, convert_to_numpy=False)
        embedding_vector = embedding.tolist() if hasattr(embedding, "tolist") else embedding
        document = {
            "id": f"upload-{len(self.indexed_docs)}",
            "text": text,
            "metadata": {"source": source, "type": "upload"},
            "embedding": embedding,
        }
        if self._use_milvus and self.client:
            self.client.insert(
                collection_name=self.collection_name,
                data=[{
                    "id": document["id"],
                    "text": text,
                    "embeddings": embedding_vector,
                    "metadata": document["metadata"],
                }],
            )
            return
        self.indexed_docs.append(document)

    def search(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        if not self.indexed_docs:
            self.load_and_index()

        if self._use_milvus and self.client:
            query_embedding = self.embedder.encode(query, convert_to_numpy=False).tolist()
            res = self.client.search(
                collection_name=self.collection_name,
                data=[query_embedding],
                anns_field="embeddings",
                output_fields=["text", "metadata"],
                limit=limit,
                consistency_level="Strong",
            )
            matches = []
            for hit in res[0]:
                matches.append({
                    "score": hit["distance"],
                    "text": hit["entity"].get("text"),
                    "metadata": hit["entity"].get("metadata"),
                })
            return matches

        query_embedding = self.embedder.encode(query, convert_to_numpy=False)
        matches = []
        for doc in self.indexed_docs:
            doc_embedding = doc["embedding"]
            if not isinstance(doc_embedding, list):
                doc_embedding = doc_embedding.tolist()
            similarity = 0.0
            if len(doc_embedding) == len(query_embedding):
                dot_product = sum(a * b for a, b in zip(doc_embedding, query_embedding))
                norm_a = sum(a * a for a in doc_embedding) ** 0.5
                norm_b = sum(b * b for b in query_embedding) ** 0.5
                denom = norm_a * norm_b
                similarity = 0.0 if denom == 0 else dot_product / denom
            matches.append((similarity, doc))

        matches.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, doc in matches[:limit]:
            results.append({
                "score": round(float(score), 4),
                "text": doc["text"],
                "metadata": doc["metadata"],
            })
        return results
