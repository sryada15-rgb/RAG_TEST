import json
import os
from pathlib import Path
from typing import List, Dict, Any

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "healthcare_documents.json"


def load_documents(path: str | None = None) -> List[Dict[str, Any]]:
    source = Path(path) if path else DATA_PATH
    with open(source, "r", encoding="utf-8") as f:
        return json.load(f)


def chunk_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks = []
    for doc in documents:
        text = format_document(doc)
        chunks.append({
            "id": doc["id"],
            "type": doc["type"],
            "source": doc.get("name") or doc.get("plan"),
            "text": text,
            "metadata": {k: v for k, v in doc.items() if k not in {"id", "type", "name", "plan", "notes", "coverage", "exclusions", "copay", "network"}},
        })
    return chunks


def format_document(doc: Dict[str, Any]) -> str:
    if doc["type"] == "client":
        return (
            f"Client Profile: {doc.get('name', '')}. "
            f"Age: {doc.get('age', '')}. Plan: {doc.get('plan', '')}. "
            f"Diagnosis: {doc.get('diagnosis', '')}. "
            f"Medications: {', '.join(doc.get('medications', [])) or 'None'}. "
            f"Allergies: {', '.join(doc.get('allergies', [])) or 'None'}. "
            f"Notes: {doc.get('notes', '')}."
        )
    return (
        f"Policy: {doc.get('name', '')}. "
        f"Coverage: {doc.get('coverage', '')}. "
        f"Exclusions: {doc.get('exclusions', '')}. "
        f"Copay: {doc.get('copay', '')}. "
        f"Network: {doc.get('network', '')}."
    )


def build_index_payload(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    chunks = chunk_documents(documents)
    return [
        {
            "id": f"{chunk['id']}-{idx}",
            "text": chunk["text"],
            "metadata": {
                "source_id": chunk["id"],
                "type": chunk["type"],
                "source": chunk["source"],
                **chunk["metadata"],
            },
        }
        for idx, chunk in enumerate(chunks)
    ]
