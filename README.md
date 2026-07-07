# Healthcare RAG with FastAPI, LangChain, SentenceTransformers, and Milvus

This project demonstrates a simple healthcare-domain retrieval-augmented generation (RAG) pipeline.

## Features
- FastAPI endpoint for question answering
- Sample healthcare client and policy documents
- Preprocessing for document formatting and chunking
- SentenceTransformer embeddings
- Milvus vector store integration
- LangChain + OpenAI-style LLM response generation

## Setup
1. Create a virtual environment
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your API keys
4. Start Milvus locally (for example via Docker)
5. Run the app: `python run.py`

## Example requests
- POST `/index` to build the vector index
- POST `/query` with JSON body `{ "question": "What does the Premium Care policy cover?" }`
