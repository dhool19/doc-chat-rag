# doc-chat-rag
A conversational RAG (Retrieval-Augmented Generation) chatbot built with LangChain, LangSmith, ChromaDB, and Streamlit. It allows you to upload PDF documents, ask questions about them, and handle natural follow-up questions using chat history.

## Features

- **Document Ingestion:** Loads and splits local PDF files.
- **Vector Search:** Stores document embeddings locally using ChromaDB.
- **Chat History:** Remembers context for follow-up questions.
- **Streamlit UI:** Simple, interactive chat interface.

## TechStack

- **Python** (Core language)
- **LangChain** (RAG orchestration and prompt chaining)
- **LangSmith** (Tracing and debugging LLM application)
- **ChromaDB** (Local vector database)
- **OpenAI API** 
  - LLM: `gpt-4o-mini`
  - Embeddings: `text-embedding-3-small`
- **Streamlit** (Frontend UI)

## Setup

1. Create and activate a Python virtual environment.

2. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` in the root directory and add your OpenAI API and LangSmith credentials.

## Run the backend

Build the vector database. Run this once, or whenever you add a new document. Run the following command from the project root directory:

```powershell
python ingest.py
```

## Run the frontend

In the same virtual environment and from the project root, run the following command:

```powershell
python -m streamlit run app.py
```
