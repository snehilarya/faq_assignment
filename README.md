# AI-Powered FAQ Assistant

This project implements a **Retrieval-Augmented Generation (RAG)**
system using **Google Gemini**, **PostgreSQL with pgvector**, and
**FastAPI**.\
It ingests a FAQ knowledge base, retrieves relevant FAQs using
embeddings, and generates natural language answers with Gemini.

------------------------------------------------------------------------

## Features

-   **FAQ Ingestion**: Loads questions and answers from `faqs.csv` into
    PostgreSQL with vector embeddings.
-   **Embedding Search**: Uses pgvector to perform similarity search on
    question embeddings.
-   **RAG Pipeline**: Retrieves relevant FAQs and generates a
    conversational answer using Gemini.
-   **FastAPI Endpoints**:
    -   `/search`: Retrieves top-k most relevant FAQs.
    -   `/rag`: Generates a contextual answer using Gemini and retrieved
        FAQs.

------------------------------------------------------------------------

## Project Structure

    .
    ├── faqs.csv               # FAQ knowledge base (Question, Answer)
    ├── generator.py           # Script to create table, load data, and generate embeddings
    ├── main.py                # FastAPI app with search and RAG endpoints
    ├── requirements.txt       # Python dependencies
    ├── .env                   # API keys and DB credentials
    └── README.md              # Project documentation

------------------------------------------------------------------------

## Setup

### 1. Clone Repository

``` bash
git clone <your-repo-url>
cd ai-faq-assistant
```

### 2. Install Dependencies

``` bash
pip install -r requirements.txt
```
### 3. Configure Environment Variables

Create a `.env` file in the project root:

``` ini
# Gemini API Key
GEMINI_API_KEY=your_gemini_api_key_here

# PostgreSQL Database Config
DB_NAME=your_db_name
DB_USER=your_db_username
DB_PASSWORD=your_secure_password_here
DB_HOST=localhost
```

### 4. Enable pgvector Extension

In PostgreSQL:

``` sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### 5. Ingest FAQ Data

Run the ingestion script:

``` bash
python generator.py
```

This will: - Create the `faq` table with `VECTOR(768)` column. -
Generate embeddings for each FAQ using Gemini. - Store questions,
answers, and embeddings in PostgreSQL.

------------------------------------------------------------------------

## Run the API

Start FastAPI server:

``` bash
uvicorn main:app --reload
```

API docs available at: <http://localhost:8000/docs>

------------------------------------------------------------------------

## 🛠️ Design Choices

-   **Embedding-based Retrieval**: More accurate than keyword search,
    powered by `pgvector`.
-   **Gemini Model**: Used both for embeddings (`models/embedding-001`)
    and for natural language generation (`gemini-1.5-flash`).
-   **FastAPI**: Lightweight and fast web framework with built-in
    interactive docs.
-   **PostgreSQL**: Robust database with pgvector extension for
    similarity search.

------------------------------------------------------------------------

## ✅ Deliverables

-   Generation pipeline (`generators.py`)
-   REST API (`main.py`)
-   Example endpoints: `/search` and `/rag`
-   Documentation (`README.md`)
-   Ready for deployment & demo
