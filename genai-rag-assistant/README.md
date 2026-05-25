# GenAI RAG Assistant

A FastAPI-based Retrieval-Augmented Generation (RAG) assistant that answers user questions using a small document knowledge base. The app retrieves relevant chunks with sentence-transformer embeddings, builds a grounded prompt, and uses an LLM for final response generation. If the LLM provider is rate-limited, the app falls back to a safe extractive answer from retrieved context instead of hallucinating.

## Submission Links

- GitHub Repository Link: `TODO: add your GitHub repository URL`
- Hosted Live Application Link: `TODO: add your deployed application URL`
- Demo Video Link: `TODO: add your demo video URL`

## Architecture Diagram

```mermaid
flowchart TD
    User["User in browser"] --> Frontend["Static frontend<br/>HTML, CSS, JS"]
    Frontend --> API["FastAPI /api/chat"]
    API --> Retriever["RAG retrieval service"]
    Retriever --> Embedder["SentenceTransformer<br/>all-MiniLM-L6-v2"]
    Retriever --> VectorStore["vector_store.json<br/>embedded document chunks"]
    VectorStore --> Retriever
    Retriever --> PromptBuilder["Prompt builder<br/>context + history + question"]
    PromptBuilder --> LLM["OpenAI Chat Completions"]
    LLM --> API
    API --> Frontend
    API --> Fallback["Retrieval fallback<br/>when LLM is rate-limited"]
    Fallback --> Frontend
```

## RAG Workflow Explanation

1. The user enters a question in the browser.
2. The frontend sends the question and session ID to `POST /api/chat`.
3. The backend embeds the user query with `all-MiniLM-L6-v2`.
4. The query embedding is compared with stored document chunk embeddings from `vector_store.json`.
5. The top matching chunks above the similarity threshold are selected as context.
6. The app builds a prompt that instructs the LLM to answer only from the retrieved context.
7. If the LLM succeeds, the response is returned with `answerSource: "llm"`.
8. If the LLM is rate-limited or unavailable and retrieved context exists, the app returns a safe extractive answer with `answerSource: "retrieval_fallback"`.
9. If no reliable context exists and the LLM is unavailable, the API returns a clean `503` response instead of inventing an answer.

## Embedding Strategy

The project uses the `sentence-transformers` model `all-MiniLM-L6-v2` for embeddings. This model is lightweight and suitable for local development because it gives good semantic similarity results without requiring a large GPU.

Documents are stored in `docs.json`. Each document is split into chunks, embedded, and saved into `vector_store.json`. At runtime, the user query is embedded using the same model so it can be compared against the stored vectors.

## Similarity Search Logic

Similarity search is implemented in `app/services/rag_service.py`.

- The query is encoded into an embedding vector.
- Stored chunk embeddings are loaded from `vector_store.json`.
- Cosine similarity is calculated between the query vector and each chunk vector.
- Results are sorted by score in descending order.
- The app keeps up to `TOP_K = 3` chunks.
- Chunks below `SIMILARITY_THRESHOLD = 0.5` are ignored.

This prevents unrelated documents from being passed into the prompt and helps reduce hallucinations.

## Prompt Design Reasoning

The prompt is intentionally strict:

```text
Use ONLY the provided context below to answer the question.
If the context does not contain the answer, say "I don't have enough information to answer that."
```

This design keeps the assistant grounded in the retrieved documents. It also includes short conversation history so the assistant can answer follow-up questions while still prioritizing retrieved context.

The app also handles real-world LLM failures. If OpenAI returns quota or rate-limit errors, the system does not repeatedly retry. Instead, it returns a retrieved document answer when context is available, or a clean unavailable error when context is missing.

## Setup Instructions

### 1. Clone the repository

```powershell
git clone <your-github-repository-url>
cd genai-rag-assistant
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file:

```env
LLM_PROVIDER=openai
LLM_API_KEY=replace-with-your-api-key
LLM_MODEL=gpt-3.5-turbo
```

The `.env` file is ignored by Git and should not be committed.

### 5. Run the app

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open the app:

```text
http://127.0.0.1:8000
```

If Hugging Face is already cached locally and your network blocks metadata checks, run with offline mode:

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

### 6. Run tests

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests
```

Expected result:

```text
Ran 5 tests
OK
```

## GitHub Pages Live Website

GitHub Pages is a static hosting service, so it cannot run the Python FastAPI backend. For the required live website link, this repository includes a GitHub Pages-compatible demo in the `docs/` folder. It runs completely in the browser and answers from the same sample knowledge base.

To publish it:

1. Push the repository to GitHub.
2. Open the repository on GitHub.
3. Go to `Settings` > `Pages`.
4. Under `Build and deployment`, choose `Deploy from a branch`.
5. Select branch `main` and folder `/docs`.
6. Click `Save`.

Your live URL will look like:

```text
https://YOUR_USERNAME.github.io/YOUR_REPOSITORY_NAME/
```

After GitHub Pages is live, replace the hosted live application placeholder in the Submission Links section with that URL.

## Screenshots

### Known Question Answered From Knowledge Base

![Known question answered by RAG](screenshots/rag-known-answer.png)

### Unknown Question Safely Rejected

![Unknown question without reliable context](screenshots/rag-unknown-question.png)

## Example Questions

Try these questions to verify the knowledge base:

```text
How do I reset my password?
How can I delete my account?
How do I contact support?
What is the refund policy?
What payment methods do you accept?
```

Try this question to verify hallucination protection:

```text
What is your CEO name?
```

Expected behavior: the app should not invent an answer when no relevant document context exists.

## Demo Video Recommendation

The demo video should show:

1. Starting the server locally.
2. Opening `http://127.0.0.1:8000`.
3. Asking a known question such as "How do I reset my password?"
4. Showing the correct document-grounded response.
5. Asking an unknown question such as "What is your CEO name?"
6. Showing that the app does not hallucinate.
7. Briefly explaining the vector store, similarity search, and fallback behavior.

## Project Structure

```text
genai-rag-assistant/
|-- app/
|   |-- main.py
|   |-- models/
|   |-- routes/
|   |-- services/
|   `-- utils/
|-- docs/
|   |-- index.html
|   |-- script.js
|   `-- style.css
|-- frontend/
|   |-- index.html
|   |-- script.js
|   `-- style.css
|-- screenshots/
|-- tests/
|-- docs.json
|-- requirements.txt
`-- vector_store.json
```

## Reliability Features

- OpenAI SDK retry storms are disabled with `max_retries=0`.
- The app returns typed LLM statuses internally, such as `ok`, `rate_limited`, `auth_error`, `timeout`, and `unavailable`.
- Known questions can still be answered from retrieved documents when OpenAI quota is exhausted.
- Unknown questions are rejected safely instead of hallucinated.
