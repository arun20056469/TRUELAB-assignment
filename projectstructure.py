#!/usr/bin/env python3
"""
setup_project.py
Run this script to create the entire RAG Assistant project structure with all source code.
"""

import os

# Define the base directory name
BASE_DIR = "genai-rag-assistant"

# Define the folder structure
folders = [
    "app/routes",
    "app/services",
    "app/models",
    "app/prompts",
    "app/utils",
    "frontend"
]

# Define file paths and their content
file_contents = {
    # Top-level files
    "requirements.txt": """fastapi
uvicorn[standard]
python-dotenv
numpy
scikit-learn
sentence-transformers
openai
""",
    
    ".env.example": """LLM_API_KEY=your_openai_api_key
LLM_PROVIDER=openai
""",
    
    "docs.json": """[
  {
    "title": "Reset Password",
    "content": "Users can reset their password from Settings > Security. Click 'Forgot Password' and follow the instructions sent to your email."
  },
  {
    "title": "Account Deletion",
    "content": "To delete your account, go to Account Settings > Delete Account. This action is permanent and cannot be undone."
  },
  {
    "title": "Refund Policy",
    "content": "Refunds are processed within 5-7 business days after the return is received. Items must be in original condition."
  },
  {
    "title": "Shipping Policy",
    "content": "Orders are shipped within 2 business days. Standard shipping takes 5-7 days, express shipping takes 1-2 days."
  },
  {
    "title": "Contact Support",
    "content": "You can contact support via email at support@example.com or call 1-800-555-1234. Our hours are 9AM-5PM EST."
  },
  {
    "title": "Return Process",
    "content": "Initiate a return from your order history. Print the prepaid label, attach it to the package, and drop it at any postal office. Return tracking is available in your account."
  },
  {
    "title": "Privacy Policy",
    "content": "We do not sell your personal data. All information is encrypted at rest and in transit. You can request data deletion by contacting privacy@example.com."
  },
  {
    "title": "Payment Methods",
    "content": "We accept Visa, Mastercard, American Express, PayPal, and Apple Pay. All transactions are secured with 256-bit encryption."
  },
  {
    "title": "Discount Codes",
    "content": "Enter your discount code at checkout. Only one code per order. Codes cannot be applied to past purchases. Expiration dates are listed on the promotion."
  },
  {
    "title": "Troubleshooting Login",
    "content": "If you can't log in, first check your email for account activation. Use 'Forgot Password' on the login page. If the issue persists, clear your browser cache or try a different browser."
  }
]
""",

    # app/__init__.py
    "app/__init__.py": "",

    # app/utils/__init__.py
    "app/utils/__init__.py": "",
    "app/utils/config.py": """import os
from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_HISTORY = 5
TOP_K = 3
SIMILARITY_THRESHOLD = 0.5
""",
    "app/utils/chunker.py": """import re

def chunk_text(text, max_words=250):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    current_chunk = []
    current_len = 0
    for sent in sentences:
        words = sent.split()
        if current_len + len(words) <= max_words:
            current_chunk.append(sent)
            current_len += len(words)
        else:
            if current_chunk:
                chunks.append(' '.join(current_chunk))
            current_chunk = [sent]
            current_len = len(words)
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    return chunks
""",

    # app/models/__init__.py
    "app/models/__init__.py": "",
    "app/models/schemas.py": """from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    sessionId: str = Field(..., min_length=1, description="Session identifier")
    message: str = Field(..., min_length=1, description="User message")

class ChatResponse(BaseModel):
    reply: str
    tokensUsed: int = 0
    retrievedChunks: int = 0
""",

    # app/services/__init__.py
    "app/services/__init__.py": "",
    "app/services/vector_store.py": """import json
import numpy as np
from sentence_transformers import SentenceTransformer
from app.utils.chunker import chunk_text
from app.utils.config import EMBEDDING_MODEL

_model = SentenceTransformer(EMBEDDING_MODEL)

def load_knowledge_base(path='docs.json'):
    with open(path, 'r') as f:
        return json.load(f)

def prepare_chunks(documents):
    chunks = []
    for doc in documents:
        for chunk in chunk_text(doc['content']):
            chunks.append({
                'title': doc['title'],
                'chunk': chunk,
                'source': doc.get('source', 'docs.json')
            })
    return chunks

def build_and_save_vector_store(path='vector_store.json'):
    docs = load_knowledge_base()
    chunks = prepare_chunks(docs)
    texts = [c['chunk'] for c in chunks]
    embeddings = _model.encode(texts, convert_to_numpy=True)
    store = []
    for i, chunk in enumerate(chunks):
        store.append({
            'chunk_id': i,
            'title': chunk['title'],
            'text': chunk['chunk'],
            'source': chunk['source'],
            'embedding': embeddings[i].tolist()
        })
    with open(path, 'w') as f:
        json.dump(store, f)
    print(f"Vector store saved with {len(store)} chunks.")
    return store

def load_vector_store(path='vector_store.json'):
    try:
        with open(path, 'r') as f:
            store = json.load(f)
        print(f"Vector store loaded with {len(store)} chunks.")
        return store
    except FileNotFoundError:
        print("Vector store not found. Building from docs.json ...")
        return build_and_save_vector_store(path)
""",
    "app/services/rag_service.py": """import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from app.services.vector_store import load_vector_store
from app.utils.config import EMBEDDING_MODEL, TOP_K, SIMILARITY_THRESHOLD

_model = SentenceTransformer(EMBEDDING_MODEL)
_vector_store = load_vector_store()

def retrieve_context(query: str):
    query_emb = _model.encode([query], convert_to_numpy=True)
    store_embs = np.array([item['embedding'] for item in _vector_store])
    similarities = cosine_similarity(query_emb, store_embs)[0]

    top_indices = np.argsort(similarities)[::-1][:TOP_K]
    results = []
    for idx in top_indices:
        score = float(similarities[idx])
        if score >= SIMILARITY_THRESHOLD:
            results.append({
                'text': _vector_store[idx]['text'],
                'title': _vector_store[idx]['title'],
                'score': score
            })
    return results

def build_prompt(context_chunks, history, question):
    context_text = '\\n\\n'.join(
        [f"[{c['title']}] {c['text']}" for c in context_chunks]
    )
    history_text = ''
    for turn in history:
        history_text += f"User: {turn['user']}\\nAssistant: {turn['assistant']}\\n"

    prompt = f\"\"\"You are a helpful, accurate assistant.

Use ONLY the provided context below to answer the question. If the context does not contain the answer, say "I don't have enough information to answer that."

Context:
{context_text}

Conversation history:
{history_text}

Question: {question}

Answer:\"\"\"
    return prompt
""",
    "app/services/llm_service.py": """import time
import openai
from app.utils.config import LLM_API_KEY, LLM_PROVIDER

if LLM_PROVIDER == 'openai':
    openai.api_key = LLM_API_KEY
elif LLM_PROVIDER == 'gemini':
    import google.generativeai as genai
    genai.configure(api_key=LLM_API_KEY)
else:
    raise ValueError(f"Unsupported LLM provider: {LLM_PROVIDER}")

def generate(prompt: str, temperature: float = 0.2) -> str:
    try:
        if LLM_PROVIDER == 'openai':
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=300,
                request_timeout=15
            )
            return response['choices'][0]['message']['content'].strip()
        elif LLM_PROVIDER == 'gemini':
            model = genai.GenerativeModel('gemini-pro')
            resp = model.generate_content(prompt, generation_config={"temperature": temperature})
            return resp.text.strip()
    except openai.error.AuthenticationError:
        return "Error: Invalid API key. Please check your configuration."
    except openai.error.Timeout:
        return "Error: Request timed out. Please try again."
    except openai.error.RateLimitError:
        return "Error: Rate limit exceeded. Please wait a moment."
    except Exception as e:
        return f"An unexpected error occurred: {str(e)}"
""",

    # app/routes/__init__.py
    "app/routes/__init__.py": "",
    "app/routes/chat.py": """from fastapi import APIRouter, HTTPException, Request
from app.models.schemas import ChatRequest, ChatResponse
from app.services.rag_service import retrieve_context, build_prompt
from app.services.llm_service import generate
from app.utils.config import MAX_HISTORY
from collections import defaultdict
import logging

router = APIRouter()

sessions = defaultdict(list)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@router.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.sessionId.strip():
        raise HTTPException(status_code=400, detail="sessionId is required")
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message field is required")

    session_id = request.sessionId
    message = request.message

    retrieved = retrieve_context(message)
    retrieved_count = len(retrieved)
    logger.info(f"Query: '{message}' | Retrieved {retrieved_count} chunks | Scores: {[r['score'] for r in retrieved]}")

    history = sessions[session_id][-MAX_HISTORY:]
    prompt = build_prompt(retrieved, history, message)
    reply = generate(prompt)

    sessions[session_id].append({
        "user": message,
        "assistant": reply
    })

    tokens_used = len(prompt.split()) + len(reply.split())

    return ChatResponse(
        reply=reply,
        tokensUsed=tokens_used,
        retrievedChunks=retrieved_count
    )

@router.get("/health")
async def health():
    return {"status": "healthy"}
""",

    # app/main.py
    "app/main.py": """from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.routes.chat import router as chat_router
import os

app = FastAPI(title="GenAI RAG Assistant")

app.include_router(chat_router)

frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")
""",

    # app/prompts/__init__.py (empty)
    "app/prompts/__init__.py": "",
    # Optional: you can place the prompt template in a separate file, but it's inside rag_service.py for simplicity.

    # frontend files
    "frontend/index.html": """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>RAG Assistant</title>
    <link rel="stylesheet" href="style.css">
</head>
<body>
    <div class="chat-container">
        <div class="header">RAG Assistant</div>
        <div class="messages" id="messages"></div>
        <div class="input-area">
            <input type="text" id="userInput" placeholder="Ask me anything..." autocomplete="off">
            <button id="sendBtn">Send</button>
        </div>
        <div class="loading" id="loading">Thinking...</div>
    </div>
    <script src="script.js"></script>
</body>
</html>
""",
    "frontend/style.css": """body { font-family: 'Segoe UI', Tahoma, sans-serif; background: #f0f2f5; display: flex; justify-content: center; padding-top: 2rem; }
.chat-container { width: 480px; background: white; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); overflow: hidden; }
.header { background: #4a6cf7; color: white; padding: 1rem; font-size: 1.2rem; text-align: center; }
.messages { height: 400px; overflow-y: auto; padding: 1rem; background: #fafafa; display: flex; flex-direction: column; }
.message { margin-bottom: 0.8rem; display: flex; }
.user { justify-content: flex-end; }
.assistant { justify-content: flex-start; }
.message span { max-width: 80%; padding: 0.6rem 1rem; border-radius: 18px; line-height: 1.4; }
.user span { background: #4a6cf7; color: white; border-bottom-right-radius: 4px; }
.assistant span { background: #e9ecef; color: #333; border-bottom-left-radius: 4px; }
.input-area { display: flex; padding: 0.8rem; border-top: 1px solid #ddd; }
.input-area input { flex: 1; padding: 0.6rem; border: 1px solid #ccc; border-radius: 8px; font-size: 1rem; }
.input-area button { margin-left: 0.5rem; padding: 0.6rem 1.2rem; background: #4a6cf7; color: white; border: none; border-radius: 8px; cursor: pointer; }
.input-area button:hover { background: #3a56d4; }
.loading { text-align: center; color: #888; padding: 0.6rem; font-style: italic; display: none; }
""",
    "frontend/script.js": """const messagesDiv = document.getElementById('messages');
const userInput = document.getElementById('userInput');
const sendBtn = document.getElementById('sendBtn');
const loadingDiv = document.getElementById('loading');

let sessionId = localStorage.getItem('rag_sessionId');
if (!sessionId) {
    sessionId = crypto.randomUUID();
    localStorage.setItem('rag_sessionId', sessionId);
}

function addMessage(text, sender) {
    const div = document.createElement('div');
    div.className = `message ${sender}`;
    div.innerHTML = `<span>${text}</span>`;
    messagesDiv.appendChild(div);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

async function sendMessage() {
    const message = userInput.value.trim();
    if (!message) return;
    addMessage(message, 'user');
    userInput.value = '';
    loadingDiv.style.display = 'block';

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessionId, message })
        });
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Server error');
        }
        const data = await response.json();
        addMessage(data.reply, 'assistant');
    } catch (error) {
        addMessage(`Error: ${error.message}`, 'assistant');
    } finally {
        loadingDiv.style.display = 'none';
    }
}

sendBtn.addEventListener('click', sendMessage);
userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendMessage();
});
""",

    ".gitignore": """venv/
.env
__pycache__/
*.pyc
vector_store.json
"""
}

# Create base directory
os.makedirs(BASE_DIR, exist_ok=True)

# Create subdirectories
for folder in folders:
    os.makedirs(os.path.join(BASE_DIR, folder), exist_ok=True)

# Write files
for filepath, content in file_contents.items():
    full_path = os.path.join(BASE_DIR, filepath)
    with open(full_path, 'w', encoding='utf-8') as f:
        f.write(content.strip() + '\n')

print(f"✅ Project structure created in '{BASE_DIR}/'")
print("Next steps:")
print("1. cd genai-rag-assistant")
print("2. python -m venv venv && source venv/bin/activate   # (Windows: venv\\Scripts\\activate)")
print("3. pip install -r requirements.txt")
print("4. Copy .env.example to .env and add your API key")
print("5. python -c \"from app.services.vector_store import build_and_save_vector_store; build_and_save_vector_store()\"")
print("6. uvicorn app.main:app --reload")