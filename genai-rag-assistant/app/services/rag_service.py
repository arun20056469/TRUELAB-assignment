import numpy as np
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
    context_text = '\n\n'.join(
        [f"[{c['title']}] {c['text']}" for c in context_chunks]
    )
    history_text = ''
    for turn in history:
        history_text += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"

    prompt = f"""You are a helpful, accurate assistant.

Use ONLY the provided context below to answer the question. If the context does not contain the answer, say "I don't have enough information to answer that."

Context:
{context_text}

Conversation history:
{history_text}

Question: {question}

Answer:"""
    return prompt
