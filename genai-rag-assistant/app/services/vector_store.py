import json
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
