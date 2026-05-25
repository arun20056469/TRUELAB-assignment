import re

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
