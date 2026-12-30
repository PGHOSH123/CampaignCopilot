"""RAG: extract text, clean it, chunk it, embed it, and search by cosine similarity."""
import io
import re

import numpy as np

try:
    import faiss
except ImportError:  # NumPy gives the same exact search for a small collection
    faiss = None

SUSPICIOUS = re.compile(
    r"ignore (all |any )?(previous|prior|above) instructions|disregard .{0,30}instructions|"
    r"you are now|system prompt|reveal .{0,30}(key|password|prompt)", re.IGNORECASE)


def extract_text(name, data):
    """Read text from PDF, TXT or Markdown bytes."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    if lower.endswith((".txt", ".md")):
        return data.decode("utf-8", errors="replace")
    raise ValueError("Only PDF, TXT and MD files are supported.")


def clean(text):
    text = re.sub(r"[ \t]+", " ", text.replace("\r", ""))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_text(text, size=700, overlap=120):
    """Cut at paragraph or sentence ends where possible; overlap keeps context across cuts."""
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must be less than half of size")
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def normalise(vectors):
    """With length-1 vectors, the inner product equals cosine similarity."""
    array = np.asarray(vectors, dtype="float32")
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)


class VectorIndex:
    def __init__(self, embed):
        self.embed = embed          # function: list of texts -> list of vectors
        self.chunks = []            # dicts with "text" and "source" (the metadata)
        self.vectors = None
        self.blocked = []           # sources of chunks rejected as possible prompt injection

    def add(self, documents, size=700, overlap=120):
        """documents is a list of (file name, raw text)."""
        new = []
        for source, text in documents:
            for chunk in chunk_text(clean(text), size, overlap):
                if SUSPICIOUS.search(chunk):
                    self.blocked.append(source)
                else:
                    new.append({"text": chunk, "source": source})
        if not new:
            return 0
        vectors = normalise(self.embed([c["text"] for c in new]))
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self.chunks += new
        return len(new)

    def copy(self):
        other = VectorIndex(self.embed)
        other.chunks, other.vectors, other.blocked = list(self.chunks), self.vectors, list(self.blocked)
        return other

    def search(self, query, top_k=4, source=None, min_score=0.0):
        if not self.chunks:
            return []
        q = normalise(self.embed([query]))
        if faiss is not None:
            flat = faiss.IndexFlatIP(self.vectors.shape[1])
            flat.add(self.vectors)
            scores, ids = flat.search(q, len(self.chunks))
            ranked = zip(ids[0], scores[0])
        else:
            scores = self.vectors @ q[0]
            ranked = ((i, scores[i]) for i in np.argsort(-scores))
        hits = []
        for i, score in ranked:
            chunk = self.chunks[int(i)]
            if score >= min_score and (source is None or chunk["source"] == source):
                hits.append({**chunk, "score": float(score)})
            if len(hits) == top_k:
                break
        return hits


def load_folder(folder):
    return [(p.name, extract_text(p.name, p.read_bytes()))
            for p in sorted(folder.iterdir()) if p.suffix.lower() in (".md", ".txt", ".pdf")]
