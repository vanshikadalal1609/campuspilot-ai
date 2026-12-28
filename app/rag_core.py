import re
from pathlib import Path
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from llama_cpp import Llama
from config import DOC_PATH, MODEL_PATH, DEFAULT_CHUNK_SIZE, CHUNK_OVERLAP, TOP_K, MIN_SIMILARITY


def load_pages(pdf_path=DOC_PATH):
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"Place a 40+ page public PDF at {pdf_path}")
    reader = PdfReader(str(pdf_path))
    if len(reader.pages) < 40:
        raise ValueError(f"Document has {len(reader.pages)} pages; requirement is at least 40.")
    return [{"page": i + 1, "text": (page.extract_text() or "").strip()} for i, page in enumerate(reader.pages)]


def make_chunks(pages, chunk_size=DEFAULT_CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    for item in pages:
        text = re.sub(r"\s+", " ", item["text"]).strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            piece = text[start:end].strip()
            if len(piece) > 40:
                chunks.append({"page": item["page"], "text": piece})
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    if not chunks:
        raise ValueError("No extractable text was found. The PDF may be scanned or image-only.")
    return chunks


class LocalRAG:
    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file missing: {MODEL_PATH}. Run app/download_model.py first.")
        self.pages = load_pages()
        self.chunks = make_chunks(self.pages, chunk_size=chunk_size)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50000)
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])
        self.llm = Llama(model_path=str(MODEL_PATH), n_ctx=4096, n_threads=4, verbose=False)

    def retrieve(self, question):
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        best = scores.argsort()[::-1][:TOP_K]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] >= MIN_SIMILARITY]

    def answer(self, question):
        hits = self.retrieve(question)
        if not hits:
            return {"answer": "I cannot find sufficient evidence for this in the supplied document, so I will not guess.", "sources": [], "abstained": True}
        context = "\n\n".join(f"[Page {item['page']}] {item['text']}" for item, _ in hits)
        prompt = ("You are a careful document QA assistant. Answer only from the context below. "
                  "When the context does not support an answer, say so. Do not use outside knowledge. "
                  "Cite page numbers for every factual claim.\n\n"
                  f"CONTEXT:\n{context}\n\nQUESTION: {question}\nANSWER:")
        out = self.llm(prompt, max_tokens=350, temperature=0.1, top_p=0.9, stop=["\nQUESTION:"])
        answer = out["choices"][0]["text"].strip()
        return {"answer": answer, "sources": [item for item, _ in hits], "abstained": not bool(answer)}
