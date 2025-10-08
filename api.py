from typing import List, Optional, Dict, Any
import re
import hashlib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


app = FastAPI(title="RAG Query Preprocessing API", version="0.1")


# --- Simple utilities for lightweight preprocessing ---
_STOPWORDS = {
	"the",
	"is",
	"at",
	"which",
	"on",
	"and",
	"a",
	"an",
	"of",
	"for",
	"to",
}


def normalize_text(text: str) -> str:
	text = text.strip()
	# collapse whitespace
	text = re.sub(r"\s+", " ", text)
	return text


def remove_punctuation(text: str) -> str:
	# keep basic alphanumerics and whitespace
	return re.sub(r"[^\w\s]", "", text)


def tokenize(text: str) -> List[str]:
	if not text:
		return []
	return text.split()


def remove_stopwords(tokens: List[str]) -> List[str]:
	return [t for t in tokens if t.lower() not in _STOPWORDS]


def chunk_text(words: List[str], max_words: int = 64) -> List[str]:
	if not words:
		return []
	chunks: List[str] = []
	for i in range(0, len(words), max_words):
		chunk = " ".join(words[i : i + max_words])
		chunks.append(chunk)
	return chunks


def fake_vector(text: str, dim: int = 8) -> List[float]:
	# deterministic pseudo-embedding using hash digest
	h = hashlib.sha256(text.encode("utf-8")).digest()
	vals: List[float] = []
	for i in range(dim):
		vals.append(float(h[i]) / 255.0)
	return vals


# --- Pydantic models ---
class PreprocessOptions(BaseModel):
	remove_punct: bool = Field(True, description="Whether to remove punctuation")
	remove_stopwords: bool = Field(True, description="Whether to remove stopwords")
	max_chunk_words: int = Field(64, description="Approx max words per chunk")
	generate_embedding: bool = Field(False, description="Whether to return an embedding")


class PreprocessRequest(BaseModel):
	query: str
	context: Optional[str] = None
	options: Optional[PreprocessOptions] = PreprocessOptions()


class Chunk(BaseModel):
	text: str
	words: int


class PreprocessResponse(BaseModel):
	original: str
	normalized: str
	tokens: List[str]
	tokens_no_stopwords: List[str]
	chunks: List[Chunk]
	embedding: Optional[List[float]] = None
	metadata: Dict[str, Any] = {}


# --- API endpoints ---
@app.get("/health")
def health() -> Dict[str, str]:
	return {"status": "ok"}


@app.post("/preprocess", response_model=PreprocessResponse)
def preprocess(req: PreprocessRequest):
	q = req.query
	if not q or not q.strip():
		raise HTTPException(status_code=400, detail="query must be a non-empty string")

	opts = req.options or PreprocessOptions()

	normalized = normalize_text(q)
	if opts.remove_punct:
		normalized = remove_punctuation(normalized)

	tokens = tokenize(normalized)
	tokens_no_stop = remove_stopwords(tokens) if opts.remove_stopwords else tokens

	chunks_text = chunk_text(tokens_no_stop, max_words=opts.max_chunk_words)
	chunks = [Chunk(text=c, words=len(c.split())) for c in chunks_text]

	emb = fake_vector(normalized) if opts.generate_embedding else None

	resp = PreprocessResponse(
		original=q,
		normalized=normalized,
		tokens=tokens,
		tokens_no_stopwords=tokens_no_stop,
		chunks=chunks,
		embedding=emb,
		metadata={"context_provided": bool(req.context)},
	)

	return resp


@app.post("/batch_preprocess", response_model=List[PreprocessResponse])
def batch_preprocess(requests: List[PreprocessRequest]):
	results: List[PreprocessResponse] = []
	for r in requests:
		try:
			results.append(preprocess(r))
		except HTTPException as e:
			# preserve error info per item
			results.append(
				PreprocessResponse(
					original=r.query,
					normalized="",
					tokens=[],
					tokens_no_stopwords=[],
					chunks=[],
					embedding=None,
					metadata={"error": e.detail},
				)
			)
	return results

