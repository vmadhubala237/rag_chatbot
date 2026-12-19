"""
ZAY-G - document question answering (RAG) with Streamlit and Groq.

Run:
    pip install -U streamlit groq pypdf python-docx requests python-dotenv
    pip install sentence-transformers      # optional: enables Semantic and Hybrid search
    pip install ddgs                       # optional: keyless fallback for image and website search
    streamlit run rag_app.py

Requires Streamlit 1.43 or newer (1.68 recommended). The plus button in the message box
attaches documents, the microphone records a spoken question (transcribed by Groq Whisper).

API keys live in a .env file next to this script (see .env.example). They are read on the
server only and never written into the page:
    GROQ_API_KEY                                       optional, or paste it in the app
    PEXELS_API_KEY / UNSPLASH_ACCESS_KEY / PIXABAY_API_KEY   image search (one is enough)
    TAVILY_API_KEY / BRAVE_API_KEY                           website search (one is enough)

Pipeline:
    upload -> extract text -> chunk with overlap -> index (BM25 + optional embeddings)
    question -> optional follow-up rewrite -> retrieve top passages -> grounded prompt
    -> streamed answer with numbered citations -> evidence panel with relevance bars

Media pipeline (added):
    question -> intent check (text, images, websites or both) -> parallel image and web search
    -> server-side validation of every image and link -> gallery and link cards in the chat
"""

from __future__ import annotations

import hashlib
import html
import importlib.util
import inspect
import io
import ipaddress
import json
import math
import os
import re
import socket
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass
from functools import partial
from urllib.parse import parse_qsl, quote, urlencode, urlparse, urlunparse

import numpy as np
import requests
import streamlit as st

try:  # load API keys from a .env file next to this script (or the working directory)
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    load_dotenv()
except Exception:  # python-dotenv missing or no .env: real environment variables still work
    pass

try:
    from groq import Groq
except ImportError:  # handled in main() with an actionable message
    Groq = None

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

APP_NAME = "ZAY-G"
WIDGET_TITLE = "ZAY-G Digital"
WIDGET_SUB = "Digital chatbot interface."
MODELS = {
    "GPT-OSS 120B (best quality)": "openai/gpt-oss-120b",
    "GPT-OSS 20B (fast)": "openai/gpt-oss-20b",
    "Llama 3.3 70B": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (fastest)": "llama-3.1-8b-instant",
}
REWRITE_MODEL = "llama-3.1-8b-instant"
WHISPER_MODEL = "whisper-large-v3-turbo"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HAS_DENSE = importlib.util.find_spec("sentence_transformers") is not None
_CI_PARAMS = inspect.signature(st.chat_input).parameters
HAS_ATTACH = "accept_file" in _CI_PARAMS
HAS_VOICE = "accept_audio" in _CI_PARAMS
SUPPORTED_TYPES = ["pdf", "docx", "txt", "md", "csv"]

STOPWORDS = set(
    "a an and are as at be by for from has have how i in is it its of on or that the "
    "this to was were what when where which who why will with you your do does did can "
    "about into than then there these those they them their we our not but if so".split()
)

SAMPLE_NAME = "sample_rag_overview.txt"
SAMPLE_TEXT = """Retrieval-augmented generation, usually shortened to RAG, is a technique that gives a language model access to external documents at the moment a question is asked. Instead of relying only on what the model memorised during training, the system first searches a knowledge base for passages related to the question and then places those passages in the prompt. The model is asked to answer using that material.

A RAG pipeline has two phases. In the indexing phase, documents are loaded, cleaned and split into chunks. Each chunk is stored in a searchable index. In the query phase, the user's question is used to retrieve the most relevant chunks, which are combined with the question into a prompt for the model. The quality of the final answer depends heavily on how well these two phases are tuned.

Chunk size is one of the most important settings. Small chunks are precise but may lose the surrounding context needed to understand a statement. Large chunks keep context but dilute the relevance signal and consume more of the model's context window. A common starting point is between five hundred and one thousand characters with a modest overlap between neighbouring chunks, so that sentences near a boundary are not cut off from their meaning.

Retrieval can be lexical, semantic or hybrid. Lexical methods such as BM25 score passages by the words they share with the question and are excellent for names, codes and exact terms. Semantic retrieval compares dense vector embeddings and finds passages that mean the same thing even when the wording differs. Hybrid retrieval combines both rankings, often using reciprocal rank fusion, and usually gives the most robust results.

Grounding is what separates a useful RAG system from a confident guesser. The prompt should instruct the model to answer only from the supplied passages, to cite the passage numbers it relied on, and to say clearly when the passages do not contain the answer. Showing the retrieved evidence next to the answer lets readers verify claims quickly and builds appropriate trust.

Common failure modes include retrieving irrelevant passages, splitting a key fact across two chunks, and follow-up questions that cannot be understood without the earlier conversation. A frequent remedy for the last problem is to rewrite each follow-up into a standalone question before searching. Evaluation should measure both retrieval quality and answer faithfulness, because a fluent answer can still be unsupported by the sources.
"""

SUGGESTIONS = [
    ("Summarize", "Summarize the main points of the documents"),
    ("Key terms", "List the key terms and their definitions"),
    ("Find a fact", "What are the most important facts and figures mentioned?"),
    ("Limitations", "What limitations or open issues are mentioned?"),
]

# --------------------------------------------------------------------------- #
# Document loading and chunking   (RAG engine, unchanged)
# --------------------------------------------------------------------------- #


@dataclass
class Chunk:
    cid: int
    source: str
    loc: str
    text: str


def load_document(name: str, data: bytes) -> list[tuple[str, str]]:
    """Return a list of (location label, text) sections for a file."""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support needs pypdf. Run: pip install pypdf") from exc
        reader = PdfReader(io.BytesIO(data))
        return [(f"page {i + 1}", page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext == "docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("DOCX support needs python-docx. Run: pip install python-docx") from exc
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [("", "\n".join(parts))]
    if ext in {"txt", "md", "csv"}:
        return [("", data.decode("utf-8", errors="replace"))]
    raise RuntimeError(f"Unsupported file type: .{ext}")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack sentences into chunks of about `size` characters with sentence-level overlap."""
    size = max(size, 100)
    overlap = min(max(overlap, 0), size // 2)
    chunks: list[str] = []
    current: list[str] = []
    length = 0

    def flush() -> None:
        nonlocal current, length
        if current:
            chunks.append(" ".join(current))
        current, length = [], 0

    for sentence in split_sentences(text):
        if len(sentence) > size:  # very long unbroken text: hard split
            flush()
            step = max(1, size - overlap)
            for i in range(0, len(sentence), step):
                chunks.append(sentence[i : i + size])
            continue
        if current and length + len(sentence) + 1 > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current, length = tail, tail_len
        current.append(sentence)
        length += len(sentence) + 1
    flush()
    return chunks


# --------------------------------------------------------------------------- #
# Retrieval: BM25, optional dense embeddings, reciprocal rank fusion
# --------------------------------------------------------------------------- #


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.lens = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.lens.mean()) if self.n else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, freq in Counter(doc).items():
                self.postings.setdefault(term, []).append((i, freq))

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        for term in set(query):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (self.n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, freq in posting:
                norm = freq + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avg or 1.0))
                out[i] += idf * freq * (self.k1 + 1) / norm
        return out


@st.cache_resource(show_spinner=False)
def load_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


class KnowledgeIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c.text) for c in chunks])
        self.emb: np.ndarray | None = None

    def ensure_embeddings(self) -> None:
        if self.emb is None and self.chunks:
            model = load_embedder()
            self.emb = np.asarray(
                model.encode([c.text for c in self.chunks], normalize_embeddings=True,
                             batch_size=64, show_progress_bar=False)
            )

    def search(self, query: str, k: int, mode: str) -> list[dict]:
        if not self.chunks:
            return []
        pool = min(len(self.chunks), max(k * 5, 30))
        lexical = self.bm25.scores(tokenize(query))
        lex_rank = [int(i) for i in np.argsort(-lexical)[:pool] if lexical[i] > 0]

        dense_rank: list[int] = []
        dense_scores = None
        if mode in {"Semantic", "Hybrid"}:
            self.ensure_embeddings()
            q = load_embedder().encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            dense_scores = self.emb @ q
            dense_rank = [int(i) for i in np.argsort(-dense_scores)[:pool] if dense_scores[i] > 0]

        if mode == "Keyword":
            ranked = [(i, float(lexical[i])) for i in lex_rank[:k]]
        elif mode == "Semantic":
            ranked = [(i, float(dense_scores[i])) for i in dense_rank[:k]]
        else:
            fused: dict[int, float] = {}
            for rank_list in (lex_rank, dense_rank):
                for pos, i in enumerate(rank_list):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + pos)
            ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]

        if not ranked:
            return []
        top = max(score for _, score in ranked) or 1.0
        return [{"chunk": self.chunks[i], "relevance": max(0.0, score / top)} for i, score in ranked]


def build_index(sources: list[tuple[str, bytes]], size: int, overlap: int, progress) -> tuple[KnowledgeIndex, list[dict], list[str]]:
    chunks: list[Chunk] = []
    summary: list[dict] = []
    errors: list[str] = []
    for n, (name, data) in enumerate(sources, start=1):
        try:
            sections = load_document(name, data)
            count = 0
            for loc, text in sections:
                for piece in chunk_text(text, size, overlap):
                    chunks.append(Chunk(len(chunks), name, loc, piece))
                    count += 1
            if count == 0:
                errors.append(f"{name}: no extractable text. Scanned PDFs need OCR first.")
            summary.append({"name": name, "passages": count, "kb": round(len(data) / 1024, 1)})
        except Exception as exc:  # report per file, keep indexing the others
            errors.append(f"{name}: {exc}")
        progress.progress(n / len(sources), text=f"Reading {name}")
    return KnowledgeIndex(chunks), summary, errors


# --------------------------------------------------------------------------- #
# Generation   (RAG engine, unchanged)
# --------------------------------------------------------------------------- #


def get_client(api_key: str):
    return Groq(api_key=api_key)


def get_api_key() -> str:
    env = os.environ.get("GROQ_API_KEY", "").strip()
    if env:
        return env
    try:
        secret = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if secret:
            return secret
    except Exception:
        pass
    return st.session_state.get("groq_key", "").strip()


def key_source() -> str:
    if os.environ.get("GROQ_API_KEY", "").strip():
        return "environment"
    try:
        if str(st.secrets.get("GROQ_API_KEY", "")).strip():
            return "secrets"
    except Exception:
        pass
    return "session" if st.session_state.get("groq_key") else ""


def condense_question(client, question: str, history: list[dict]) -> str:
    """Rewrite a follow-up into a standalone search query using recent history."""
    if not history:
        return question
    transcript = "\n".join(f"{m['role'].capitalize()}: {m['content'][:500]}" for m in history[-4:])
    prompt = (
        "Rewrite the final user question as a standalone search query that makes sense without "
        "the conversation. Keep names and key terms. Output only the query on one line.\n\n"
        f"Conversation:\n{transcript}\n\nFinal question: {question}\n\nStandalone query:"
    )
    try:
        resp = client.chat.completions.create(
            model=REWRITE_MODEL, temperature=0, max_tokens=80,
            messages=[{"role": "user", "content": prompt}],
        )
        rewritten = (resp.choices[0].message.content or "").strip().splitlines()[0].strip(' "')
        return rewritten or question
    except Exception:
        return question


def build_messages(question: str, hits: list[dict], history: list[dict], strict: bool) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] Source: {h['chunk'].source}" + (f", {h['chunk'].loc}" if h["chunk"].loc else "")
        + f"\n{h['chunk'].text}"
        for i, h in enumerate(hits, start=1)
    )
    rules = [
        "You answer questions about the user's documents using the numbered context passages provided.",
        "Cite the passages you rely on with their numbers in square brackets, for example [1] or [2][3].",
        "Place each citation directly after the claim it supports.",
        "Be clear and well organised. Use short paragraphs or bullet points when it helps.",
    ]
    if strict:
        rules.append(
            "Use only the context passages. If they do not contain the answer, say so plainly and "
            "state what information is missing. Do not guess."
        )
    else:
        rules.append(
            "Prefer the context passages. If you add general knowledge, say that it does not come "
            "from the documents."
        )
    system = {"role": "system", "content": " ".join(rules)}
    user = {"role": "user", "content": f"Context passages:\n\n{context}\n\nQuestion: {question}"}
    return [system, *history, user]


def stream_answer(client, model: str, messages: list[dict], temperature: float, max_tokens: int):
    kwargs = dict(model=model, messages=messages, temperature=temperature,
                  max_tokens=max_tokens, stream=True)
    if model.startswith("openai/gpt-oss"):
        kwargs["extra_body"] = {"reasoning_effort": "low"}
    for chunk in client.chat.completions.create(**kwargs):
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def transcribe(client, audio) -> str:
    """Turn a microphone recording into text with Groq Whisper."""
    resp = client.audio.transcriptions.create(
        file=("question.wav", audio.getvalue()), model=WHISPER_MODEL, response_format="text"
    )
    text = resp if isinstance(resp, str) else getattr(resp, "text", "")
    return (text or "").strip()


def friendly_error(exc: Exception) -> str:
    text = str(exc).lower()
    if "401" in text or "invalid_api_key" in text or "authentication" in text or "invalid api key" in text:
        return "Groq rejected this API key. Check it and try again."
    if "429" in text or "rate" in text:
        return "The rate limit was reached. Wait a moment, or choose a faster model."
    if "connection" in text or "timeout" in text:
        return "Could not reach Groq. Check your internet connection and try again."
    return f"The request failed: {exc}"


# --------------------------------------------------------------------------- #
# Media: image search, website search, intent detection   (added)
# --------------------------------------------------------------------------- #

HTTP_TIMEOUT = 8          # seconds for a search API call
CHECK_TIMEOUT = 5         # seconds for each image or link check
IMAGE_COUNT = 6
LINK_COUNT = 5
BROWSER_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0 Safari/537.36 ZAY-G/1.0")
NEEDS_DOCS_NOTICE = "Add a document first, using the plus button or Library, then ask your question."
NO_MEDIA = {"text": True, "images": False, "links": False, "image_query": "", "web_query": ""}
IMAGE_SETUP_HINT = ("Image search is not set up. Add PEXELS_API_KEY, UNSPLASH_ACCESS_KEY or "
                    "PIXABAY_API_KEY to your .env file and restart the app.")
WEB_SETUP_HINT = ("Website search is not set up. Add TAVILY_API_KEY or BRAVE_API_KEY to your "
                  ".env file and restart the app.")


class SearchError(Exception):
    """A search provider failed. The message is safe to show to the user."""


class NeedsDocuments(Exception):
    """A plain text question arrived while no documents are indexed."""


def env_key(*names: str) -> str:
    """Read an API key from the environment (.env is loaded into it) or Streamlit secrets."""
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    try:
        for name in names:
            value = str(st.secrets.get(name, "")).strip()
            if value:
                return value
    except Exception:
        pass
    return ""


def clean_text(text: str, limit: int = 0) -> str:
    out = html.unescape(re.sub(r"<[^>]+>", "", text or ""))
    out = re.sub(r"\s+", " ", out).strip()
    if limit and len(out) > limit:
        out = out[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
    return out


def safe_url(url: str | None) -> str:
    """Return the URL only if it is a plain http(s) address."""
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme in {"http", "https"} and parsed.netloc and len(url) < 2000:
        return url
    return ""


def bare_host(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host[4:] if host.startswith("www.") else host


def with_utm(url: str | None) -> str:
    """Unsplash asks for referral parameters on links back to their site."""
    if not url:
        return ""
    parts = urlparse(url)
    query = dict(parse_qsl(parts.query))
    query.update(utm_source="zay-g", utm_medium="referral")
    return urlunparse(parts._replace(query=urlencode(query)))


def is_public_url(url: str) -> bool:
    """Reject non-http addresses and hosts that resolve to private or local networks."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except OSError:
        return True  # cannot resolve here (for example behind a proxy); the HTTP check decides
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


# ---- providers --------------------------------------------------------------


def _request_json(method: str, url: str, provider: str, headers: dict | None = None, **kwargs):
    try:
        resp = requests.request(method, url, timeout=HTTP_TIMEOUT,
                                headers={"User-Agent": BROWSER_UA, **(headers or {})}, **kwargs)
    except requests.exceptions.Timeout as exc:
        raise SearchError(f"{provider} did not respond in time") from exc
    except requests.exceptions.RequestException as exc:
        raise SearchError(f"could not reach {provider}") from exc
    if resp.status_code in (401, 403):
        raise SearchError(f"{provider} rejected its API key")
    if resp.status_code == 429:
        raise SearchError(f"the {provider} rate limit was reached")
    if resp.status_code >= 400:
        raise SearchError(f"{provider} returned an error ({resp.status_code})")
    try:
        return resp.json()
    except ValueError as exc:
        raise SearchError(f"{provider} returned an unreadable response") from exc


def _images_pexels(query: str, n: int, key: str) -> list[dict]:
    data = _request_json("GET", "https://api.pexels.com/v1/search", "Pexels", headers={"Authorization": key},
                         params={"query": query, "per_page": min(n, 40)})
    out = []
    for p in data.get("photos") or []:
        src = p.get("src") or {}
        who = clean_text(p.get("photographer") or "")
        out.append({"thumb": src.get("medium") or src.get("large"), "full": src.get("large2x") or src.get("large"),
                    "page": p.get("url"), "caption": clean_text(p.get("alt") or "", 120),
                    "credit": f"Photo by {who} on Pexels" if who else "Pexels", "credit_url": p.get("photographer_url"),
                    "provider": "Pexels"})
    return out


def _images_unsplash(query: str, n: int, key: str) -> list[dict]:
    data = _request_json("GET", "https://api.unsplash.com/search/photos", "Unsplash",
                         headers={"Authorization": f"Client-ID {key}", "Accept-Version": "v1"},
                         params={"query": query, "per_page": min(n, 30), "content_filter": "high"})
    out = []
    for p in data.get("results") or []:
        urls, user = p.get("urls") or {}, p.get("user") or {}
        who = clean_text(user.get("name") or "")
        out.append({"thumb": urls.get("small"), "full": urls.get("regular"),
                    "page": with_utm((p.get("links") or {}).get("html")),
                    "caption": clean_text(p.get("alt_description") or p.get("description") or "", 120),
                    "credit": f"Photo by {who} on Unsplash" if who else "Unsplash",
                    "credit_url": with_utm((user.get("links") or {}).get("html")), "provider": "Unsplash"})
    return out


def _images_pixabay(query: str, n: int, key: str) -> list[dict]:
    data = _request_json("GET", "https://pixabay.com/api/", "Pixabay",
                         params={"key": key, "q": query[:100], "image_type": "photo", "safesearch": "true",
                                 "per_page": max(3, min(n, 50))})
    out = []
    for h in data.get("hits") or []:
        who = clean_text(h.get("user") or "")
        tags = ", ".join(t.strip() for t in (h.get("tags") or "").split(",")[:3] if t.strip())
        out.append({"thumb": h.get("webformatURL"), "full": h.get("largeImageURL") or h.get("webformatURL"),
                    "page": h.get("pageURL"), "caption": clean_text(tags.capitalize(), 120),
                    "credit": f"Image by {who} on Pixabay" if who else "Pixabay",
                    "credit_url": f"https://pixabay.com/users/{who}-{h.get('user_id')}/" if who and h.get("user_id") else "",
                    "provider": "Pixabay"})
    return out


def _ddgs_class():
    for module in ("ddgs", "duckduckgo_search"):
        try:
            return importlib.import_module(module).DDGS
        except Exception:
            continue
    return None


def _images_ddg(query: str, n: int, key: str = "") -> list[dict]:
    DDGS = _ddgs_class()
    if DDGS is None:
        raise SearchError("DuckDuckGo search is not installed")
    try:
        rows = list(DDGS().images(query, max_results=n, safesearch="moderate"))
    except Exception as exc:
        raise SearchError("DuckDuckGo image search failed") from exc
    out = []
    for r in rows:
        host = bare_host(r.get("url") or "")
        out.append({"thumb": r.get("thumbnail") or r.get("image"), "full": r.get("image"), "page": r.get("url"),
                    "caption": clean_text(r.get("title") or "", 120), "credit": f"Source: {host}" if host else "",
                    "credit_url": r.get("url"), "provider": "DuckDuckGo"})
    return out


def _web_tavily(query: str, n: int, key: str) -> list[dict]:
    data = _request_json("POST", "https://api.tavily.com/search", "Tavily", headers={"Authorization": f"Bearer {key}"},
                         json={"query": query, "max_results": min(n, 20), "search_depth": "basic"})
    return [{"title": r.get("title"), "url": r.get("url"), "snippet": r.get("content")} for r in data.get("results") or []]


def _web_brave(query: str, n: int, key: str) -> list[dict]:
    data = _request_json("GET", "https://api.search.brave.com/res/v1/web/search", "Brave Search",
                         headers={"X-Subscription-Token": key, "Accept": "application/json"},
                         params={"q": query, "count": min(n, 20), "safesearch": "moderate"})
    rows = (data.get("web") or {}).get("results") or []
    return [{"title": r.get("title"), "url": r.get("url"), "snippet": r.get("description")} for r in rows]


def _web_ddg(query: str, n: int, key: str = "") -> list[dict]:
    DDGS = _ddgs_class()
    if DDGS is None:
        raise SearchError("DuckDuckGo search is not installed")
    try:
        rows = list(DDGS().text(query, max_results=n))
    except Exception as exc:
        raise SearchError("DuckDuckGo web search failed") from exc
    return [{"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body")} for r in rows]


IMAGE_PROVIDERS = [("Pexels", ("PEXELS_API_KEY",), _images_pexels),
                   ("Unsplash", ("UNSPLASH_ACCESS_KEY",), _images_unsplash),
                   ("Pixabay", ("PIXABAY_API_KEY",), _images_pixabay)]
WEB_PROVIDERS = [("Tavily", ("TAVILY_API_KEY",), _web_tavily),
                 ("Brave Search", ("BRAVE_API_KEY", "BRAVE_SEARCH_API_KEY"), _web_brave)]


def active_providers(kind: str) -> list[tuple[str, callable]]:
    """Providers that have a key, in priority order, then the keyless fallback if installed."""
    table = IMAGE_PROVIDERS if kind == "image" else WEB_PROVIDERS
    found = []
    for name, env_names, fn in table:
        key = env_key(*env_names)
        if key:
            found.append((name, partial(fn, key=key)))
    if _ddgs_class() is not None:
        found.append(("DuckDuckGo", _images_ddg if kind == "image" else _web_ddg))
    return found


# ---- validation -------------------------------------------------------------


def check_image(url: str) -> bool:
    """True only if the URL really serves an image."""
    if not is_public_url(url):
        return False
    try:
        with requests.get(url, headers={"User-Agent": BROWSER_UA, "Accept": "image/*"}, timeout=CHECK_TIMEOUT,
                          stream=True, allow_redirects=True) as resp:
            if resp.status_code != 200:
                return False
            if not resp.headers.get("content-type", "").lower().startswith("image/"):
                return False
            return bool(next(resp.iter_content(1024), b""))
    except requests.exceptions.RequestException:
        return False


def _is_dns_failure(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(s in text for s in ("name or service not known", "nodename nor servname", "getaddrinfo failed",
                                   "nameresolutionerror", "temporary failure in name resolution",
                                   "no address associated"))


def link_is_alive(url: str) -> bool:
    """False only for addresses that are provably dead: unknown domain, or 404 or 410 on HEAD and GET.

    Sites that block scripts (403, 429, resets, timeouts) are kept, because they usually open fine in a browser.
    """
    if not is_public_url(url):
        return False
    headers = {"User-Agent": BROWSER_UA, "Accept": "text/html,*/*"}
    for use_get in (False, True):
        try:
            if use_get:
                with requests.get(url, headers=headers, timeout=CHECK_TIMEOUT, stream=True, allow_redirects=True) as resp:
                    code = resp.status_code
            else:
                code = requests.head(url, headers=headers, timeout=CHECK_TIMEOUT, allow_redirects=True).status_code
        except requests.exceptions.Timeout:
            return True
        except requests.exceptions.RequestException as exc:
            return not _is_dns_failure(exc)
        if code not in (404, 410):
            return True
    return False


def run_checks(items: list[dict], key: str, check, keep_unfinished: bool = False, budget: float = CHECK_TIMEOUT + 4) -> list[dict]:
    """Run check(item[key]) for every item in parallel and keep the ones that pass, in order."""
    if not items:
        return []
    verdict = [keep_unfinished] * len(items)
    pool = ThreadPoolExecutor(max_workers=min(8, len(items)))
    futures = {pool.submit(check, it[key]): i for i, it in enumerate(items)}
    try:
        for fut in as_completed(futures, timeout=budget):
            try:
                verdict[futures[fut]] = bool(fut.result())
            except Exception:
                verdict[futures[fut]] = False
    except FuturesTimeout:
        pass
    pool.shutdown(wait=False, cancel_futures=True)
    return [it for it, ok in zip(items, verdict) if ok]


def _dedupe(items: list[dict], key: str) -> list[dict]:
    seen, out = set(), []
    for it in items:
        value = it.get(key)
        if value and value not in seen:
            seen.add(value)
            out.append(it)
    return out


def find_images(query: str, count: int, providers: list) -> dict:
    """Search, then keep only images that load. Returns {"items": [...], "notes": [...]}."""
    if not providers:
        return {"items": [], "notes": [IMAGE_SETUP_HINT]}
    items, errors = [], []
    for _, fn in providers:
        try:
            raw = fn(query, min(max(count * 2, 8), 20))
        except SearchError as exc:
            errors.append(str(exc))
            continue
        cands = []
        for r in raw:
            thumb = safe_url(r.get("thumb"))
            if not thumb:
                continue
            full = safe_url(r.get("full"))
            cands.append({"thumb": thumb, "full": full, "page": safe_url(r.get("page")) or full or thumb,
                          "caption": r.get("caption") or "", "credit": r.get("credit") or "",
                          "credit_url": safe_url(r.get("credit_url")), "provider": r.get("provider") or ""})
        items = _dedupe(items + run_checks(_dedupe(cands, "thumb"), "thumb", check_image), "thumb")
        if len(items) >= min(count, 3):
            break
    notes = []
    if not items:
        notes.append(f"Image search failed: {errors[0]}." if errors else f'No images were found for "{query}".')
    return {"items": items[:count], "notes": notes}


def find_links(query: str, count: int, providers: list) -> dict:
    """Search, then drop dead links. Returns {"items": [...], "notes": [...]}."""
    if not providers:
        return {"items": [], "notes": [WEB_SETUP_HINT]}
    items, errors = [], []
    for name, fn in providers:
        try:
            raw = fn(query, min(max(count * 2, 8), 15))
        except SearchError as exc:
            errors.append(str(exc))
            continue
        cands = []
        for r in raw:
            url, title = safe_url(r.get("url")), clean_text(r.get("title") or "", 110)
            if url and title:
                cands.append({"title": title, "url": url, "snippet": clean_text(r.get("snippet") or "", 220),
                              "domain": bare_host(url), "provider": name})
        items = _dedupe(items + run_checks(_dedupe(cands, "url"), "url", link_is_alive, keep_unfinished=True), "url")
        if len(items) >= min(count, 3):
            break
    per_host, final = Counter(), []
    for it in items:  # at most two results from one site, so the list stays varied
        if per_host[it["domain"]] < 2:
            per_host[it["domain"]] += 1
            final.append(it)
    notes = []
    if not final:
        notes.append(f"Website search failed: {errors[0]}." if errors else f'No websites were found for "{query}".')
    return {"items": final[:count], "notes": notes}


def run_media_search(plan: dict, img_n: int, link_n: int) -> dict:
    """Image and website searches run at the same time. Provider keys are read here, on the main thread."""
    img_providers = active_providers("image") if plan["images"] else []
    web_providers = active_providers("web") if plan["links"] else []
    jobs, out = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        if plan["images"]:
            jobs["images"] = pool.submit(find_images, plan["image_query"], img_n, img_providers)
        if plan["links"]:
            jobs["links"] = pool.submit(find_links, plan["web_query"], link_n, web_providers)
        for name, fut in jobs.items():
            try:
                out[name] = fut.result()
            except Exception:
                out[name] = {"items": [], "notes": ["The search service is unavailable right now. Try again in a moment."]}
    return out


# ---- intent detection -------------------------------------------------------

VISUAL_RE = re.compile(
    r"\b(images?|imgs?|pictures?|pics?|photos?|photographs?|photography|wallpapers?|illustrations?|"
    r"galler(?:y|ies)|visuals?|screenshots?|infographics?)\b|\blooks? like\b", re.I)
SHOW_RE = re.compile(r"\b(show|display|let me see|i want to see|i'd like to see|can i see)\b", re.I)
LINKS_RE = re.compile(
    r"\b(websites?|web ?sites?|web ?pages?|links?|urls?|resources?|tutorials?|tools?|sites?|courses?|docs|"
    r"documentation|references?|blogs?|articles?|platforms?|apps?|youtube|github|read more|recommend(?:ed|ations?)?|"
    r"where (?:can|do|to) (?:i )?(?:learn|find|read|get|download|practice))\b", re.I)
EXPLAIN_RE = re.compile(
    r"\b(ideas?|explain|explanation|why|how|what is|what are|summari[sz]e|compare|difference|steps|guide|"
    r"overview|describe|tell me|suggest|examples?|list)\b", re.I)
FILLER_RE = re.compile(
    r"\b(please|show|me|us|give|find|get|display|i|want|to|see|would|like|can|you|could|some|a|an|the|of|"
    r"pictures?|images?|photos?|pics?|photographs?|wallpapers?|illustrations?|with|and|resources?|links?|websites?)\b", re.I)
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
IMAGE_NOUNS = r"(?:images?|pictures?|photos?|pics?)"
LINK_NOUNS = r"(?:websites?|sites?|links?|resources?|tutorials?|tools?|courses?)"


def might_need_media(text: str) -> bool:
    """Cheap pre-check. Plain document questions never reach the intent model."""
    return bool(VISUAL_RE.search(text) or SHOW_RE.search(text) or LINKS_RE.search(text))


def clean_query(text: str) -> str:
    out = re.sub(r"[^\w\s'-]", " ", FILLER_RE.sub(" ", text))
    out = re.sub(r"\s+", " ", out).strip()
    return out if len(out) > 1 else re.sub(r"\s+", " ", text).strip()[:100]


def requested_count(question: str, nouns: str, default: int, maximum: int) -> int:
    words = "|".join(NUMBER_WORDS)
    m = re.search(rf"\b(\d{{1,2}}|{words})\s+(?:[\w-]+\s+){{0,2}}?{nouns}\b", question, re.I)
    if not m:
        return default
    raw = m.group(1).lower()
    return max(1, min(maximum, NUMBER_WORDS.get(raw) or int(raw)))


def heuristic_plan(question: str, has_index: bool) -> dict:
    """Keyword-based fallback used when the intent model is unavailable."""
    links = bool(LINKS_RE.search(question))
    bare_show = bool(SHOW_RE.search(question)) and not has_index and not links
    images = bool(VISUAL_RE.search(question)) or bare_show
    if not (images or links):
        return dict(NO_MEDIA)
    return {"text": bool(EXPLAIN_RE.search(question)), "images": images, "links": links,
            "image_query": clean_query(question) if images else "",
            "web_query": question.strip()[:140] if links else ""}


PLANNER_PROMPT = (
    "You route messages for a chat assistant. Decide what the user's latest message needs and reply with one "
    "JSON object only.\n"
    '{"text": bool, "images": bool, "links": bool, "image_query": string, "web_query": string}\n'
    "- images: true only if the user wants to see pictures or photos, for example 'show me a dog', 'cat images', "
    "'pictures of nature', 'show me a Golden Retriever'.\n"
    "- links: true only if the user wants websites, tutorials, tools, courses, documentation or other resources "
    "to visit, for example 'best Python learning websites'.\n"
    "- text: true if a written answer, explanation or list of ideas is also wanted. false if the user only wants "
    "pictures and/or links.\n"
    "- image_query: 2 to 6 words to search for pictures. Empty if images is false.\n"
    "- web_query: a concise web search query. Empty if links is false.\n"
    "- Use the conversation to resolve words like 'it' or 'more', so each query stands alone.\n"
    "- A normal question, or a question about the user's own uploaded documents, has images false and links false.\n"
    "Examples:\n"
    'Show me a Golden Retriever -> {"text": false, "images": true, "links": false, "image_query": "golden retriever", "web_query": ""}\n'
    'Best Python learning websites -> {"text": false, "images": false, "links": true, "image_query": "", "web_query": "best websites to learn Python"}\n'
    'Show me AI project ideas with images and resources -> {"text": true, "images": true, "links": true, "image_query": "AI project", "web_query": "AI project ideas for beginners"}\n'
    'What is retrieval augmented generation? -> {"text": true, "images": false, "links": false, "image_query": "", "web_query": ""}'
)


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


def _llm_plan(client, question: str, history: list[dict], has_index: bool) -> dict | None:
    transcript = "\n".join(f"{m['role'].capitalize()}: {m['content'][:300]}" for m in history[-4:]) or "(none)"
    user = (f"Documents indexed: {'yes' if has_index else 'no'}\n\nConversation so far:\n{transcript}\n\n"
            f"Latest message: {question}\n\nJSON:")
    resp = client.chat.completions.create(
        model=REWRITE_MODEL, temperature=0, max_tokens=160, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": PLANNER_PROMPT}, {"role": "user", "content": user}],
    )
    raw = resp.choices[0].message.content or ""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    data = json.loads(match.group(0))
    return {"text": _as_bool(data.get("text", True)), "images": _as_bool(data.get("images")),
            "links": _as_bool(data.get("links")), "image_query": clean_text(str(data.get("image_query") or ""), 120),
            "web_query": clean_text(str(data.get("web_query") or ""), 140)}


def plan_request(client, question: str, history: list[dict], has_index: bool) -> dict:
    """Decide whether the message needs text, images, websites or a mix."""
    if not might_need_media(question):
        return dict(NO_MEDIA)
    try:
        plan = _llm_plan(client, question, history, has_index)
    except Exception:
        plan = None
    if plan is None or (not has_index and not plan["images"] and not plan["links"]):
        plan = heuristic_plan(question, has_index)  # no documents means a text-only reading cannot be answered anyway
    if plan["images"] and not plan["image_query"]:
        plan["image_query"] = clean_query(question)
    if plan["links"] and not plan["web_query"]:
        plan["web_query"] = question.strip()[:140]
    if not plan["images"] and not plan["links"]:
        plan["text"] = True
    return plan


# ---- answering --------------------------------------------------------------

MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
BARE_URL_RE = re.compile(r"https?://[^\s<>)\]]+")


def strip_unverified_urls(text: str, allowed: set[str]) -> str:
    """The model never gets to publish a link: only URLs that came from a verified search result stay."""
    text = MD_LINK_RE.sub(lambda m: m.group(0) if m.group(2) in allowed else m.group(1), text)
    return BARE_URL_RE.sub(lambda m: m.group(0) if m.group(0) in allowed else "", text)


def build_media_messages(question: str, images: list[dict], links: list[dict], history: list[dict]) -> list[dict]:
    shown = []
    if images:
        shown.append("a gallery of images")
    if links:
        shown.append("a list of website cards")
    rules = (
        "You are the assistant inside a chat app. The app itself displays "
        + (" and ".join(shown) or "nothing extra")
        + " directly below your reply. Write a clear, helpful answer to the user's request in short paragraphs or "
        "bullet points. Do not write URLs, markdown links or citation numbers, and do not describe particular "
        "pictures you cannot see. You may say 'the images below' or 'the websites below' when they are shown. "
        "Do not invent facts about websites; treat the notes as background only."
    )
    notes = "\n".join(f"- {l['title']} ({l['domain']}): {l['snippet']}" for l in links[:6] if l.get("snippet"))
    user = question + (f"\n\nBackground from web search (do not quote URLs):\n{notes}" if notes else "")
    return [{"role": "system", "content": rules}, *history, {"role": "user", "content": user}]


def lead_in(images: list[dict], links: list[dict], plan: dict, topic: str) -> str:
    bits = []
    if images:
        bits.append(f"{len(images)} image{'s' if len(images) != 1 else ''}")
    if links:
        bits.append(f"{len(links)} website{'s' if len(links) != 1 else ''}")
    if bits:
        return f'Showing {" and ".join(bits)} for "{topic}".'
    what = "images" if plan["images"] and not plan["links"] else "websites" if plan["links"] and not plan["images"] else "images or websites"
    return f'I could not find {what} for "{topic}".'


def media_answer(client, question: str, plan: dict, history: list[dict], model: str) -> dict:
    """Search, validate, optionally write an explanation, and render. Returns the message to store."""
    c = cfg()
    want_img, want_links = plan["images"], plan["links"]
    img_n = requested_count(question, IMAGE_NOUNS, IMAGE_COUNT, 12)
    link_n = requested_count(question, LINK_NOUNS, LINK_COUNT, 10)
    what = "images" if want_img and not want_links else "websites" if want_links and not want_img else "images and websites"
    topic = (plan["image_query"] if want_img else plan["web_query"]) or question.strip()[:60]

    t0 = time.perf_counter()
    with st.status(f"Searching for {what}", expanded=False) as status:
        found = run_media_search(plan, img_n, link_n)
        images = found.get("images", {}).get("items", [])
        links = found.get("links", {}).get("items", [])
        bits = []
        if want_img:
            bits.append(f"{len(images)} image{'s' if len(images) != 1 else ''}")
        if want_links:
            bits.append(f"{len(links)} website{'s' if len(links) != 1 else ''}")
        status.update(label="Found " + " and ".join(bits), state="complete")
    search_s = time.perf_counter() - t0
    notes = [n for key in ("images", "links") for n in found.get(key, {}).get("notes", [])]

    slot = st.empty()
    text, gen_s = "", None
    if plan["text"]:
        allowed = {l["url"] for l in links}
        t1 = time.perf_counter()
        try:
            for piece in stream_answer(client, model, build_media_messages(question, images, links, history),
                                       c["temperature"], c["max_tokens"]):
                text += piece
                slot.markdown(render_answer(strip_unverified_urls(text, allowed), 0) + " ▍", unsafe_allow_html=True)
            text = strip_unverified_urls(text, allowed).strip()
            gen_s = time.perf_counter() - t1
        except Exception as exc:  # keep the pictures and links even if the written part fails
            notes.append(friendly_error(exc))
            text = ""
    if not text:
        text = lead_in(images, links, plan, topic)
        if not images and not links:  # the lead-in already says nothing was found
            notes = [n for n in notes if not n.startswith("No ")]
    slot.markdown(render_answer(text, 0), unsafe_allow_html=True)

    meta = {"search_s": search_s, "gen_s": gen_s, "model": model if gen_s is not None else REWRITE_MODEL,
            "query": topic, "rewritten": False}
    msg = {"role": "assistant", "content": text, "sources": [], "query": topic, "meta": meta,
           "images": images, "links": links, "media_notes": notes}
    show_supporting(msg)
    return msg


# ---- rendering --------------------------------------------------------------


def _attr(value: str) -> str:
    return html.escape(value or "", quote=True)


def gallery_html(images: list[dict]) -> str:
    figures = []
    for im in images:
        cap = html.escape(im.get("caption") or "Image")
        href = _attr(im.get("page") or im.get("full") or im["thumb"])
        credit = ""
        if im.get("credit"):
            label = html.escape(im["credit"])
            if im.get("credit_url"):
                credit = f'<a class="g-src" href="{_attr(im["credit_url"])}" target="_blank" rel="noopener noreferrer">{label}</a>'
            else:
                credit = f'<span class="g-src">{label}</span>'
        figures.append(
            f'<figure class="g-item"><a class="g-img" href="{href}" target="_blank" rel="noopener noreferrer" '
            f'aria-label="Open {cap} in a new tab"><img src="{_attr(im["thumb"])}" alt="{cap}" loading="lazy" '
            f'decoding="async" referrerpolicy="no-referrer"></a>'
            f'<figcaption><span class="g-cap">{cap}</span>{credit}</figcaption></figure>'
        )
    return f'<div class="media-block"><div class="media-h">Images</div><div class="gallery">{"".join(figures)}</div></div>'


def display_url(url: str) -> str:
    p = urlparse(url)
    shown = bare_host(url) + (p.path.rstrip("/") if p.path not in ("", "/") else "")
    return shown if len(shown) <= 60 else shown[:57] + "..."


def links_html(links: list[dict]) -> str:
    cards = []
    for l in links:
        desc = f'<span class="lc-desc">{html.escape(l["snippet"])}</span>' if l.get("snippet") else ""
        badge = html.escape((l.get("domain") or "W")[:1].upper())
        cards.append(
            f'<a class="lc" href="{_attr(l["url"])}" target="_blank" rel="noopener noreferrer">'
            f'<span class="lc-badge" aria-hidden="true">{badge}</span><span class="lc-body">'
            f'<span class="lc-title">{html.escape(l["title"])}</span>{desc}'
            f'<span class="lc-url">{html.escape(display_url(l["url"]))}</span></span></a>'
        )
    return f'<div class="media-block"><div class="media-h">Websites</div>{"".join(cards)}</div>'


def render_media(msg: dict) -> None:
    parts = []
    if msg.get("images"):
        parts.append(gallery_html(msg["images"]))
    if msg.get("links"):
        parts.append(links_html(msg["links"]))
    for note in msg.get("media_notes", []):
        parts.append(f'<div class="media-note">{html.escape(note)}</div>')
    if parts:
        st.markdown("".join(parts), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #

CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def render_answer(text: str, n_sources: int) -> str:
    """Escape raw HTML from the model, then turn [n] markers into citation chips."""
    safe = text.replace("<", "&lt;")

    def chip(match: re.Match) -> str:
        nums = [int(x) for x in re.findall(r"\d+", match.group(1))]
        if not nums or any(n < 1 or n > n_sources for n in nums):
            return match.group(0)
        return "".join(f'<span class="cite" title="Passage {n}">{n}</span>' for n in nums)

    return CITE_RE.sub(chip, safe)


def highlight(text: str, terms: list[str]) -> str:
    safe = html.escape(text)
    terms = [t for t in terms if len(t) > 2 and t not in {"amp", "quot", "lt", "gt"}]
    if not terms:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(set(terms), key=len, reverse=True)) + r")\b", re.I)
    return pattern.sub(r"<mark>\1</mark>", safe)


def evidence_html(sources: list[dict], query: str) -> str:
    terms = tokenize(query)
    cards = []
    for i, s in enumerate(sources, start=1):
        pct = int(round(s["relevance"] * 100))
        loc = f'<span class="ev-loc">{html.escape(s["loc"])}</span>' if s["loc"] else ""
        text = s["text"] if len(s["text"]) <= 700 else s["text"][:700].rsplit(" ", 1)[0] + " ..."
        cards.append(
            f'<div class="ev"><div class="ev-head"><span class="ev-n">{i}</span>'
            f'<span class="ev-src">{html.escape(s["source"])}</span>{loc}'
            f'<span class="ev-bar" aria-hidden="true"><span style="width:{pct}%"></span></span>'
            f'<span class="ev-pct">{pct}% of top match</span></div>'
            f'<div class="ev-text">{highlight(text, terms)}</div></div>'
        )
    return "".join(cards)


def render_message(msg: dict) -> None:
    role = msg["role"]
    with st.chat_message(role):
        if role == "user":
            st.markdown(html.escape(msg["content"]).replace("\n", "  \n"))
            return
        st.markdown(render_answer(msg["content"], len(msg.get("sources", []))), unsafe_allow_html=True)
        show_supporting(msg)


def show_supporting(msg: dict) -> None:
    render_media(msg)
    sources = msg.get("sources", [])
    if sources:
        with st.expander(f"Evidence ({len(sources)} passages)"):
            st.markdown(evidence_html(sources, msg.get("query", "")), unsafe_allow_html=True)
    meta = msg.get("meta")
    if meta:
        parts = [f"Search {meta['search_s']:.2f} s"]
        if meta.get("gen_s") is not None:
            parts.append(f"answer {meta['gen_s']:.1f} s")
        parts.append(f"model {meta['model']}")
        line = ", ".join(parts) + "."
        if meta.get("rewritten"):
            line += f" Searched for: {html.escape(meta['query'])}"
        st.markdown(f'<div class="meta">{line}</div>', unsafe_allow_html=True)


def export_markdown(conversations: list[dict]) -> str:
    lines = [f"# {APP_NAME} conversation export", ""]
    for conv in conversations:
        if len(conversations) > 1:
            lines += [f"# {conv['title']}", ""]
        for m in conv["messages"]:
            if m["role"] == "user":
                lines += ["## Question", m["content"], ""]
            else:
                lines += ["### Answer", m["content"], ""]
                for i, s in enumerate(m.get("sources", []), start=1):
                    loc = f", {s['loc']}" if s["loc"] else ""
                    lines.append(f"- [{i}] {s['source']}{loc}")
                for im in m.get("images", []):
                    lines.append(f"- Image: {im.get('caption') or 'Image'} ({im.get('credit') or im.get('provider') or 'source'}): {im.get('page') or im['thumb']}")
                for lk in m.get("links", []):
                    lines.append(f"- [{lk['title']}]({lk['url']}) {lk.get('snippet', '')}".rstrip())
                lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Artwork: logo, mascot and interface icons (all inline SVG, no external files)
# --------------------------------------------------------------------------- #


def logo_svg(uid: str, size: int = 30) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<defs><linearGradient id="lg{uid}" x1="0.1" y1="0" x2="0.9" y2="1">'
        '<stop offset="0" stop-color="#7C86FF"/><stop offset="1" stop-color="#3A33C4"/></linearGradient></defs>'
        f'<path d="M21 2.5C22.5 10 34 14 34 25.5C34 32.5 28 37.5 20.5 37.5C13 37.5 6.5 32.5 6.5 25.5C6.5 21 8.5 17.5 12 14.5'
        f'C12.2 18.5 14 20.5 16.5 20.5C14.5 14.5 17 8 21 2.5Z" fill="url(#lg{uid})"/>'
        '<path d="M20.5 23C25 26.5 25 31.5 20.5 34.5C16 31.5 16 26.5 20.5 23Z" fill="#A9B1FF" opacity=".6"/></svg>'
    )


def mascot_svg() -> str:
    return """
<svg class="mascot-svg" viewBox="0 0 230 290" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="ZAY-G mascot">
  <defs>
    <linearGradient id="mhead" x1="0.2" y1="0" x2="0.8" y2="1"><stop offset="0" stop-color="#7F8BFF"/><stop offset=".55" stop-color="#5648E2"/><stop offset="1" stop-color="#7A44D2"/></linearGradient>
    <linearGradient id="mbody" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#6A5CF0"/><stop offset="1" stop-color="#8A4FD8"/></linearGradient>
    <linearGradient id="mscarf" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#74EDE3"/><stop offset="1" stop-color="#22A9C6"/></linearGradient>
    <radialGradient id="mglow" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#8E8CFF" stop-opacity=".45"/><stop offset="1" stop-color="#8E8CFF" stop-opacity="0"/></radialGradient>
  </defs>
  <ellipse cx="115" cy="270" rx="46" ry="7" fill="#5B54C9" opacity=".18"/>
  <ellipse cx="115" cy="150" rx="108" ry="120" fill="url(#mglow)"/>
  <path d="M108 226C98 262 146 274 162 252C170 242 186 240 204 252C188 230 164 224 152 240C142 254 126 250 130 224Z" fill="url(#mbody)"/>
  <ellipse cx="116" cy="206" rx="28" ry="33" fill="url(#mbody)"/>
  <ellipse cx="116" cy="210" rx="15" ry="21" fill="#9A92FF" opacity=".35"/>
  <path d="M94 178C76 175 58 180 44 192" stroke="#5547D8" stroke-width="13" stroke-linecap="round" fill="none"/>
  <path d="M138 178C156 175 174 180 188 192" stroke="#5547D8" stroke-width="13" stroke-linecap="round" fill="none"/>
  <g fill="#6F63F0"><ellipse cx="38" cy="196" rx="10" ry="8" transform="rotate(-25 38 196)"/><circle cx="29" cy="190" r="3.6"/><circle cx="26" cy="198" r="3.6"/><circle cx="31" cy="205" r="3.6"/></g>
  <g fill="#6F63F0"><ellipse cx="194" cy="196" rx="10" ry="8" transform="rotate(25 194 196)"/><circle cx="203" cy="190" r="3.6"/><circle cx="206" cy="198" r="3.6"/><circle cx="201" cy="205" r="3.6"/></g>
  <path d="M80 142C100 158 132 158 152 142L144 168C132 190 104 190 90 168Z" fill="url(#mscarf)"/>
  <path d="M96 164C110 174 124 174 136 164" stroke="#1C95B0" stroke-width="2.4" fill="none" stroke-linecap="round" opacity=".55"/>
  <path d="M62 42C54 72 56 114 84 138C100 152 132 152 148 138C176 114 178 72 172 40C154 54 132 40 116 6C104 38 80 54 62 42Z" fill="url(#mhead)"/>
  <path d="M74 60C70 86 74 106 90 122" stroke="#B4BCFF" stroke-width="5" stroke-linecap="round" fill="none" opacity=".35"/>
  <path d="M116 48L125 63L116 80L107 63Z" fill="#5FDBE8"/><path d="M116 48L125 63L116 63Z" fill="#C2F6FB" opacity=".85"/>
  <ellipse cx="94" cy="102" rx="14.5" ry="17" fill="#0A0A1C"/><ellipse cx="138" cy="102" rx="14.5" ry="17" fill="#0A0A1C"/>
  <circle cx="89" cy="95" r="5.2" fill="#fff"/><circle cx="99" cy="109" r="2.2" fill="#fff"/>
  <circle cx="133" cy="95" r="5.2" fill="#fff"/><circle cx="143" cy="109" r="2.2" fill="#fff"/>
  <path d="M108 125Q116 131 124 125" stroke="#0A0A1C" stroke-width="2.4" fill="none" stroke-linecap="round"/>
</svg>"""


def _icon(body: str, stroke: str = "#2B2F55", width: float = 1.8) -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )
    return 'url("data:image/svg+xml,' + quote(svg) + '")'


def _chip_icon(bg: str, fg: str, body: str) -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<rect width="24" height="24" rx="6" fill="{bg}"/>'
        f'<g fill="none" stroke="{fg}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{body}</g></svg>'
    )
    return 'url("data:image/svg+xml,' + quote(svg) + '")'


ICONS = {
    "search": _icon('<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/>'),
    "new": _icon('<path d="M12 4H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-6"/><path d="M17.5 3.5a2.1 2.1 0 0 1 3 3L12 15l-4 1 1-4z"/>'),
    "library": _icon('<rect x="4" y="5" width="16" height="15" rx="2.5"/><path d="M8 3v4M16 3v4M8 12h8M8 16h5"/>'),
    "gees": _icon('<circle cx="12" cy="12" r="8"/><circle cx="9" cy="11" r="1" fill="#2B2F55"/><circle cx="15" cy="11" r="1" fill="#2B2F55"/><path d="M9 15c1.5 1 4.5 1 6 0"/>'),
    "projects": _icon('<path d="M3.5 7.5a2 2 0 0 1 2-2h4l2 2.5h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z"/><path d="M3.5 11h17"/>'),
    "arrow": _icon('<path d="M7 17L17 7M9 7h8v8"/>', width=1.7),
    "panel": _icon('<rect x="3.5" y="4.5" width="17" height="15" rx="3.5"/><path d="M9.5 4.5v15"/>', width=1.7),
    "share": _icon('<circle cx="6" cy="12" r="2.3"/><circle cx="17" cy="6" r="2.3"/><circle cx="17" cy="18" r="2.3"/><path d="M8 11l7-4M8 13l7 4"/>', width=1.6),
    "sparkle": _icon('<path d="M9 3l1.6 4.4L15 9l-4.4 1.6L9 15l-1.6-4.4L3 9l4.4-1.6z"/><path d="M17 14l.9 2.1L20 17l-2.1.9L17 20l-.9-2.1L14 17l2.1-.9z"/>', width=1.6),
    "chevron": _icon('<path d="M6 9l6 6 6-6"/>', width=1.8),
    "close": _icon('<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>', stroke="#FFFFFF", width=2),
    "plug": _icon('<path d="M9 3v5M15 3v5M7 8h10v3a5 5 0 0 1-10 0z"/><path d="M12 16v5"/>', width=1.7),
    "chips": [
        _chip_icon("#CDEFD8", "#1F8A55", '<path d="M8 8h8M8 12h8M8 16h5"/>'),
        _chip_icon("#CDEFD8", "#1F8A55", '<path d="M7 7h6l5 5-6 6-5-5z"/><circle cx="10" cy="10" r="1"/>'),
        _chip_icon("#D3E4FB", "#2A5FC2", '<circle cx="11" cy="11" r="4"/><path d="M14 14l4 4"/>'),
        _chip_icon("#D8DAFB", "#4A4FCB", '<path d="M12 7v6M12 16.5v.5"/><circle cx="12" cy="12" r="7.5"/>'),
    ],
}

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --ink: #23263F;
  --muted: #6B7090;
  --line: rgba(120, 128, 190, .22);
  --glass: rgba(255, 255, 255, .62);
  --pill: #E3E6FA;
  --pill-hover: #D6DAF7;
  --primary: #5B67F2;
  --primary-dark: #4651DB;
  --hl: #FFE98A;
  --hl-ink: #4D3B00;
  --ok: #1E7A4C;
  --warn: #9A5B00;
}

html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp span {
  font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
.stApp [data-testid="stIconMaterial"], .stApp [class*="material-icons"], .stApp [class*="material-symbols"] {
  font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important;
}
.stApp { color: var(--ink); background: linear-gradient(155deg, #9ACBF2 0%, #B7C6F5 48%, #CDB4F1 100%); }
.stApp p, .stApp li { color: inherit; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
header[data-testid="stHeader"] { background: transparent; height: 0; }

/* ---------- Window frame: sidebar + main as one rounded window ---------- */
section[data-testid="stSidebar"] { background: transparent; border: 0; }
section[data-testid="stSidebar"] > div:first-child {
  margin: 14px 0 14px 14px; height: calc(100vh - 28px);
  background: linear-gradient(180deg, rgba(246,247,255,.92), rgba(231,235,250,.92));
  border: 3px solid rgba(255,255,255,.92); border-right: 1px solid rgba(190,196,235,.7);
  border-radius: 26px 0 0 26px; overflow: hidden;
}
[data-testid="stSidebarContent"] { padding: 0 1.05rem 1rem 1.05rem; overflow-y: auto; }
[data-testid="stMain"] {
  margin: 14px 14px 14px 0; height: calc(100vh - 28px);
  background:
    radial-gradient(760px 420px at 12% 108%, rgba(120,172,236,.85), transparent 62%),
    radial-gradient(760px 460px at 92% 112%, rgba(204,164,246,.92), transparent 62%),
    linear-gradient(180deg, #EEF1F8 0%, #E8ECF8 55%, #E5E1F6 100%);
  border: 3px solid rgba(255,255,255,.92); border-left: 0; border-radius: 0 26px 26px 0;
  overflow-y: auto; overflow-x: hidden;
}
[data-testid="stMainBlockContainer"] { max-width: 900px; padding: 1rem 1.6rem 7.5rem 1.6rem; }
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent !important; }
[data-testid="stBottomBlockContainer"] { max-width: 900px; padding: 0 1.6rem 1.4rem 1.6rem; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebarHeader"] { position: absolute; right: 12px; top: 20px; width: auto; padding: 0; height: auto; z-index: 3; }
[data-testid="stSidebarHeader"] > div:first-child { display: none; }
[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"] [data-testid="stBaseButton-headerNoPadding"] {
  width: 36px; height: 36px; border-radius: 12px; background: transparent; position: relative;
}
[data-testid="stSidebarCollapseButton"] button:hover { background: rgba(91,103,242,.1); }
[data-testid="stSidebarCollapseButton"] svg, [data-testid="stSidebarCollapseButton"] span[data-testid="stIconMaterial"] { opacity: 0; }
[data-testid="stSidebarCollapseButton"] button::after {
  content: ""; position: absolute; inset: 0; background: __ICON_PANEL__ center / 22px no-repeat;
}
.brand { display: flex; align-items: center; gap: .6rem; padding: 1.35rem 0 1.15rem .15rem; }
.brand-name { font-weight: 700; font-size: 1.32rem; letter-spacing: .13em; color: var(--ink); }

[data-testid="stSidebar"] .stTextInput { margin-bottom: .1rem; }
[data-testid="stSidebar"] .stTextInput input {
  height: 44px; border-radius: 999px; border: 0; background: var(--pill) __ICON_SEARCH__ 16px center / 18px no-repeat;
  padding-left: 44px; color: var(--ink); font-size: .93rem;
}
[data-testid="stSidebar"] .stTextInput [data-baseweb="input"], [data-testid="stSidebar"] .stTextInput [data-baseweb="base-input"] { background: transparent; border: 0; border-radius: 999px; }
[data-testid="stSidebar"] .stTextInput input::placeholder { color: #565B80; opacity: 1; }

[class*="st-key-nav_"] button {
  width: 100%; height: 44px; border-radius: 999px; border: 0; background: var(--pill); color: var(--ink);
  display: flex; align-items: center; justify-content: flex-start; gap: 12px; padding: 0 16px; box-shadow: none;
  font-weight: 500; transition: background .15s ease;
}
[class*="st-key-nav_"] button > div, [class*="st-key-hist_"] button > div, [class*="st-key-chip_"] button > div { justify-content: flex-start !important; width: auto; }
[class*="st-key-nav_"] button p { font-size: .93rem; margin: 0; text-align: left; }
[class*="st-key-nav_"] button:hover { background: var(--pill-hover); color: var(--ink); border: 0; }
[class*="st-key-nav_"] button::before { content: ""; width: 20px; height: 20px; flex: none; background-position: center; background-size: contain; background-repeat: no-repeat; }
[class*="st-key-nav_"][class*="_on"] button { background: #D2D7F8; box-shadow: inset 0 0 0 1.5px rgba(91,103,242,.4); font-weight: 600; }
.st-key-nav_new button::before, .st-key-nav_new_on button::before { background-image: __ICON_NEW__; }
.st-key-nav_library button::before, .st-key-nav_library_on button::before { background-image: __ICON_LIBRARY__; }
.st-key-nav_gees button::before, .st-key-nav_gees_on button::before { background-image: __ICON_GEES__; }
.st-key-nav_projects button::before, .st-key-nav_projects_on button::before { background-image: __ICON_PROJECTS__; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .55rem; }

.hist-head { display: flex; justify-content: space-between; align-items: center; margin: 1.1rem .2rem .15rem .2rem; font-weight: 600; font-size: .93rem; }
.hist-head::after { content: ""; width: 18px; height: 18px; background: __ICON_ARROW__ center / contain no-repeat; }
.hist-empty { color: var(--muted); font-size: .85rem; padding: .2rem .25rem; line-height: 1.5; }
[class*="st-key-hist_"] button {
  width: 100%; border: 0; background: transparent; box-shadow: none; display: flex; justify-content: flex-start;
  align-items: center; gap: 10px; padding: 0 .3rem; height: 34px; min-height: 0; border-radius: 10px; color: var(--ink);
}
[class*="st-key-hist_"] button p { font-size: .88rem; font-weight: 400; margin: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left; }
[class*="st-key-hist_"] button::before { content: ""; width: 15px; height: 15px; flex: none; background: __ICON_ARROW__ center / contain no-repeat; opacity: .8; }
[class*="st-key-hist_"] button:hover { background: rgba(91,103,242,.1); color: var(--ink); border: 0; }
[class*="st-key-hist_"][class*="_on"] button { background: rgba(91,103,242,.14); }
[class*="st-key-hist_"][class*="_on"] button p { font-weight: 600; }

.conn { display: flex; align-items: center; gap: .5rem; font-size: .83rem; color: var(--muted); padding: .3rem .25rem 0 .25rem; }
.conn::before { content: ""; width: .5rem; height: .5rem; border-radius: 50%; background: var(--ok); flex: none; }
.st-key-disconnect button { height: 32px; min-height: 0; border-radius: 999px; font-size: .8rem; border: 1px solid var(--line); background: rgba(255,255,255,.6); }

/* ---------- Top bar ---------- */
.st-key-topbar { margin-bottom: .4rem; }
.st-key-model_pick [data-baseweb="select"], .st-key-model_pick [data-baseweb="select"] > div {
  height: 42px; min-height: 42px; border-radius: 999px; border: 0; background: rgba(255,255,255,.66); box-shadow: 0 1px 0 rgba(255,255,255,.8) inset, 0 4px 14px rgba(110,120,190,.14);
  padding-left: 38px; background-image: __ICON_SPARKLE__; background-repeat: no-repeat; background-position: 14px center; background-size: 16px;
}
.st-key-model_pick [data-baseweb="select"] > div { overflow: hidden; }
.st-key-model_pick [data-baseweb="select"] div { background-color: transparent; font-weight: 600; font-size: .86rem; color: var(--ink); }
.st-key-share_btn { display: flex; justify-content: flex-end; }
.st-key-share_btn button {
  height: 40px; border-radius: 999px; border: 0; background: rgba(255,255,255,.66); padding: 0 18px;
  box-shadow: 0 4px 14px rgba(110,120,190,.14); display: flex; align-items: center; gap: 8px; color: var(--ink);
}
.st-key-share_btn button::before { content: ""; width: 16px; height: 16px; background: __ICON_SHARE__ center / contain no-repeat; }
.st-key-share_btn button p { font-size: .85rem; font-weight: 600; margin: 0; }
.st-key-share_btn button:hover { background: #fff; color: var(--ink); border: 0; }

/* ---------- Landing ---------- */
.mascot { display: flex; justify-content: center; margin-top: 1.2vh; }
.mascot-svg { width: 190px; height: auto; animation: bob 5.5s ease-in-out infinite; filter: drop-shadow(0 18px 20px rgba(86,72,226,.22)); }
@keyframes bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-9px); } }
.hero-title { text-align: center; font-size: 2rem; font-weight: 600; letter-spacing: -0.015em; margin: .9rem 0 1.5rem 0; color: #1F2340; }
.hero-note.warn { color: var(--warn); }
.hero-note { text-align: center; color: var(--muted); font-size: .9rem; margin-top: .9rem; }
.st-key-landing_input { max-width: 620px; margin: 0 auto; }
.st-key-chips { max-width: 760px; margin: 1.05rem auto 0 auto; }
[class*="st-key-chip_"] button {
  width: 100%; height: 40px; border-radius: 999px; border: 1px solid rgba(255,255,255,.9); background: rgba(255,255,255,.62);
  display: flex; align-items: center; justify-content: flex-start; gap: 9px; padding: 0 14px; box-shadow: 0 3px 10px rgba(110,120,190,.1);
  transition: background .15s ease, transform .15s ease;
}
[class*="st-key-chip_"] button p { font-size: .8rem; font-weight: 500; margin: 0; white-space: nowrap; }
[class*="st-key-chip_"] button::before { content: ""; width: 20px; height: 20px; flex: none; background-size: contain; background-repeat: no-repeat; }
[class*="st-key-chip_"] button:hover { background: #fff; color: var(--ink); border: 1px solid #fff; }
.st-key-chip_0 button::before { background-image: __CHIP_0__; }
.st-key-chip_1 button::before { background-image: __CHIP_1__; }
.st-key-chip_2 button::before { background-image: __CHIP_2__; }
.st-key-chip_3 button::before { background-image: __CHIP_3__; }
.st-key-open_lib { margin-top: .4rem; }
.st-key-open_lib button { border-radius: 999px; border: 1px solid var(--line); background: rgba(255,255,255,.7); font-weight: 600; font-size: .85rem; }

/* ---------- Message box (real Streamlit chat input styled as the pill) ---------- */
[data-testid="stChatInput"] { background: transparent; border: 0; box-shadow: none; padding: 0; }
[data-testid="stChatInput"] > div {
  background: rgba(255,255,255,.88); border: 1px solid rgba(255,255,255,.95); border-radius: 999px;
  box-shadow: 0 8px 26px rgba(104,112,190,.16); padding: 6px 8px 6px 8px; align-items: center; min-height: 52px;
}
[data-testid="stChatInput"] > div:focus-within { box-shadow: 0 8px 26px rgba(104,112,190,.22), 0 0 0 2px rgba(91,103,242,.45); }
[data-testid="stChatInput"] textarea { color: var(--ink); font-size: .95rem; background: transparent; padding-left: .5rem; }
[data-testid="stChatInput"] textarea::placeholder { color: #8A8FB0; opacity: 1; }
[data-testid="stChatInputFileUploadButton"] button {
  width: 38px; height: 38px; border-radius: 50%; background: #fff; border: 1px solid rgba(120,128,190,.25); color: var(--ink);
  box-shadow: 0 2px 8px rgba(104,112,190,.18);
}
[data-testid="stChatInputMicButton"] { background: transparent; border: 0; color: #3A3E60; }
[data-testid="stChatInputSubmitButton"] { width: 38px; height: 38px; border-radius: 50%; background: #0D0D14; color: #fff; border: 0; }
[data-testid="stChatInputSubmitButton"]:hover { background: #2A2A3C; color: #fff; }
[data-testid="stChatInputSubmitButton"]:disabled { background: #0D0D14; opacity: .38; color: #fff; }
[data-testid="stChatInputSubmitButton"] svg { fill: currentColor; }

/* ---------- Chat card (widget style) ---------- */
.st-key-chatcard {
  position: relative; background: rgba(255,255,255,.55); border: 1px solid rgba(255,255,255,.95);
  border-radius: 26px; padding: 1.05rem 1.3rem 1.2rem 1.3rem; box-shadow: 0 18px 44px rgba(104,112,190,.18);
  backdrop-filter: blur(10px); min-height: 52vh;
}
.wd-head { display: flex; align-items: center; gap: .85rem; padding: .1rem 0 1rem 0; border-bottom: 1px solid rgba(120,128,190,.16); margin-bottom: .6rem; }
.wd-logo { width: 46px; height: 46px; border-radius: 50%; background: #fff; display: grid; place-items: center; box-shadow: 0 3px 12px rgba(104,112,190,.2); flex: none; }
.wd-title { font-weight: 700; font-size: 1.02rem; line-height: 1.2; color: var(--ink); }
.wd-sub { font-size: .8rem; color: var(--muted); margin-top: .1rem; }
.st-key-close_chat { position: absolute; top: 1.2rem; right: 1.3rem; width: auto; z-index: 2; }
.st-key-close_chat button {
  width: 42px; height: 42px; min-height: 0; padding: 0; border-radius: 50%; background: #0D0D14; border: 0; color: transparent; font-size: 0;
  background-image: __ICON_CLOSE__; background-repeat: no-repeat; background-position: center; background-size: 18px;
}
.st-key-close_chat button:hover { background-color: #2A2A3C; border: 0; }
.st-key-close_chat button p { font-size: 0; }

[data-testid="stChatMessage"] { background: transparent; padding: .35rem 0; gap: 0; align-items: flex-start; }
[data-testid^="stChatMessageAvatar"] { display: none; }
[data-testid="stChatMessageContent"] {
  background: rgba(255,255,255,.92); border: 1px solid rgba(225,228,246,.9); border-radius: 18px; padding: .8rem 1.05rem;
  width: fit-content; max-width: min(88%, 720px); box-shadow: 0 2px 8px rgba(104,112,190,.08);
}
[data-testid="stChatMessageContent"] p, [data-testid="stChatMessageContent"] li { font-size: .93rem; line-height: 1.62; margin-bottom: .45rem; }
[data-testid="stChatMessageContent"] p:last-child { margin-bottom: 0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  background: var(--primary); border-color: var(--primary); color: #fff; box-shadow: 0 6px 16px rgba(91,103,242,.28);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] * { color: #fff; }

.cite { display: inline-block; min-width: 1.35em; padding: 0 .38em; margin: 0 .12em; background: var(--hl); color: var(--hl-ink); border-radius: 5px; font-size: .74em; font-weight: 700; line-height: 1.55; text-align: center; vertical-align: .08em; }
.meta { color: var(--muted); font-size: .76rem; margin-top: .5rem; }
[data-testid="stChatMessageContent"] [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: rgba(247,248,255,.8); margin-top: .6rem; }
[data-testid="stChatMessageContent"] [data-testid="stExpander"] summary { font-weight: 600; font-size: .85rem; }

.ev { border: 1px solid var(--line); border-radius: 10px; padding: .65rem .8rem; margin: .5rem 0; background: #FBFBFF; }
.ev-head { display: flex; align-items: center; gap: .55rem; flex-wrap: wrap; margin-bottom: .4rem; font-size: .8rem; }
.ev-n { display: inline-block; min-width: 1.5em; text-align: center; background: var(--hl); color: var(--hl-ink); border-radius: 5px; font-weight: 700; padding: 0 .3em; }
.ev-src { font-weight: 600; color: var(--ink); }
.ev-loc { color: var(--muted); }
.ev-bar { flex: 1 1 5rem; min-width: 4rem; max-width: 9rem; height: 6px; border-radius: 3px; background: rgba(120,128,190,.2); overflow: hidden; margin-left: auto; }
.ev-bar > span { display: block; height: 100%; background: var(--primary); border-radius: 3px; transition: width .4s ease; }
.ev-pct { color: var(--muted); font-size: .74rem; white-space: nowrap; }
.ev-text { font-size: .86rem; line-height: 1.6; color: #333857; }
.ev-text mark { background: var(--hl); color: var(--hl-ink); padding: 0 .12em; border-radius: 2px; }

/* ---------- Panels (Library, My Gee's, Projects, Connect) ---------- */
.view-title { font-size: 1.7rem; font-weight: 700; letter-spacing: -0.01em; margin: .6rem 0 .15rem 0; }
.view-sub { color: var(--muted); font-size: .93rem; margin-bottom: 1.1rem; max-width: 40rem; line-height: 1.55; }
[class*="st-key-panel_"], .st-key-connect_card {
  background: rgba(255,255,255,.62); border: 1px solid rgba(255,255,255,.95); border-radius: 22px; padding: 1.2rem 1.4rem 1.3rem 1.4rem;
  box-shadow: 0 12px 34px rgba(104,112,190,.14); margin-bottom: 1rem;
}
.panel-h { font-weight: 700; font-size: 1rem; margin: 0 0 .2rem 0; }
.panel-p { color: var(--muted); font-size: .86rem; margin-bottom: .7rem; line-height: 1.5; }
.file-row { display: flex; justify-content: space-between; gap: .75rem; font-size: .88rem; padding: .5rem 0; border-bottom: 1px solid var(--line); }
.file-row span:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
.file-row span:last-child { color: var(--muted); white-space: nowrap; }
.note { font-size: .85rem; line-height: 1.5; margin: .4rem 0; color: var(--muted); }
.note.warn { color: var(--warn); }
.note.ok { color: var(--ok); }
.stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .8rem; margin-bottom: 1rem; }
.stat { background: rgba(255,255,255,.7); border: 1px solid rgba(255,255,255,.95); border-radius: 18px; padding: .95rem 1.1rem; box-shadow: 0 8px 22px rgba(104,112,190,.1); }
.stat b { display: block; font-size: 1.7rem; font-weight: 700; letter-spacing: -0.02em; }
.stat span { color: var(--muted); font-size: .82rem; }

.st-key-connect_card { max-width: 480px; margin: 0 auto; text-align: center; padding: 1.5rem 1.6rem 1.6rem 1.6rem; }
.cc-title { font-weight: 700; font-size: 1.35rem; letter-spacing: -0.01em; margin-bottom: .3rem; }
.cc-sub { color: var(--muted); font-size: .9rem; line-height: 1.55; margin-bottom: 1rem; }
.st-key-connect_card input { height: 46px; border-radius: 999px; padding-left: 18px; background: rgba(255,255,255,.9); }
.st-key-connect_card [data-baseweb="input"], .st-key-connect_card [data-baseweb="base-input"] { border-radius: 999px; background: transparent; }

.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"], .stFormSubmitButton > button { border-radius: 999px; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] { background: var(--primary); border: 0; color: #fff; font-weight: 600; height: 44px; }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover { background: var(--primary-dark); color: #fff; border: 0; }
.stButton > button[kind="secondary"] { border-radius: 999px; }
[data-testid="stFileUploaderDropzone"] { border-radius: 16px; background: rgba(255,255,255,.7); border: 1.5px dashed rgba(91,103,242,.45); }
[data-testid="stExpander"] { border-radius: 14px; }
:focus-visible { outline: 2px solid var(--primary) !important; outline-offset: 2px; }

/* ---------- Media: image gallery, website cards, notes ---------- */
[data-testid="stChatMessageContent"]:has(.media-block), [data-testid="stChatMessageContent"]:has(.media-note) { width: min(100%, 720px); max-width: 100%; }
.media-block { margin-top: .8rem; }
.media-h { font-weight: 700; font-size: .86rem; margin-bottom: .5rem; color: var(--ink); }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(168px, 1fr)); gap: .65rem; }
.g-item { margin: 0; border: 1px solid var(--line); border-radius: 14px; background: #FBFBFF; overflow: hidden; display: flex; flex-direction: column; }
.g-img { display: block; aspect-ratio: 4 / 3; overflow: hidden; background: linear-gradient(135deg, #E3E6FA, #D6DAF7); }
.g-img img { width: 100%; height: 100%; object-fit: cover; display: block; transition: transform .25s ease; color: var(--muted); font-size: .78rem; }
.g-img:hover img { transform: scale(1.04); }
.g-item figcaption { padding: .5rem .65rem .6rem; display: flex; flex-direction: column; gap: .15rem; }
.g-cap { font-size: .8rem; font-weight: 600; line-height: 1.35; color: var(--ink); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.g-src { font-size: .72rem; color: var(--muted); text-decoration: none; line-height: 1.3; }
a.g-src:hover { color: var(--primary); }
.lc { display: flex; gap: .75rem; align-items: flex-start; padding: .7rem .8rem; margin-top: .5rem; border: 1px solid var(--line); border-radius: 14px; background: #FBFBFF; text-decoration: none; color: inherit; transition: border-color .15s ease, background .15s ease; }
.lc:hover { border-color: rgba(91,103,242,.55); background: #fff; }
.lc-badge { flex: none; width: 34px; height: 34px; border-radius: 10px; background: var(--pill); color: var(--primary-dark); display: grid; place-items: center; font-weight: 700; font-size: .9rem; }
.lc-body { display: flex; flex-direction: column; gap: .15rem; min-width: 0; }
.lc-title { font-weight: 600; font-size: .9rem; color: var(--primary-dark); line-height: 1.35; }
[data-testid="stMarkdownContainer"] a.lc, [data-testid="stMarkdownContainer"] a.lc *, [data-testid="stMarkdownContainer"] a.g-src, [data-testid="stMarkdownContainer"] a.g-img { text-decoration: none; }
[data-testid="stMarkdownContainer"] a.lc:hover .lc-title, [data-testid="stMarkdownContainer"] a.g-src:hover { text-decoration: underline; }
.lc-desc { font-size: .83rem; color: #3E4366; line-height: 1.5; }
.lc-url { font-size: .74rem; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.media-note { margin-top: .6rem; font-size: .83rem; color: var(--warn); line-height: 1.5; }

@media (max-width: 760px) {
  .gallery { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  [data-testid="stMain"] { margin: 8px; border-left: 3px solid rgba(255,255,255,.92); border-radius: 22px; height: calc(100vh - 16px); }
  [data-testid="stMainBlockContainer"] { padding: .8rem 1rem 7rem 1rem; }
  [data-testid="stBottomBlockContainer"] { padding: 0 1rem 1rem 1rem; }
  .hero-title { font-size: 1.55rem; }
  .mascot-svg { width: 150px; }
  [data-testid="stChatMessageContent"] { max-width: 94%; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
"""


def build_css() -> str:
    css = CSS
    for name, value in ICONS.items():
        if isinstance(value, str):
            css = css.replace(f"__ICON_{name.upper()}__", value)
    for i, value in enumerate(ICONS["chips"]):
        css = css.replace(f"__CHIP_{i}__", value)
    return css


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #

DEFAULT_CFG = {
    "model_label": list(MODELS)[0],
    "mode": "Hybrid" if HAS_DENSE else "Keyword",
    "top_k": 4,
    "strict": True,
    "rewrite": True,
    "temperature": 0.2,
    "max_tokens": 2048,
    "turns": 4,
    "chunk_size": 800,
    "overlap": 120,
    "use_sample": False,
}


def new_conversation() -> str:
    cid = uuid.uuid4().hex[:10]
    st.session_state.convs[cid] = {"title": "New chat", "messages": [], "ts": time.time()}
    st.session_state.active = cid
    return cid


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("cfg", dict(DEFAULT_CFG))
    ss.setdefault("convs", {})
    ss.setdefault("view", "chat")
    ss.setdefault("docs", {})
    ss.setdefault("up_gen", 0)
    ss.setdefault("index", None)
    ss.setdefault("index_sig", None)
    ss.setdefault("index_summary", [])
    ss.setdefault("index_errors", [])
    ss.setdefault("pending", None)
    ss.setdefault("groq_key", "")
    ss.setdefault("notice", "")
    if "active" not in ss or ss.active not in ss.convs:
        new_conversation()


def conv() -> dict:
    return st.session_state.convs[st.session_state.active]


def msgs() -> list[dict]:
    return conv()["messages"]


def cfg() -> dict:
    return st.session_state.cfg


def all_sources() -> list[tuple[str, bytes]]:
    sources = list(st.session_state.docs.items())
    if cfg()["use_sample"]:
        sources.append((SAMPLE_NAME, SAMPLE_TEXT.encode("utf-8")))
    return sources


def signature() -> str:
    h = hashlib.md5()
    for name, data in all_sources():
        h.update(name.encode())
        h.update(hashlib.md5(data).digest())
    h.update(f"{cfg()['chunk_size']}:{cfg()['overlap']}".encode())
    return h.hexdigest()


def rebuild_index(progress) -> bool:
    sources = all_sources()
    if not sources:
        return False
    index, summary, errors = build_index(sources, cfg()["chunk_size"], cfg()["overlap"], progress)
    st.session_state.update(
        index=index if index.chunks else None, index_sig=signature() if index.chunks else None,
        index_summary=summary, index_errors=errors,
    )
    return bool(index.chunks)


def add_docs(files) -> int:
    added = 0
    for f in files:
        st.session_state.docs[f.name] = f.getvalue()
        added += 1
    return added


def go(view: str) -> None:
    st.session_state.view = view


def start_new_chat() -> None:
    if msgs():
        new_conversation()
    st.session_state.view = "chat"
    st.session_state.pending = None


def open_conversation(cid: str) -> None:
    st.session_state.active = cid
    st.session_state.view = "chat"
    st.session_state.pending = None


def ask(text: str) -> None:
    if st.session_state.index is None and not might_need_media(text):
        st.session_state.notice = NEEDS_DOCS_NOTICE
        return
    st.session_state.notice = ""
    st.session_state.pending = text
    st.session_state.view = "chat"


def disconnect() -> None:
    st.session_state.groq_key = ""


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


def sidebar() -> None:
    sb = st.sidebar
    sb.markdown(
        f'<div class="brand">{logo_svg("sb", 32)}<span class="brand-name">{APP_NAME}</span></div>',
        unsafe_allow_html=True,
    )
    query = sb.text_input("Search", placeholder="Search", label_visibility="collapsed", key="hist_search")

    view = st.session_state.view
    new_active = view == "chat" and not msgs() and not st.session_state.pending
    sb.button("New Chat", key="nav_new_on" if new_active else "nav_new", on_click=start_new_chat, use_container_width=True)
    sb.button("Library", key="nav_library_on" if view == "library" else "nav_library", on_click=go, args=("library",), use_container_width=True)
    sb.button("My Gee's", key="nav_gees_on" if view == "gees" else "nav_gees", on_click=go, args=("gees",), use_container_width=True)
    sb.button("Projects", key="nav_projects_on" if view == "projects" else "nav_projects", on_click=go, args=("projects",), use_container_width=True)

    sb.markdown('<div class="hist-head">Chat History</div>', unsafe_allow_html=True)
    items = [(cid, c) for cid, c in st.session_state.convs.items() if c["messages"]]
    items.sort(key=lambda kv: -kv[1]["ts"])
    q = (query or "").strip().lower()
    if q:
        items = [(cid, c) for cid, c in items if q in c["title"].lower() or any(q in m["content"].lower() for m in c["messages"])]
    if not items:
        sb.markdown(
            f'<div class="hist-empty">{"No conversations match your search." if q else "Your conversations will appear here."}</div>',
            unsafe_allow_html=True,
        )
    for n, (cid, c) in enumerate(items[:12]):
        on = cid == st.session_state.active and view == "chat"
        sb.button(c["title"], key=f"hist_{n}_on" if on else f"hist_{n}", on_click=open_conversation, args=(cid,), use_container_width=True)

    source = key_source()
    if source:
        sb.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
        label = {"environment": "Groq connected (environment)", "secrets": "Groq connected (secrets)", "session": "Groq connected"}[source]
        sb.markdown(f'<div class="conn">{label}</div>', unsafe_allow_html=True)
        if source == "session":
            sb.button("Change API key", key="disconnect", on_click=disconnect, use_container_width=True)


def topbar() -> None:
    with st.container(key="topbar"):
        left, _, right = st.columns([3.2, 5, 1.7], vertical_alignment="center")
        with left:
            with st.container(key="model_pick"):
                labels = list(MODELS)

                def sync_model() -> None:
                    cfg()["model_label"] = st.session_state["w_model"]

                st.selectbox(
                    "Model", labels, index=labels.index(cfg()["model_label"]), key="w_model", on_change=sync_model,
                    label_visibility="collapsed", format_func=lambda x: "ZAY-G  " + x.split(" (")[0],
                )
        with right:
            with st.container(key="share_btn"):
                st.download_button(
                    "Share", export_markdown([conv()]) if msgs() else "", file_name="zayg_conversation.md",
                    mime="text/markdown", disabled=not msgs(), help="Download this conversation as Markdown",
                )


def connect_view() -> None:
    st.markdown(f'<div class="mascot">{mascot_svg()}</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title" style="margin-bottom:1rem">Connect your Groq account</div>', unsafe_allow_html=True)
    with st.container(key="connect_card"):
        st.markdown(
            '<div class="cc-sub">Paste a Groq API key to start. It is kept only in this browser session '
            'and is never written to disk. Create one at console.groq.com/keys.</div>',
            unsafe_allow_html=True,
        )
        with st.form("connect_form", border=False, clear_on_submit=False):
            key = st.text_input("Groq API key", type="password", placeholder="gsk_...", label_visibility="collapsed")
            submitted = st.form_submit_button("Connect", type="primary", use_container_width=True)
        if submitted:
            key = (key or "").strip()
            if not key:
                st.error("Enter your Groq API key first.")
            else:
                with st.spinner("Checking key"):
                    try:
                        get_client(key).models.list()
                    except Exception as exc:
                        st.error(friendly_error(exc))
                    else:
                        st.session_state.groq_key = key
                        st.rerun()


def get_input(placeholder: str, key: str):
    """Render the message box. Returns (text, files, audio)."""
    kwargs: dict = {"placeholder": placeholder, "key": key}
    if HAS_ATTACH:
        kwargs.update(accept_file="multiple", file_type=SUPPORTED_TYPES)
    if HAS_VOICE:
        kwargs.update(accept_audio=True)
    value = st.chat_input(**kwargs)
    if value is None:
        return "", [], None
    if isinstance(value, str):
        return value.strip(), [], None
    text = (value.get("text") or "").strip()
    files = list(value.get("files") or [])
    audio = value.get("audio")
    return text, files, audio


def handle_input(text: str, files, audio) -> str:
    """Attach files, transcribe speech, and return the question to ask (may be empty)."""
    if files:
        added = add_docs(files)
        bar = st.progress(0.0, text="Starting")
        ok = rebuild_index(bar)
        bar.empty()
        if ok:
            st.toast(f"Added {added} file{'s' if added != 1 else ''}. Index ready: {len(st.session_state.index.chunks)} passages")
    if audio is not None and not text:
        try:
            with st.spinner("Listening"):
                text = transcribe(get_client(get_api_key()), audio)
        except Exception as exc:
            st.error(friendly_error(exc))
    return text


def landing(ready: bool) -> None:
    st.markdown(f'<div class="mascot">{mascot_svg()}</div><div class="hero-title">How can I help you today?</div>', unsafe_allow_html=True)
    with st.container(key="landing_input"):
        placeholder = "Chat here.." if ready else "Chat here.. (use + to add documents)"
        text, files, audio = get_input(placeholder, "ci_landing")
    with st.container(key="chips"):
        cols = st.columns(len(SUGGESTIONS))
        for i, (col, (label, prompt)) in enumerate(zip(cols, SUGGESTIONS)):
            col.button(label, key=f"chip_{i}", on_click=ask, args=(prompt,), use_container_width=True)
    if st.session_state.notice:
        st.markdown(f'<div class="hero-note warn">{html.escape(st.session_state.notice)}</div>', unsafe_allow_html=True)
    elif not ready:
        st.markdown('<div class="hero-note">Add documents with the plus button or in Library, then ask a question.</div>', unsafe_allow_html=True)
    if not ready:
        _, mid, _ = st.columns([1.2, 1, 1.2])
        mid.button("Open Library", key="open_lib", on_click=go, args=("library",), use_container_width=True)
    show_flash()
    question = handle_input(text, files, audio)
    if question:
        if st.session_state.index is None and not might_need_media(question):
            st.warning("Add at least one document first, using the plus button or Library.")
        else:
            ask(question)
            st.rerun()
    elif files:
        st.rerun()


def show_flash() -> None:
    """Show an error left by the last answer. It has to outlive the rerun that follows an answer."""
    err = st.session_state.pop("chat_error", "")
    if err:
        st.error(err)


def chat_view(ready: bool) -> None:
    pending = st.session_state.pending
    with st.container(key="chatcard"):
        st.markdown(
            f'<div class="wd-head"><div class="wd-logo">{logo_svg("wd", 26)}</div>'
            f'<div><div class="wd-title">{WIDGET_TITLE}</div><div class="wd-sub">{WIDGET_SUB}</div></div></div>',
            unsafe_allow_html=True,
        )
        st.button("Close chat", key="close_chat", on_click=start_new_chat, help="Close this chat and start a new one")
        with st.chat_message("assistant"):
            st.markdown("Hello, how can I help you?")
        for m in msgs():
            render_message(m)
        live = st.container()

    show_flash()
    if st.session_state.notice:
        st.warning(st.session_state.notice)
        st.session_state.notice = ""
    text, files, audio = get_input("Chat here..", "ci_chat")
    question = handle_input(text, files, audio)
    if question and st.session_state.index is None and not might_need_media(question):
        st.warning("Add at least one document first, using the plus button or Library.")
        question = ""
    if question and not pending:
        st.session_state.pending = pending = question
    if pending:
        st.session_state.pending = None
        with live:
            answer(pending)
        st.rerun()
    elif files:
        st.rerun()


def answer(question: str) -> None:
    c = cfg()
    api_key = get_api_key()
    if not api_key:
        st.error("Connect your Groq API key first.")
        return

    history_msgs = [{"role": m["role"], "content": m["content"]} for m in msgs()]
    history = history_msgs[-c["turns"] * 2:] if c["turns"] else []
    model = MODELS[c["model_label"]]

    messages = msgs()
    messages.append({"role": "user", "content": question})
    if len(messages) == 1:
        conv()["title"] = question if len(question) <= 36 else question[:34].rstrip() + "..."
    conv()["ts"] = time.time()
    render_message(messages[-1])

    with st.chat_message("assistant"):
        try:
            client = get_client(api_key)
            has_index = st.session_state.index is not None
            plan = plan_request(client, question, history, has_index)
            if plan["images"] or plan["links"]:
                messages.append(media_answer(client, question, plan, history, model))
                return
            if not has_index:
                raise NeedsDocuments()
            t0 = time.perf_counter()
            with st.status("Searching documents", expanded=False) as status:
                query = condense_question(client, question, history) if c["rewrite"] else question
                hits = st.session_state.index.search(query, c["top_k"], c["mode"])
                search_s = time.perf_counter() - t0
                status.update(label=f"Found {len(hits)} relevant passage{'s' if len(hits) != 1 else ''}", state="complete")

            sources = [{"source": h["chunk"].source, "loc": h["chunk"].loc, "text": h["chunk"].text,
                        "relevance": h["relevance"]} for h in hits]
            meta = {"search_s": search_s, "gen_s": None, "model": model,
                    "query": query, "rewritten": query.strip().lower() != question.strip().lower()}

            if not hits:
                text = ("I could not find passages related to that question in the indexed documents. "
                        "Try rephrasing it with terms that appear in the files, or add more documents.")
                st.markdown(text)
                msg = {"role": "assistant", "content": text, "sources": [], "query": query, "meta": meta}
            else:
                prompt = build_messages(question, hits, history, c["strict"])
                slot = st.empty()
                text = ""
                t1 = time.perf_counter()
                for piece in stream_answer(client, model, prompt, c["temperature"], c["max_tokens"]):
                    text += piece
                    slot.markdown(render_answer(text, len(sources)) + " ▍", unsafe_allow_html=True)
                slot.markdown(render_answer(text, len(sources)), unsafe_allow_html=True)
                meta["gen_s"] = time.perf_counter() - t1
                msg = {"role": "assistant", "content": text, "sources": sources, "query": query, "meta": meta}
            show_supporting(msg)
            messages.append(msg)
        except NeedsDocuments:
            messages.pop()
            if not messages:
                conv()["title"] = "New chat"
            st.session_state.notice = NEEDS_DOCS_NOTICE
        except Exception as exc:
            messages.pop()  # drop the unanswered question so it can be retried
            if not messages:
                conv()["title"] = "New chat"
            st.session_state.chat_error = friendly_error(exc)  # shown after the rerun that follows an answer


def library_view() -> None:
    c = cfg()
    st.markdown('<div class="view-title">Library</div><div class="view-sub">Add the documents ZAY-G should answer from, then build the index. You can also attach files with the plus button in the message box.</div>', unsafe_allow_html=True)

    with st.container(key="panel_docs"):
        st.markdown('<div class="panel-h">Documents</div><div class="panel-p">PDF, DOCX, TXT, Markdown or CSV.</div>', unsafe_allow_html=True)
        uploads = st.file_uploader("Upload files", type=SUPPORTED_TYPES, accept_multiple_files=True,
                                   key=f"up_{st.session_state.up_gen}", label_visibility="collapsed")
        if uploads:
            add_docs(uploads)
            st.session_state.up_gen += 1
            st.rerun()

        def sync_sample() -> None:
            cfg()["use_sample"] = st.session_state["w_sample"]

        st.toggle("Include sample document", value=c["use_sample"], key="w_sample", on_change=sync_sample,
                  help="A short overview of RAG, useful for trying the app.")

        for name in list(st.session_state.docs):
            row, btn = st.columns([6, 1.4], vertical_alignment="center")
            kb = len(st.session_state.docs[name]) / 1024
            row.markdown(f'<div class="file-row"><span title="{html.escape(name)}">{html.escape(name)}</span><span>{kb:.1f} KB</span></div>', unsafe_allow_html=True)
            if btn.button("Remove", key=f"rm_{name}"):
                del st.session_state.docs[name]
                st.rerun()

    with st.container(key="panel_chunk"):
        st.markdown('<div class="panel-h">Chunking</div><div class="panel-p">How documents are split into searchable passages. Rebuild the index after changing these.</div>', unsafe_allow_html=True)

        def sync_chunk() -> None:
            cfg()["chunk_size"] = st.session_state["w_size"]
            cfg()["overlap"] = st.session_state["w_overlap"]

        a, b = st.columns(2)
        a.slider("Passage length (characters)", 300, 1600, c["chunk_size"], 50, key="w_size", on_change=sync_chunk)
        b.slider("Overlap (characters)", 0, 400, c["overlap"], 20, key="w_overlap", on_change=sync_chunk)

        sources = all_sources()
        if st.button("Build index", type="primary", disabled=not sources, use_container_width=True, key="build_idx"):
            bar = st.progress(0.0, text="Starting")
            ok = rebuild_index(bar)
            bar.empty()
            if ok:
                st.toast(f"Index ready: {len(st.session_state.index.chunks)} passages")
            st.rerun()
        if not sources:
            st.markdown('<div class="note">Add a document or switch on the sample document to enable indexing.</div>', unsafe_allow_html=True)

        if st.session_state.index is not None:
            if st.session_state.index_sig != signature():
                st.markdown('<div class="note warn">Documents or chunking changed. Rebuild the index to apply them.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="note ok">Index ready: {len(st.session_state.index.chunks)} passages from {len(st.session_state.index_summary)} document(s).</div>', unsafe_allow_html=True)
            rows = "".join(
                f'<div class="file-row"><span>{html.escape(r["name"])}</span><span>{r["passages"]} passages</span></div>'
                for r in st.session_state.index_summary
            )
            st.markdown(rows, unsafe_allow_html=True)
        for err in st.session_state.index_errors:
            st.markdown(f'<div class="note warn">{html.escape(err)}</div>', unsafe_allow_html=True)


def gees_view() -> None:
    c = cfg()
    st.markdown("<div class=\"view-title\">My Gee's</div><div class=\"view-sub\">Tune how ZAY-G searches your documents and writes its answers. Changes apply to your next question.</div>", unsafe_allow_html=True)

    def sync(field: str, widget: str):
        def inner() -> None:
            cfg()[field] = st.session_state[widget]
        return inner

    with st.container(key="panel_retrieval"):
        st.markdown('<div class="panel-h">Retrieval</div><div class="panel-p">Hybrid combines keyword and meaning-based search and is usually the most reliable.</div>', unsafe_allow_html=True)
        modes = ["Keyword"] + (["Semantic", "Hybrid"] if HAS_DENSE else [])
        mode = c["mode"] if c["mode"] in modes else modes[-1]
        a, b = st.columns(2)
        a.selectbox("Search method", modes, index=modes.index(mode), key="w_mode", on_change=sync("mode", "w_mode"))
        b.slider("Passages to use", 1, 10, c["top_k"], key="w_topk", on_change=sync("top_k", "w_topk"))
        if not HAS_DENSE:
            st.markdown('<div class="note">Install sentence-transformers to enable Semantic and Hybrid search.</div>', unsafe_allow_html=True)

    with st.container(key="panel_answering"):
        st.markdown('<div class="panel-h">Answering</div><div class="panel-p">Control how closely answers follow your documents.</div>', unsafe_allow_html=True)
        st.toggle("Answer only from documents", value=c["strict"], key="w_strict", on_change=sync("strict", "w_strict"),
                  help="When on, the model says so if the documents do not contain the answer.")
        st.toggle("Understand follow-up questions", value=c["rewrite"], key="w_rewrite", on_change=sync("rewrite", "w_rewrite"),
                  help="Rewrites a follow-up into a standalone search before retrieving.")

    with st.container(key="panel_generation"):
        st.markdown('<div class="panel-h">Generation</div><div class="panel-p">Model output settings. Choose the model from the menu at the top of the page.</div>', unsafe_allow_html=True)
        a, b, d = st.columns(3)
        a.slider("Creativity", 0.0, 1.0, c["temperature"], 0.05, key="w_temp", on_change=sync("temperature", "w_temp"))
        b.slider("Answer length (tokens)", 256, 4096, c["max_tokens"], 128, key="w_maxtok", on_change=sync("max_tokens", "w_maxtok"))
        d.slider("Turns remembered", 0, 10, c["turns"], key="w_turns", on_change=sync("turns", "w_turns"))


def projects_view() -> None:
    convs = [c for c in st.session_state.convs.values() if c["messages"]]
    questions = sum(1 for c in convs for m in c["messages"] if m["role"] == "user")
    idx = st.session_state.index
    st.markdown('<div class="view-title">Projects</div><div class="view-sub">An overview of your workspace: indexed knowledge, conversations and exports.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="stat-grid">'
        f'<div class="stat"><b>{len(st.session_state.index_summary) if idx else 0}</b><span>Indexed documents</span></div>'
        f'<div class="stat"><b>{len(idx.chunks) if idx else 0}</b><span>Searchable passages</span></div>'
        f'<div class="stat"><b>{len(convs)}</b><span>Conversations</span></div>'
        f'<div class="stat"><b>{questions}</b><span>Questions asked</span></div></div>',
        unsafe_allow_html=True,
    )
    with st.container(key="panel_export"):
        st.markdown('<div class="panel-h">Export</div><div class="panel-p">Download every conversation, with its sources, as one Markdown file.</div>', unsafe_allow_html=True)
        st.download_button("Export all conversations", export_markdown(convs) if convs else "", file_name="zayg_all_conversations.md",
                           mime="text/markdown", disabled=not convs, key="export_all")


def main() -> None:
    st.set_page_config(page_title=f"{APP_NAME} | Document Q&A", layout="wide", initial_sidebar_state="expanded")
    st.markdown(build_css(), unsafe_allow_html=True)
    init_state()

    if Groq is None:
        st.error("The groq package is not installed. Run: pip install groq")
        st.stop()

    connected = bool(get_api_key())
    sidebar()
    topbar()

    if not connected:
        connect_view()
        return

    view = st.session_state.view
    ready = st.session_state.index is not None
    if view == "library":
        library_view()
    elif view == "gees":
        gees_view()
    elif view == "projects":
        projects_view()
    elif msgs() or st.session_state.pending:
        chat_view(ready)
    else:
        landing(ready)


if __name__ == "__main__":
    main()