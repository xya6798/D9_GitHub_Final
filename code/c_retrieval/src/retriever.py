import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


MODEL_ID = "intfloat/e5-large-v2"
INDEX_VERSION = 1
TEXT_FIELDS = ("chunk_id", "text", "title", "org")


def load_corpus(path: Path) -> tuple[list[dict], str]:
    """Read the JSONL in file order and hash the same bytes used for indexing."""
    rows = []
    seen_ids = set()
    digest = hashlib.sha256()
    with path.open("rb") as corpus:
        for line_number, line in enumerate(corpus, start=1):
            digest.update(line)
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"{location}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            for field in TEXT_FIELDS:
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{location}: {field} must be a nonempty string")
            if type(row.get("year")) is not int:
                raise ValueError(f"{location}: year must be an integer")
            chunk_id = row["chunk_id"]
            if chunk_id in seen_ids:
                raise ValueError(f"{location}: duplicate chunk_id {chunk_id!r}")
            seen_ids.add(chunk_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no passages found")
    return rows, digest.hexdigest()


class E5Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = os.environ.get("E5_DEVICE", "cpu")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("E5_DEVICE must be cpu or cuda.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("E5_DEVICE=cuda, but PyTorch cannot access a GPU.")
        print(f"E5 device: {self.device}", file=sys.stderr, flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModel.from_pretrained(MODEL_ID).to(self.device).eval()

    def encode(
        self, texts: str | list[str], *, batch_size: int = 8, show_progress_bar: bool = False
    ) -> np.ndarray:
        from tqdm.auto import tqdm

        single_text = isinstance(texts, str)
        items = [texts] if single_text else texts
        batches = range(0, len(items), batch_size)
        vectors = []
        with self.torch.inference_mode():
            for start in tqdm(batches, desc="Encoding E5 passages", disable=not show_progress_bar):
                tokens = self.tokenizer(
                    items[start : start + batch_size],
                    max_length=512,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                normalized = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(normalized.float().cpu().numpy())
        embeddings = np.concatenate(vectors)
        return embeddings[0] if single_text else embeddings


def build_index(corpus_path: Path, index_dir: Path, batch_size: int) -> dict:
    rows, corpus_hash = load_corpus(corpus_path)
    model = E5Encoder()
    embeddings = model.encode(
        [f"passage: {row['text']}" for row in rows],
        batch_size=batch_size,
        show_progress_bar=True,
    )
    metadata = {
        "index_version": INDEX_VERSION,
        "embedding_model": MODEL_ID,
        "corpus_sha256": corpus_hash,
        "chunk_count": len(rows),
        "dimension": embeddings.shape[1],
        "vector_file": f"embeddings-{corpus_hash}.npy",
    }

    index_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=index_dir) as work_dir:
        temporary = Path(work_dir)
        vector_path = temporary / metadata["vector_file"]
        meta_path = temporary / "index_meta.json"
        np.save(vector_path, embeddings, allow_pickle=False)
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        vector_path.replace(index_dir / vector_path.name)
        meta_path.replace(index_dir / meta_path.name)
    return metadata


class Retriever:
    def __init__(self, corpus_path: Path, index_dir: Path):
        self.rows, corpus_hash = load_corpus(corpus_path)
        meta_path = index_dir / "index_meta.json"
        if not meta_path.is_file():
            raise ValueError(f"No index at {meta_path}. Run with --build-index first.")

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        vector_file = f"embeddings-{corpus_hash}.npy"
        expected = {
            "index_version": INDEX_VERSION,
            "embedding_model": MODEL_ID,
            "corpus_sha256": corpus_hash,
            "chunk_count": len(self.rows),
            "vector_file": vector_file,
        }
        if not isinstance(metadata, dict) or any(
            metadata.get(field) != value for field, value in expected.items()
        ):
            raise ValueError("Index does not match this corpus or model. Run --build-index again.")

        self.embeddings = np.load(index_dir / vector_file, mmap_mode="r", allow_pickle=False)
        if self.embeddings.shape != (len(self.rows), metadata.get("dimension")):
            raise ValueError("Index dimensions do not match the metadata. Run --build-index again.")
        self.years = np.array([row["year"] for row in self.rows])
        self.model = E5Encoder()

    def retrieve(self, query: str, top_k: int = 10, year_from: int | None = None) -> list[dict]:
        if not query.strip():
            raise ValueError("Query must not be blank.")
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if year_from is None:
            candidates = np.arange(len(self.rows))
        else:
            candidates = np.flatnonzero(self.years >= year_from)
        if candidates.size == 0:
            return []

        query_vector = self.model.encode(f"query: {query.strip()}")
        scores = self.embeddings @ query_vector
        order = np.argsort(-scores[candidates], kind="stable")[:top_k]
        results = []
        for index in candidates[order]:
            row = self.rows[index]
            results.append(
                {
                    "chunk_id": row["chunk_id"],
                    "text": row["text"],
                    "year": row["year"],
                    "title": row["title"],
                    "org": row["org"],
                    "source_url": row.get("source_url"),
                    "version_role": row.get("version_role"),
                    "score": float(scores[index]),
                }
            )
        return results
