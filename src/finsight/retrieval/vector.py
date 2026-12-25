"""Dense vector search with sentence-transformers embeddings stored in Chroma."""
from __future__ import annotations


class VectorIndex:
    COLLECTION = "filings"

    def __init__(self, cfg: dict):
        import chromadb
        from chromadb.utils import embedding_functions

        self.client = chromadb.PersistentClient(path=str(cfg["paths"]["index"]))
        self.embed = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=cfg["retrieval"]["embedding_model"])

    def build(self, chunks: list[dict], batch: int = 256) -> None:
        try:
            self.client.delete_collection(self.COLLECTION)
        except Exception:
            pass
        col = self.client.create_collection(self.COLLECTION, embedding_function=self.embed,
                                            metadata={"hnsw:space": "cosine"})
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            col.add(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                    metadatas=[self._meta(c) for c in part])

    @staticmethod
    def _meta(c: dict) -> dict:
        return {"company": c["company"], "fiscal_year": c["fiscal_year"], "page": c["page"], "section": c["section"]}

    def update_metadata(self, chunks: list[dict], batch: int = 500) -> None:
        """Change labels without re-embedding (the text and ids must be unchanged)."""
        col = self.client.get_collection(self.COLLECTION, embedding_function=self.embed)
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            col.update(ids=[c["id"] for c in part], metadatas=[self._meta(c) for c in part])

    def search(self, query: str, k: int, where: dict | None = None) -> list[tuple[str, float]]:
        col = self.client.get_collection(self.COLLECTION, embedding_function=self.embed)
        res = col.query(query_texts=[query], n_results=k, where=where or None)
        return [(cid, 1 - dist) for cid, dist in zip(res["ids"][0], res["distances"][0])]
