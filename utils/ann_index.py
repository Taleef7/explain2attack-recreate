import numpy as np
from typing import Tuple

try:
    import faiss  # type: ignore  # Prefer faiss-gpu on Colab, faiss-cpu on Windows
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False

try:
    from annoy import AnnoyIndex  # type: ignore
    _HAS_ANNOY = True
except Exception:
    _HAS_ANNOY = False


class NearestNeighborsIndex:
    """
    Cosine-similarity ANN over dense vectors.
    - backend='faiss': IndexFlatIP over L2-normalized vectors
    - backend='annoy': Annoy angular distance (approx cosine)
    - backend='none': linear scan
    """

    def __init__(self, vectors: np.ndarray, backend: str = 'faiss'):
        assert vectors.ndim == 2, 'vectors must be [N, D]'
        self.vectors = self._normalize(vectors.astype(np.float32))
        self.d = self.vectors.shape[1]
        if backend == 'faiss' and _HAS_FAISS:
            self.backend = 'faiss'
            self.index = faiss.IndexFlatIP(self.d)
            self.index.add(self.vectors)
        elif backend == 'annoy' and _HAS_ANNOY:
            self.backend = 'annoy'
            self.index = AnnoyIndex(self.d, metric='angular')
            for i, v in enumerate(self.vectors):
                self.index.add_item(i, v.tolist())
            self.index.build(50)
        else:
            self.backend = 'none'
            self.index = None

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        return x / n

    def query(self, q: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.atleast_2d(q.astype(np.float32))
        q = self._normalize(q)
        if self.backend == 'faiss':
            D, I = self.index.search(q, k)
            return I, D
        elif self.backend == 'annoy':
            idxs = []
            sims = []
            for row in q:
                ids, dists = self.index.get_nns_by_vector(row.tolist(), k, include_distances=True)
                # Annoy returns distances; convert to cosine-like similarity proxy
                ids = np.array(ids, dtype=int)
                sims_row = 1.0 - (np.array(dists, dtype=np.float32) / 2.0)
                idxs.append(ids)
                sims.append(sims_row)
            return np.stack(idxs, 0), np.stack(sims, 0)
        else:
            sims = self.vectors @ q.T  # [N,B]
            I = np.argsort(-sims, axis=0)[:k].T
            D = np.take_along_axis(sims.T, I, axis=1)
            return I, D
