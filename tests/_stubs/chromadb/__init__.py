"""Minimal chromadb stand-in for tests (no real similarity search)."""
__hestia_stub__ = True

class Collection:
    """Collection."""
    def __init__(self, name, metadata=None):
        """Initialise the instance.

        Args:
            name: Name to use.
            metadata: The metadata. Optional.
        """
        self.name = name; self.metadata = metadata
        self._ids = []; self._docs = []; self._metas = []; self._embs = []
    def count(self): 
        """Count the ``Collection``.

        Returns:
            The computed value.
        """
        return len(self._ids)
    def add(self, ids, documents, metadatas, embeddings):
        """Add the ``Collection``.

        Args:
            ids: The ids.
            documents: The documents.
            metadatas: The metadatas.
            embeddings: Embedding vectors.
        """
        for i, d, m, e in zip(ids, documents, metadatas, embeddings):
            if i in self._ids: continue
            self._ids.append(i); self._docs.append(d)
            self._metas.append(m); self._embs.append(e)
    def get(self, where=None, include=None, limit=None):
        """Return the value.

        Args:
            where: The where. Optional.
            include: Whether to include. Optional.
            limit: Maximum number of items to return. Optional.

        Returns:
            The requested value.
        """
        idxs = list(range(len(self._ids)))
        if where: idxs = [i for i in idxs if _match_where(self._metas[i], where)]
        if limit: idxs = idxs[:limit]
        result = {'ids': [self._ids[i] for i in idxs]}
        if include:
            if 'documents' in include: result['documents'] = [self._docs[i] for i in idxs]
            if 'metadatas' in include: result['metadatas'] = [self._metas[i] for i in idxs]
        return result
    def query(self, query_embeddings, n_results, where=None, include=None):
        """Query the ``Collection``.

        Args:
            query_embeddings: The query embeddings.
            n_results: Number of results.
            where: The where. Optional.
            include: Whether to include. Optional.

        Returns:
            The requested value.
        """
        idxs = list(range(len(self._ids)))
        if where: idxs = [i for i in idxs if _match_where(self._metas[i], where)]
        qe = query_embeddings[0]
        def dist(i):
            """Stand-in for ``dist`` used by ``query``.

            Args:
                i: The i.

            Returns:
                The dist.
            """
            e = self._embs[i]
            return sum((a - b) ** 2 for a, b in zip(qe, e)) ** 0.5
        idxs.sort(key=dist); idxs = idxs[:n_results]
        return {'documents': [[self._docs[i] for i in idxs]],
                'metadatas': [[self._metas[i] for i in idxs]],
                'distances': [[dist(i) for i in idxs]]}
def _match_where(meta, where):
    """Match where.

    Args:
        meta: The meta.
        where: The where.

    Returns:
        The result of match where.
    """
    if '$and' in where: return all(_match_where(meta, c) for c in where['$and'])
    for k, v in where.items():
        if isinstance(v, dict):
            if set(v) != {"$eq"}:
                raise NotImplementedError(v)
            v = v["$eq"]
        if meta.get(k) != v:
            return False
    return True
class _Client:
    """Client."""
    def __init__(self, path):
        """Initialise the instance.

        Args:
            path: Filesystem path to work on.
        """
        self.path = path; self._collections = {}
    def get_or_create_collection(self, name, metadata=None):
        """Return the or create collection.

        Args:
            name: Name to use.
            metadata: The metadata. Optional.

        Returns:
            The or create collection.
        """
        if name not in self._collections:
            self._collections[name] = Collection(name, metadata)
        return self._collections[name]
    def delete_collection(self, name): 
        """Delete collection.

        Args:
            name: Name to use.
        """
        self._collections.pop(name, None)
def PersistentClient(path): 
    """Return the persistent client.

    Args:
        path: Filesystem path to work on.

    Returns:
        The persistent client.
    """
    return _Client(path)
