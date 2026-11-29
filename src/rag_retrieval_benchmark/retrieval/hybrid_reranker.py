import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .bm25 import search_bm25
from .dense import search_dense
from .hybrid import reciprocal_rank_fusion
from .reranker import rerank

def search_hybrid_reranked(model:SentenceTransformer,reranker:CrossEncoder,bm25:BM25Okapi,document_embeddings:np.ndarray,document_ids:list[str],documents_by_id:dict[str,str],query:str,candidate_k:int=100,top_k:int=10,rrf_k=60) -> list[tuple[str,float]] :
    """Retrieve with Dense and BM25, fuse their rankings, and rerank."""
    dense_results = search_dense(model, document_embeddings, document_ids, query, top_k=candidate_k)
    bm25_results = search_bm25(bm25, document_ids, query, top_k=candidate_k)
    candidates = reciprocal_rank_fusion(dense_results, bm25_results, top_k=candidate_k, rrf_k=rrf_k)
    return rerank(reranker, query, candidates, documents_by_id, top_k=top_k)