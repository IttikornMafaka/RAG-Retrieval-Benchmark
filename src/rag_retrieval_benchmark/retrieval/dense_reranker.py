import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from .dense import search_dense
from .reranker import rerank

def search_dense_reranked(model:SentenceTransformer,reranker:CrossEncoder,document_embeddings:np.ndarray,document_ids:list[str],documents_by_id:list[str,str],query:str,candidate_k:int=100,top_k:int=10) -> list[tuple[str,float]] :
    """Retrieve candidates with Dense Search and rerank them."""
    candidates = search_dense(model,document_embeddings,document_ids,query,top_k=candidate_k)
    
    return rerank(reranker,query,candidates,documents_by_id,top_k=top_k)