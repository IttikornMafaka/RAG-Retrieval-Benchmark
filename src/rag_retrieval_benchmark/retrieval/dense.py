import numpy as np 
from sentence_transformers import SentenceTransformer

# Dense Retrieval

def search_dense(model:SentenceTransformer,document_enbedding:np.ndarray,document_ids:list[str],query:str,top_k:int =10) -> list[tuple[str,float]] : 
    """Return document IDs and cosine similarity scores in ranked order."""
    if len(document_ids) != len(document_enbedding) : 
        raise ValueError("Each document embedding must have a matching ID.") 
    
    if top_k<=0 or not document_ids : 
        return []
    # BGE SMALL + Embedding
    query_embedding = model.encode(query,convert_to_numpy=True,normalize_embeddings=True)
    # Cosine Similarity
    scores = document_enbedding @ query_embedding
    # Top K 
    top_positions = np.argsort(-scores,kind="stable")[:top_k]
    
    return [(document_ids[i], float(scores[i])) for i in top_positions]