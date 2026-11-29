# Indexing
import numpy as np
from sentence_transformers import SentenceTransformer

def build_dense_index(model:SentenceTransformer,document_texts:list[str]) ->np.ndarray : 
    """Encode document texts as normalized vectors in input order."""
    return model.encode(document_texts,batch_size=32,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=True)