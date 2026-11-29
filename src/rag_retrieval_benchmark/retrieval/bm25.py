from rank_bm25 import BM25Okapi
from ..indexing.sparse_index import tokenize

# Keyword Scoring

def search_bm25(index:BM25Okapi,document_ids:list[str],query:str,top_k:int=5) -> list[tuple[str,float]] : 
    """Return document IDs and BM25 scores in descending score order."""
    scores = index.get_scores(tokenize(query))
    top_positions = (-scores).argsort(kind="stable")[:top_k] # เรียงคะแนนจากน้อยไปมาก
    
    return [(document_ids[i],float(scores[i])) for i in top_positions]