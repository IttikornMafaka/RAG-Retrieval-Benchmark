from sentence_transformers import CrossEncoder

def rerank(model:CrossEncoder,query:str,candidate:list[tuple[str,float]],documnents_by_id:dict[str,str],top_k:int=10,) -> list[tuple[str,float]] :
    """Score candidate documents against the query and return the top results."""
    if not candidate or top_k <= 0 :
        return []
    
    document_ids = [document_id for document_id,_ in candidate]
    pairs = [(query,documnents_by_id[document_id]) for document_id in document_ids]
    scores = model.predict(pairs,show_progress_bar=True)
    
    ranked_results = [(document_id,float(score)) for document_id,score in zip(document_ids,scores,strict=True)]
    ranked_results.sort(key=lambda result:result[1],reverse=True)
    return ranked_results[:top_k] 
    