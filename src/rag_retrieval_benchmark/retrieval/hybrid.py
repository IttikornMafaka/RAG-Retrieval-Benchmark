# นำผลลัพธ์จาก Dense Retrieval และ BM25 Retrieval มารวมกันโดยใช้อันดับ (Rank) แทนคะแนนดิบ แล้วจัดอันดับเอกสารใหม่ด้วย RRF Score

def reciprocal_rank_fusion(dense_result:list[tuple[str,float]],bm25_result:list[tuple[str,float]],top_k:int=10,rrf_k:int=60) -> list[tuple[str,float]] : 
    """Fuse two ranked result lists using reciprocal rank fusion."""
    if top_k <= 0 :
        return []
    if rrf_k <= 0 : 
        raise ValueError("rrf_k must be positive")
    
    fused_score : dict[str,float] = {}
    # Loop ผ่าน Retrieval ทั้งสองประเภท
    for ranking in (dense_result,bm25_result) :  
        seen:set[str] = set()
        # ดึงอันดับของ Document
        for rank,(document_id,_) in enumerate(ranking,start=1) : 
            # ป้องกัน Document ซ้ำ
            if document_id in seen : 
                continue
            seen.add(document_id)
            # Calculate RRF Score
            fused_score[document_id] = (fused_score.get(document_id,0.0)+1 / (rrf_k+rank))
            
    return sorted(fused_score.items(),key =lambda result : (-result[1],result[0]),)[:top_k]
