import re

# Algorithm Okapi BM25 มาใช้สำหรับค้นหาและจัดอันดับเอกสารตามความเกี่ยวข้องกับ Query โดยอาศัยคำศัพท์ (Keyword-based Retrieval)
from rank_bm25 import BM25Okapi

# tokenize() แบบ regex คือ ฟังก์ชันที่เราเขียนเพื่อแบ่งข้อความออกเป็นคำตามรูปแบบที่กำหนด คำที่แบ่งออกมาแต่ละตัวเรียกว่า token
def tokenize(text:str) -> list[str] : 
    ''' 
    Regular Expression (Regex) \b\w+\b 
    \b ขอบเขตของคำ (Word Boundary) 
    \w ตัวอักษร ตัวเลข หรือ underscore 	
    + พบตั้งแต่ 1 ตัวขึ้นไป 
    \b	ขอบเขตสิ้นสุดของคำ
    '''
    return re.findall(r"\b\w+\b", text.lower()) # ใช้ตัวนี้ดีกว่า split เพราะจะไม่เอาเครื่องหมาย
    

# สร้าง Sparse Index
def build_sparse_index(document_texts:list[str]) -> BM25Okapi : 
    """Build a BM25 index from document texts in their input order."""
    tokenized_document = [tokenize(text)for text in document_texts] 
    return BM25Okapi(tokenized_document)