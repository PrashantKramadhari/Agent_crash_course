from typing import List, Any, Optional
from minsearch import Index, VectorSearch
from tqdm.auto import tqdm
import numpy as np
from sentence_transformers import SentenceTransformer

class SearchEngine:
    def __init__(self, model_name: str = 'multi-qa-distilbert-cos-v1'):
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.index = None
        self.vindex = None

    def fit(self, documents: List[dict], text_fields: List[str] = ["question", "content"]):
        self.documents = documents
        
        # Text Index
        self.index = Index(
            text_fields=text_fields,
            keyword_fields=[]
        )
        self.index.fit(self.documents)
        
        # Vector Index
        faq_embeddings = []
        for d in tqdm(self.documents, desc="Embedding documents"):
            # Combine text fields for embedding
            text = " ".join([d.get(field, "") for field in text_fields])
            v = self.model.encode(text)
            faq_embeddings.append(v)

        self.faq_embeddings = np.array(faq_embeddings)
        self.vindex = VectorSearch()
        self.vindex.fit(self.faq_embeddings, self.documents)

    def text_search(self, query: str, num_results: int = 5) -> List[dict]:
        if not self.index:
            return []
        return self.index.search(query, num_results=num_results)

    def vector_search(self, query: str, num_results: int = 5) -> List[dict]:
        if not self.vindex:
            return []
        q = self.model.encode(query)
        return self.vindex.search(q, num_results=num_results)

    def hybrid_search(self, query: str, num_results: int = 5) -> List[dict]:
        t_results = self.text_search(query, num_results=num_results)
        v_results = self.vector_search(query, num_results=num_results)
        
        # Combine and deduplicate
        seen_ids = set()
        combined = []
        for r in t_results + v_results:
            # Using filename + start/section as a unique ID if available, else just content hash
            r_id = r.get('filename', '') + str(r.get('start', '')) + r.get('section', '')
            if not r_id:
                r_id = hash(str(r))
            
            if r_id not in seen_ids:
                seen_ids.add(r_id)
                combined.append(r)
        
        return combined[:num_results]

# Global instance for easy access (singleton-like)
_engine: Optional[SearchEngine] = None

def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine()
    return _engine

def initialize_search(documents: List[dict], filter_pattern: Optional[str] = 'data-engineering'):
    """
    Initialize the global search engine with documents.
    By default, it filters for 'data-engineering' in filename as per original code.
    """
    engine = get_engine()
    
    filtered_docs = documents
    if filter_pattern:
        filtered_docs = [d for d in documents if filter_pattern in d.get('filename', '')]
    
    engine.fit(filtered_docs)

# Tool functions for the Agent
def text_search(query: str) -> List[dict]:
    """
    Search for relevant information using keyword-based text search.
    Best for finding specific terms or exact matches.
    """
    return get_engine().text_search(query)

def vector_search(query: str) -> List[dict]:
    """
    Search for relevant information using semantic vector search.
    Best for finding conceptually related information even if keywords don't match.
    """
    return get_engine().vector_search(query)

def hybrid_search(query: str) -> List[dict]:
    """
    Search for relevant information using a combination of text and vector search.
    Provides the most comprehensive results.
    """
    return get_engine().hybrid_search(query)
