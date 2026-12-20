"""TF-IDF fallback index; Chroma and dense embeddings are not available in this environment."""
from app.support import get_retriever
r=get_retriever();assert len(r.docs)==18
print('TF-IDF in-memory index',len(r.docs),'docs','vocabulary',len(r.vectorizer.vocabulary_))
