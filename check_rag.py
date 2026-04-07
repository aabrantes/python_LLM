# check_rag.py
from rag_local import get_embedding_function, get_or_create_vector_store, load_documents, split_documents

def diagnose():
    print("🔍 Diagnóstico RAG...")
    
    # 1. Verifica chunks
    docs = load_documents()
    chunks = split_documents(docs)
    print(f"✓ {len(chunks)} chunks gerados")
    
    # 2. Verifica embeddings
    emb = get_embedding_function()
    sample_vec = emb.embed_query("teste")
    print(f"✓ Embedding gerado: {len(sample_vec)} dimensões")
    
    # 3. Verifica retriever
    vs = get_or_create_vector_store(chunks, emb)
    results = vs.similarity_search("desinformação", k=3)
    print(f"✓ Recuperação: {len(results)} docs encontrados")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] {r.page_content[:150]}...")
    
    print("\n✅ Sistema pronto para uso!")

if __name__ == "__main__":
    diagnose()