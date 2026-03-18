from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings

def load_faiss(local_model_path, index_path):
    try:
        embeddings = SentenceTransformerEmbeddings(model_name=local_model_path)
        retriever = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True).as_retriever()
        print("FAISS 向量数据库加载成功")
        return retriever
    except Exception as e:
        print(f"加载 FAISS 向量数据库失败: {e}")
        return None
