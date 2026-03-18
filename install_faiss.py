import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from sentence_transformers import SentenceTransformer


def process_pdfs_to_faiss(folder_path, output_path, model_path, chunk_size=1024, chunk_overlap=200):
    """
    从文件夹加载 PDF 文件，提取文本，生成向量表示，并将结果存储到 FAISS 数据库。

    参数:
        folder_path (str): 包含 PDF 文件的文件夹路径。
        output_path (str): 保存 FAISS 数据库的文件夹路径。
        model_path (str): 嵌入模型的本地路径。
        chunk_size (int): 文本分割的块大小。
        chunk_overlap (int): 文本分割时的重叠长度。
    """
    # 初始化文本分割器
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # 存储所有文档的分割结果
    all_documents = []

    # 遍历文件夹中的 PDF 文件
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):  # 只处理 PDF 文件
            file_path = os.path.join(folder_path, filename)
            try:
                # 加载 PDF 文件
                loader = PyPDFLoader(file_path)
                text_result = loader.load()

                # 分割每一页的内容
                for page in text_result:
                    if page.page_content.strip():  # 跳过空白页
                        documents = text_splitter.split_text(page.page_content)
                        all_documents.extend(documents)
                print(f"Processed file: {filename}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    print(f"整体文档数量: {len(all_documents)}")

    # 初始化嵌入模型（从本地路径加载）
    embeddings = SentenceTransformerEmbeddings(model_name=model_path)

    # 创建 FAISS 向量数据库
    vectorDB = FAISS.from_texts(texts=all_documents, embedding=embeddings)

    # 保存向量数据库到本地
    vectorDB.save_local(output_path)
    print(f"FAISS 保存到本地: {output_path}")


# 使用示例
if __name__ == "__main__":
    # 指定输入和输出路径
    folder_path = "D:\\RAG\\zhishi"  # 替换为实际文件夹路径
    output_path = "../faiss_index2"  # 替换为实际保存路径
    local_model_path = r"C:\Users\86157\.cache\huggingface\hub\models--BAAI--bge-large-zh-v1.5\snapshots\79e7739b6ab944e86d6171e44d24c997fc1e0116"

    # 调用函数
    process_pdfs_to_faiss(folder_path, output_path, model_path=local_model_path)
