from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import FakeEmbeddings
import os
import re

class DocumentProcessor:
    def __init__(self, persist_directory="d:/作业/backend/faiss_db"):
        self.persist_directory = persist_directory
        self.embeddings = FakeEmbeddings(size=384)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""]
        )
        self.vector_store = None

    def load_document(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".txt" or ext == ".md":
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {ext}")
        return loader.load()

    def split_documents(self, documents):
        return self.text_splitter.split_documents(documents)

    def create_vector_store(self, documents):
        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )

        if not os.path.exists(self.persist_directory):
            os.makedirs(self.persist_directory)
        self.vector_store.save_local(self.persist_directory)
        return self.vector_store

    def add_documents(self, documents):
        if self.vector_store is None:
            if os.path.exists(self.persist_directory):
                try:
                    self.vector_store = FAISS.load_local(
                        self.persist_directory,
                        self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                except:
                    return self.create_vector_store(documents)
            else:
                return self.create_vector_store(documents)
        else:
            self.vector_store.add_documents(documents)
        self.vector_store.save_local(self.persist_directory)

    def get_retriever(self, k=6):
        if self.vector_store is None:
            if os.path.exists(self.persist_directory):
                try:
                    self.vector_store = FAISS.load_local(
                        self.persist_directory,
                        self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                except:
                    return None
            if self.vector_store is None:
                return None

        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )

    def similarity_search(self, query, k=6):
        if self.vector_store is None:
            return []
        return self.vector_store.similarity_search(query, k=k)

    def delete_vector_store(self):
        if os.path.exists(self.persist_directory):
            import shutil
            shutil.rmtree(self.persist_directory)
            self.vector_store = None
            print(f"Vector store deleted: {self.persist_directory}")