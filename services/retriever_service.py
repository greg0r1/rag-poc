from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.retrievers import BaseRetriever


class RetrieverService:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=FastEmbedEmbeddings(),
        )

    def get_retriever(self, k: int = 4) -> BaseRetriever:
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )