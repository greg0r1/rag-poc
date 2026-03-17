from langchain_core.retrievers import BaseRetriever
from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


PROMPT_TEMPLATE = """
Tu es un assistant expert. Réponds uniquement à partir du contexte fourni.
Si la réponse n'est pas dans le contexte, dis-le clairement.

Contexte :
{context}

Question : {question}

Réponse :
"""


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


class RAGChain:
    def __init__(self, llm: BaseLanguageModel, retriever: BaseRetriever):
        prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["context", "question"],
        )

        # LCEL — nouvelle syntaxe LangChain moderne
        self.chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough(),
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        self.retriever = retriever

    def ask(self, question: str) -> dict:
        answer = self.chain.invoke(question)
        docs = self.retriever.invoke(question)
        return {
            "answer": answer,
            "sources": [doc.metadata for doc in docs],
        }