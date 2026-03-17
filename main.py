import os
from dotenv import load_dotenv
from services.ingestion_service import IngestionService
from services.retriever_service import RetrieverService
from services.llm_service import LLMService
from services.rag_chain import RAGChain

load_dotenv()

PDF_PATH = "document.pdf"
DB_PATH = "./chroma_db"


def main():
    if not os.path.exists(DB_PATH):
        print("📥 Première ingestion du PDF...")
        IngestionService(persist_directory=DB_PATH).ingest(PDF_PATH)

    retriever = RetrieverService(persist_directory=DB_PATH).get_retriever(k=4)
    llm = LLMService(model="llama-3.3-70b-versatile").get_llm()
    chain = RAGChain(llm=llm, retriever=retriever)

    print("\n🤖 Chatbot RAG prêt (Groq). Tape 'exit' pour quitter.\n")
    while True:
        question = input("Tu > ").strip()
        if not question:
            continue
        if question.lower() == "exit":
            break

        response = chain.ask(question)
        print(f"\n🔍 Réponse : {response['answer']}")
        print(f"📄 Sources  : {response['sources']}\n")


if __name__ == "__main__":
    main()