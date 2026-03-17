from langchain_groq import ChatGroq
from langchain_core.language_models import BaseLanguageModel


class LLMService:
    def __init__(self, model: str = "llama-3.3-70b-versatile", temperature: float = 0.0):
        self.llm = ChatGroq(model=model, temperature=temperature)

    def get_llm(self) -> BaseLanguageModel:
        return self.llm