from annotated_types import doc
from dotenv import load_dotenv
import os

from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Cargar variables de entorno
load_dotenv()

# Embeddings (los mismos que usaste)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Cargar vectorstore
vectorstore = FAISS.load_local(
    "data/processed/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# Inicializar modelo OpenAI
llm = ChatOpenAI(model="gpt-4o-mini")  # barato y suficiente

def ask_question(query):
    docs = vectorstore.similarity_search(query, k=4)

    context = ""
    sources = []

    for i, doc in enumerate(docs):
        source_name = doc.metadata.get("source", "Unknown").split("/")[-1]
        context += f"\n\nSource ({source_name}):\n{doc.page_content}"
        sources.append(doc.metadata.get("source", "Unknown"))

    prompt = f"""
    You are an expert in environmental science, with a focus on New Zealand ecosystems, especially Fiordland.

    Answer the question based only on the context below.

    - Be clear and concise
    - Use structured explanations
    - Prioritize information related to Fiordland and New Zealand when available
    - When possible, mention specific species, examples, or real entities instead of only categories or numbers
    - If the answer is not in the context, say "I don't know"
    - ALWAYS reference the source names explicitly (e.g., IPCC_AR6_WGI_SPM.pdf)
    - Avoid repeating the same source multiple times unnecessarily

    Context:
    {context}

    Question: {query}
    """

    response = llm.invoke(prompt)

    return response.content, sources


if __name__ == "__main__":
    while True:
        query = input("\nAsk a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        answer, sources = ask_question(query)        
        unique_sources = list(set(sources))
        
        print("\n🤖 Answer:\n", answer)
        print("\n📚 Sources:")
        for s in unique_sources:
            print("-", s)