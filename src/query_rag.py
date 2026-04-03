from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama

# Cargar embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Cargar índice FAISS
vectorstore = FAISS.load_local("data/processed/faiss_index", embeddings, allow_dangerous_deserialization=True)

# Inicializar modelo local
llm = ChatOllama(model="mistral")

def ask_question(query):
    # Buscar documentos relevantes
    docs = vectorstore.similarity_search(query, k=1)

    # Construir contexto
    context = "\n\n".join([doc.page_content for doc in docs])

    # Prompt
    prompt = f"""
    Answer the question based only on the context below.

    Context:
    {context}

    Question: {query}
    """

    # Generar respuesta
    response = llm.invoke(prompt)

    return response.content


if __name__ == "__main__":
    while True:
        query = input("\nAsk a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        answer = ask_question(query)
        print("\n🤖 Answer:\n", answer)