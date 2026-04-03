# 🌱 Environmental RAG System — Fiordland (New Zealand)

## Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system to answer environmental science questions using real-world data.

The system focuses on New Zealand ecosystems, particularly Fiordland, combining climate reports, biodiversity data, conservation plans, and tourism impact studies. Instead of relying on generic model knowledge, answers are grounded in retrieved documents.

The goal is to demonstrate how AI can support understanding of environmental challenges and decision-making in sustainability contexts.

---

## How it works

The system follows a standard RAG pipeline:

1. **Data ingestion**

   * PDFs (IPCC, NZ climate reports, Fiordland conservation documents)
   * Text extraction and preprocessing

2. **Chunking**

   * Documents are split into smaller overlapping chunks for better retrieval

3. **Embeddings**

   * Each chunk is converted into a vector representation (HuggingFace embeddings)

4. **Vector store (FAISS)**

   * Embeddings are indexed for similarity search

5. **Retrieval**

   * Given a query, the system retrieves the top-k most relevant chunks

6. **Generation (LLM)**

   * The retrieved context is passed to an LLM to generate a grounded answer

---

## Example Queries

* What are the main conservation challenges in Fiordland?
* How does tourism impact ecosystems in Fiordland?
* How is climate change affecting Fiordland?
* What conservation strategies are used in Fiordland?

### Example

**Question:**
How does tourism impact ecosystems in Fiordland?

**Answer (excerpt):**  
Tourism impacts ecosystems in Fiordland through ecological disturbance, pressure on wildlife, and increased demand for resources such as water and infrastructure. While tourism can negatively affect forest health and species behavior, some operators also contribute to conservation efforts, highlighting the need for balanced management strategies.

---

## Key Features

* Domain-specific RAG (environmental science, NZ focus)
* Grounded answers based on real documents
* Source citation included in responses
* Modular pipeline (ingestion → retrieval → generation)

---

## Tech Stack

* Python
* LangChain
* FAISS
* HuggingFace Embeddings
* OpenAI API

---

## Project Structure

src/

* build_vectorstore.py
* query_openai.py

data/

* raw/ (PDF documents)
* vectorstore/

---

## Setup

1. Create environment:

```bash
conda create -n rag-env python=3.10
conda activate rag-env
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your API key:

```bash
export OPENAI_API_KEY="your_key_here"
```

4. Build vector store:

```bash
python src/build_vectorstore.py
```

5. Run queries:

```bash
python src/query_openai.py
```

---

## Limitations

* The system depends on the quality and granularity of the source documents
* If specific information (e.g., named entities) is not present in the data, it cannot be retrieved
* Performance depends on chunking strategy and retrieval configuration

---

## Future Improvements

* Improve chunking and retrieval strategies
* Add metadata filtering (e.g., Fiordland-specific queries)
* Expand dataset with more structured ecological data
* Deploy as an interactive app

---

## Additional Notes: Local LLM (Ollama)

This project also includes an alternative implementation using a local LLM via Ollama (`query_rag.py`).

The goal was to explore a fully local, cost-free RAG pipeline using open-source models such as Mistral.

However, this approach was not used in the final version due to stability and performance issues when running locally. In particular:

* The local model frequently crashed during inference
* Resource usage was high (CPU/RAM), affecting reliability
* Responses were less consistent compared to API-based models

Despite these limitations, the implementation is kept in the repository to:

* Demonstrate understanding of local LLM integration
* Show awareness of trade-offs between local and hosted models
* Provide a foundation for future improvements or experimentation

This reflects an important design consideration in real-world AI systems: balancing cost, performance, and reliability.

---

## Author

Daniel — Data Scientist focused on applied AI and sustainability.
