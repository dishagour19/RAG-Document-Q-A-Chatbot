# RAG Document Q\&A Chatbot

A chatbot that answers questions from my own PDF/TXT/MD files. It uses LangChain, FAISS for the vector search, a HuggingFace embedding model, and Llama 3 running locally through Ollama. No API keys needed.

I built this to understand how RAG works end to end: chunking, embeddings, retrieval, and prompting the LLM with the retrieved context.

## How it works

1. Documents are loaded and split into chunks (1000 characters, 200 overlap).
2. Each chunk is converted into a vector with `all-MiniLM-L6-v2` and stored in a FAISS index.
3. When I ask a question, it is embedded the same way and the 4 closest chunks are fetched.
4. Those chunks plus my question go to Llama 3 with a prompt telling it to answer only from the context.
5. The answer is shown along with the source file and page.

## Tech used

* Python
* LangChain
* FAISS (faiss-cpu)
* sentence-transformers (`all-MiniLM-L6-v2`)
* Llama 3 8B via Ollama
* Streamlit for the web UI

## Folder structure

```
app.py            Streamlit UI
cli.py            terminal version (ingest / chat)
config.py         model names, chunk size, top-k
src/ingest.py     load, split, embed, save index
src/rag\\\\\\\_chain.py  retriever + prompt + Llama 3
data/             put documents here
```

## Setup

```bash
git clone https://github.com/<your-username>/rag-document-qa-chatbot.git
cd rag-document-qa-chatbot

ollama pull llama3

python -m venv venv
source venv/bin/activate      # Windows: venv\\\\\\\\Scripts\\\\\\\\activate
pip install -r requirements.txt
```

## Run

Web app:

```bash
streamlit run app.py
```

Upload files in the sidebar, click Build index, then ask questions.

Terminal:

```bash
python cli.py ingest
python cli.py chat
```

## Known problems

* Scanned PDFs don't work because there is no OCR.
* Llama 3 8B is slow on a laptop without a GPU.
* It has no chat memory, so every question is answered on its own.

## Next steps

* Add conversation memory for follow-up questions
* Try a different embedding model and compare
* Support DOCX files

## Author

Disha Gour
GitHub: https://github.com/dishagour19

