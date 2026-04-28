# S3-Customer-Support-Chatbot-S3-SUPPORT-AI

S3 SUPPORT AI is a Retrieval-Augmented Generation (RAG) customer support chatbot built with Streamlit. It uses a CSV knowledge base, FAISS for vector search, SentenceTransformers for embeddings, and a small Flan-T5 model for generating concise responses.
=======
# S3 Customer Support Chatbot (S3 SUPPORT AI)

## Project Overview

S3 SUPPORT AI is a Retrieval-Augmented Generation (RAG) customer support chatbot built with Streamlit. It uses a CSV knowledge base, FAISS for vector search, SentenceTransformers for embeddings, and a small Flan-T5 model for generating concise responses.

Core components:
- FAISS index for nearest-neighbor retrieval
- Sentence-transformers (`all-MiniLM-L6-v2`) for embeddings
- `google/flan-t5-small` as the lightweight LLM
- Streamlit for the web UI (`app.py`)

## Key Files

- [app.py](app.py) — Main Streamlit application
- Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv — Knowledge/data source

## Requirements & Setup

Create and activate a Python environment, then install dependencies. Example using Conda:

```bash
conda create -n ai_ten python=3.10 -y
conda activate ai_ten
pip install streamlit pandas numpy faiss-cpu sentence-transformers transformers torch
```

Note: On Windows you may need a FAISS wheel compatible with your Python/CUDA setup; `faiss-cpu` is usually the easiest option.

## Run the App

From the project root run:

```bash
conda activate ai_ten
streamlit run app.py
```

Then open your browser at: http://localhost:8502/

## How it Works

- The app loads the CSV and builds a FAISS index from the `instruction` column.
- A retrieval step fetches relevant `response` examples for the user query.
- The pipeline detects simple intents (e.g., bot name, refund, shipping) and uses the LLM for concise, context-limited replies.

## Data & Privacy

The CSV file included in this repository is used as the knowledge base. Remove or sanitize any sensitive data before making the repository public.

## Contributing

1. Open an issue for bugs or feature requests.
2. Create a feature branch, make changes, and submit a pull request.

## License

No license file included. Add a `LICENSE` if you wish to set a specific license before publishing.

---

If you want, I can also add a `requirements.txt` and a recommended `.gitignore`. Which would you like next?
>>>>>>> 00dca5a (Initial commit: Customer Support Chatbot with Dataset and Notebook)
