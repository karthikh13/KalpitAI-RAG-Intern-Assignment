
# Kalpit AI Intern Assignment — Local RAG Q&A System  
A fully local **Retrieval-Augmented Generation (RAG)** system built using **Python, LangChain, FAISS, MiniLM-L6-v2 embeddings, and Ollama (Gemma 2B)**.

This project loads a speech text file, processes it into embeddings, stores them in a vector database, retrieves relevant chunks based on user queries, and generates answers using a local LLM — all offline.

---

## 🚀 Features
### ✔ 100% Local Execution (No API keys, no cloud)  
- Uses **Ollama + Gemma 2B**  
- Works on low-RAM machines  
- Runs fully offline

### ✔ Complete RAG Pipeline  
- Document loading  
- Text chunking  
- MiniLM embeddings  
- Vector search with **FAISS**  
- LLM generation with **Ollama** 
- Interactive CLI Q&A

### ✔ User-Friendly CLI  
Displays a welcome banner, answers, and retrieved context snippets.

---

## 🧠 System Architecture

```

speech.txt → TextLoader → Splitter → Embeddings → FAISS Vector Store
↑                ↓
User Query → Embed → Retrieve → LLM (Gemma 2B) → Answer

```

---

## 📂 Project Structure

```

KalpitAI-Intern-Task/
│── main.py
│── speech.txt
│── requirements.txt
│── README.md
│── venv/  (not uploaded to GitHub)

````

---

## 🔧 Requirements

### Python Packages
- Python 3.8+
- langchain==0.0.287
- faiss-cpu
- sentence-transformers
- torch
- ollama (system-level)

Install using:

```bash
pip install -r requirements.txt
````

---

## 🤖 Ollama Model

This project uses the lightweight **Gemma 2B** model because the system could not allocate enough memory for Mistral 7B.

Install it with:

```bash
ollama pull gemma:2b
```

If your system supports Mistral 7B, you can switch models in `main.py`:

```python
llm = Ollama(model="mistral", temperature=0.0)
```

---

## ▶️ How to Run

### 1. Activate virtual environment

```bash
.\venv\Scripts\Activate.ps1
```

### 2. Run the application

```bash
python main.py
```

### Output:

```
============================================
     WELCOME TO KALPIT AI - RAG Q&A
============================================

Ask any question about the speech below.
Type 'exit' to quit.
```

---

## 💬 Example Questions

* Summarize the speech.
* Why does the author criticize the shastras?
* What solution does the speaker propose?
* Explain the gardener metaphor.

---

## 🧩 Key Design Choices (Explain to Interviewer)

### 1. FAISS instead of ChromaDB

ChromaDB required C++ build tools on Windows; FAISS installs cleanly and still provides efficient vector search.

### 2. Gemma 2B instead of Mistral 7B

Mistral 7B required ~4.5 GB of free RAM.
Gemma 2B is lightweight and works perfectly while keeping the RAG architecture identical.

### 3. LangChain 0.0.287

Supports FAISS + Ollama integration and MiniLM embeddings.

---

## 📘 How It Works (Summary)

1. `speech.txt` is loaded and chunked.
2. Each chunk is embedded using **MiniLM-L6-v2**.
3. FAISS stores these embeddings for similarity search.
4. A question is embedded → relevant chunks retrieved → answer generated using Gemma 2B.

This is a complete **Retrieval-Augmented Generation** pipeline.

---

## ✨ Example Output

```
Q: Summarize the speech.

A: The speech argues that belief in the sanctity of the shastras...
```

```
--- Retrieved context snippets ---
(1) The real remedy is to destroy the belief...
(2) The problem of caste is not a problem...
```

---

## 👨‍💻 Author

**Karthik Hegde** — Kalpit AI Internship Assignment

---

## 📌 Notes

* Fully offline local LLM system
* Lightweight and fast
* Clean CLI experience for easy demonstration

// sample output image
![alt text](image.png)
![alt text](image-1.png)

