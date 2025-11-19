"""
main.py
Command-line Q&A (RAG) prototype (FAISS backend) for the Kalpit AI Intern assignment.

Requirements:
 - Python 3.8+
 - LangChain 0.0.287
 - faiss-cpu, sentence-transformers, torch
 - Ollama + Gemma 2B (local)
"""

from pathlib import Path
import sys

# LangChain 0.0.x imports
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import Ollama
from langchain.chains import RetrievalQA


def build_vector_store(speech_path: str):
    loader = TextLoader(speech_path, encoding="utf-8")
    docs = loader.load()

    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=400,
        chunk_overlap=50,
        length_function=len
    )
    docs_split = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectordb = FAISS.from_documents(docs_split, embeddings)
    return vectordb


def create_qa_chain(vectordb, temperature: float = 0.0):
    llm = Ollama(model="gemma:2b", temperature=temperature)
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    return qa


def interactive_loop(qa_chain):

    print("\033[96m============================================\033[0m")
    print("\033[92m        WELCOME TO KALPIT AI - RAG Q&A       \033[0m")
    print("\033[96m============================================\033[0m\n")

    print("\033[93mAsk any question about the speech below.\033[0m")
    print("\033[91mType 'exit' to quit.\033[0m\n")

    while True:
        try:
            question = input("Q: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        result = qa_chain(question)
        answer = result.get("result") or result.get("answer") or ""
        print("\nA:", answer.strip())

        docs = result.get("source_documents") or []
        if docs:
            print("\n--- Retrieved context snippets ---")
            for i, d in enumerate(docs[:4], 1):
                txt = d.page_content.strip()
                snippet = txt[:300].replace("\n", " ")
                ellipsis = "..." if len(txt) > 300 else ""
                print(f"({i}) {snippet}{ellipsis}\n")

        print("-" * 40)


def main():
    base_dir = Path(__file__).parent
    speech_file = base_dir / "speech.txt"

    if not speech_file.exists():
        print("Error: speech.txt not found. Please add speech.txt to the project folder.")
        sys.exit(1)

    print("Building (or loading) vector store...")
    vectordb = build_vector_store(str(speech_file))
    print("Vector store ready.")

    print("Creating QA chain with Ollama (Gemma 2B)...")
    qa_chain = create_qa_chain(vectordb)
    print("QA chain ready.\n")

    interactive_loop(qa_chain)


if __name__ == "__main__":
    main()
