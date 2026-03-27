import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Local embedding model (no OpenAI API usage)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# Local text generation model (small, CPU-friendly)
LLM_MODEL = "google/flan-t5-small"


def load_and_process_pdf(pdf_path):
    # Load the PDF file
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Split text into manageable chunks for retrieval
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    return docs


def build_vector_store(docs):
    # Use sentence-transformers for local embedding
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    texts = [doc.page_content for doc in docs]

    # Compute embeddings and build FAISS index
    embeddings = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    return index, docs, embedder


def answer_query(index, docs, embedder, question, top_k=3):
    # Retrieve nearest chunks
    q_embedding = embedder.encode([question], convert_to_numpy=True)
    distances, indices = index.search(q_embedding, top_k)

    context = "\n\n".join(docs[i].page_content for i in indices[0])

    # Prepare local LLM (Flan-T5)
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)

    prompt = f"Answer the question in detail using the context below:\nQuestion: {question}\nContext: {context}"
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = model.generate(**inputs, max_length=512, min_length=50, num_beams=4, early_stopping=True, do_sample=True, temperature=0.7)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer


def main():
    pdf_path = "document.pdf"

    if not os.path.exists(pdf_path):
        print(f"PDF file '{pdf_path}' not found. Place the PDF in this folder and name it document.pdf")
        return

    docs = load_and_process_pdf(pdf_path)
    print(f"Loaded {len(docs)} chunks from the PDF.")

    index, docs, embedder = build_vector_store(docs)
    print("Vector store built with FAISS.")

    query = input("Ask a question about the PDF: ")
    if not query.strip():
        print("No question provided.")
        return

    answer = answer_query(index, docs, embedder, query)
    print("\n=== Answer ===")
    print(answer)


if __name__ == "__main__":
    main()