import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-small"

st.title("Local RAG QA System")

uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file is not None:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getvalue())

    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    embedder = SentenceTransformer(EMBEDDING_MODEL)
    texts = [d.page_content for d in docs]
    embeddings = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)

    st.success("PDF processed and Local QA system ready!")

    question = st.text_input("Ask a question about the PDF:")

    if question:
        q_embed = embedder.encode([question], convert_to_numpy=True)
        distances, indices = index.search(q_embed, 3)
        context = "\n\n".join(docs[i].page_content for i in indices[0])

        prompt = f"Answer the question in detail using the context below:\nQuestion: {question}\nContext: {context}"
        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        outputs = model.generate(**inputs, max_length=512, min_length=50, num_beams=4, early_stopping=True, do_sample=True, temperature=0.7)
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

        st.write("**Answer:**", answer)

    os.remove("temp.pdf")