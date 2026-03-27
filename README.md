# RAG QA System

A simple Retrieval-Augmented Generation (RAG) project using LangChain, FAISS, and OpenAI.

## Setup Instructions

1. **Install Python**: Make sure you have Python 3.8+ installed.

2. **Clone or Download**: Place the files in a folder.

3. **Install Dependencies**:
   ```
   pip install -r requirements.txt
   ```

4. **Set OpenAI API Key**:
   - Get an API key from [OpenAI](https://platform.openai.com/).
   - Set it as an environment variable:
     ```
     export OPENAI_API_KEY="your-api-key-here"
     ```
   - Or in the code, uncomment and set `os.environ["OPENAI_API_KEY"] = "your-api-key-here"`

5. **Prepare a PDF**:
   - Place a PDF file named `document.pdf` in the same folder for `main.py`.
   - Or upload via the Streamlit app.

## Running the Project

### Command Line Version
```
python main.py
```
This will load the PDF, process it, and answer a sample question.

### Streamlit UI (Optional)
```
streamlit run app.py
```
Open the URL in your browser, upload a PDF, enter your API key, and ask questions.

## Features
- Loads and processes PDF files
- Splits text into chunks
- Generates embeddings using OpenAI
- Stores in FAISS vector database
- Retrieves relevant context
- Generates answers using LLM

## Notes
- Ensure your OpenAI account has credits.
- For large PDFs, processing may take time.
- This is a beginner-friendly implementation.