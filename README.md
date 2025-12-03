# RAG Search Application (Bangla Supported)

This is a RAG (Retrieval Augmented Generation) application that supports Bangla and English documents. It uses Streamlit for the UI and LangChain for the RAG pipeline.

## Prerequisites

- Python 3.9+
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed and added to PATH (Default: `C:\Program Files\Tesseract-OCR\tesseract.exe`)

## Setup

1.  **Activate the virtual environment:**
    ```powershell
    .\.venv\Scripts\activate
    ```

2.  **Install dependencies:**
    ```powershell
    pip install -r requirements.txt
    ```

3.  **Environment Variables:**
    - The `.env` file is already pre-configured with an API key for this session.

## Running the Application

Double-click `run_app.bat` to start the application.

OR run manually:

```bash
python -m streamlit run streamlit_app.py
```

## Features

- **Bangla OCR Support:** Automatically handles PDFs with garbled Bangla text using OCR fallback.
- **Hybrid Search:** (Planned/Implemented) Uses vector search for retrieval.
- **Interactive UI:** Chat interface to query your documents.

## Directory Structure

- `data/`: Place your PDF documents here.
- `src/`: Source code for the RAG pipeline.
- `poppler/`: Contains Poppler binaries for PDF processing (automatically handled by `run_app.bat`).
