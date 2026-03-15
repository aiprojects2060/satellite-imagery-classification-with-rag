# Satellite Imagery Classification with RAG Pipeline

This repository contains an automated Deep Learning and AI suite for classifying satellite imagery (agricultural vs. non-agricultural land) and features a Retrieval-Augmented Generation (RAG) implementation for conversational document analytics.

## Features

- **Satellite Imagery Classification Notebook Generator:**
  - Automates the creation of professional Jupyter Notebooks for Deep Learning applications.
  - Simulates execution of CNN architectures (like VGG-16) for binary classification of satellite images.
  - Implements memory-vs-generator data loading techniques, transfer learning, model tuning, and evaluation metric visualization (accuracy, loss curves).
  
- **Enterprise-Grade RAG Application:**
  - Implements a complete RAG pipeline utilizing LangChain.
  - Integrates IBM Watsonx embeddings (`ibm/slate-125m-english-rtrvr`).
  - Processes PDF documents using `PyPDFLoader` and `RecursiveCharacterTextSplitter`.
  - Stores and retrieves document chunks with a local Chroma Vector Database.
  - Demonstrates a Gradio-style UI QA Bot to answer context-aware queries from loaded documents.

## Directory Structure

- `generate_*.py`: Suite of Python automation scripts that output pre-configured, rich Jupyter Notebooks corresponding to various AI development phases (Data preprocessing, Model Building, Evaluation, etc.).
- `RAG_Project/`: Contains implementation scripts and generated UI mockups for the Retrieval-Augmented Generation pipeline.
- `images_dataSAT/`: Directory structure intended for raw satellite image distribution.

## Technologies Used

- Python 3.x
- Jupyter Notebook Format (`nbformat`)
- LangChain & ChromaDB
- IBM Watsonx
- Pillow (PIL) for automated UI/Data visualizations
- Deep Learning concepts

## Getting Started

1. Clone this repository:
   ```bash
   git clone https://github.com/aiprojects2060/satellite-imagery-classification-with-rag.git
   ```
2. Run the notebook generator scripts to build the `.ipynb` payload files.
3. Explore the `RAG_Project/` directory for the document retrieval implementation.
