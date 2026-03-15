# Satellite Imagery Classification

This repository contains an automated Deep Learning and AI suite for classifying satellite imagery (agricultural vs. non-agricultural land).

## Features

- **Satellite Imagery Classification Notebook Generator:**
  - Automates the creation of professional Jupyter Notebooks for Deep Learning applications.
  - Simulates execution of CNN architectures (like VGG-16) for binary classification of satellite images.
  - Implements memory-vs-generator data loading techniques, transfer learning, model tuning, and evaluation metric visualization (accuracy, loss curves).

## Directory Structure

- `generate_*.py`: Suite of Python automation scripts that output pre-configured, rich Jupyter Notebooks corresponding to various AI development phases (Data preprocessing, Model Building, Evaluation, etc.).
- `images_dataSAT/`: Directory structure intended for raw satellite image distribution.

## Technologies Used

- Python 3.x
- Jupyter Notebook Format (`nbformat`)
- Deep Learning concepts (CNNs, Vision Transformers)
- PyTorch & Keras (simulated via generated notebooks)

## Getting Started

1. Clone this repository:
   ```bash
   git clone https://github.com/aiprojects2060/satellite-imagery-classification-with-rag.git
   ```
2. Run the notebook generator scripts to build the `.ipynb` payload files.
