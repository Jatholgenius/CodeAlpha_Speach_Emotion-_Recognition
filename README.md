# RAVDESS Speech Emotion Recognition — Full Pipeline

This project implements a comprehensive pipeline for Speech Emotion Recognition (SER) using the RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset. It explores both classical machine learning approaches and modern deep learning techniques, including Wav2Vec2 pretrained models, to classify emotions from speech audio.

## Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
- [Results](#results)
- [Notebook Structure](#notebook-structure)
- [Acknowledgements](#acknowledgements)

## Project Overview

The goal of this project is to accurately classify emotions from speech. It provides a comparative analysis of various models under different evaluation protocols:

1.  **Classical ML**: Random Forest, SVM, MLP, XGBoost, Logistic Regression.
2.  **Deep Learning**: CNN, RNN (LSTM), Bidirectional LSTM.
3.  **Pretrained Models**: Wav2Vec2 (frozen embeddings with SVM, and fine-tuning).  

Two primary evaluation protocols are used:
-   **Speaker-independent (GroupKFold by actor)**: Strict generalization to unseen voices.
-   **Standard stratified 80/20 split**: Allows actors to appear in both training and testing sets.

## Features

-   **Handcrafted Feature Extraction**: Extracts 462-dimensional features (MFCCs + deltas, chroma, mel-spectrogram, spectral contrast, ZCR, RMS, spectral centroid, spectral rolloff — mean + std pooled over time) suitable for classical ML models.
-   **Sequence Feature Extraction**: Prepares MFCC time-series data `(N, 40, 150)` for deep learning models.
-   **Classical Machine Learning Models**: Trains and evaluates Random Forest, SVM (RBF), MLP, XGBoost, and Logistic Regression.
    -   Includes per-speaker feature normalization + PCA for speaker-independent evaluation to improve generalization.
-   **Deep Learning Models**: Implements and trains 1D CNN, LSTM, and BiLSTM architectures using PyTorch.
-   **Wav2Vec2 Integration**: Utilizes Hugging Face's `facebook/wav2vec2-base` for advanced feature extraction and provides a framework for fine-tuning.
-   **Comprehensive Evaluation**: Reports accuracy, classification reports, and confusion matrices for model performance.
-   **Caching**: Caches extracted features and sequences to speed up subsequent runs.

## Dataset

The project uses the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset. This dataset contains 1440 audio files (24 actors, 60 files per actor) speaking two sentences with 8 different emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised) at two levels of emotional intensity (normal, strong).

To use with your own copy of the data, update the `DATA_DIR` variable in the notebook to point to the folder containing `Actor_01/ ... Actor_24/` subfolders.

## Setup and Installation

1.  **Clone the repository** (or download the notebook).
2.  
3.  **Prepare the RAVDESS dataset**:
4.  Download from kaggle "https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio"
    *   Place the `RAVDESS` dataset in the path specified by `DATA_DIR` (default: `/content/RAVDESS`). Ensure it contains subfolders like `Actor_01/`, `Actor_02/`, etc.
    *   If your data is in a ZIP file, set `ZIP_PATH` to its location (e.g., `"/content/revdes.zip"`). The notebook will automatically extract it.
5.  **Install dependencies**:
    ```bash
    !pip install librosa soundfile scikit-learn xgboost pandas matplotlib transformers pyarrow
    ```
    *Note*: If running in Google Colab, do not reinstall `torch` via `pip` as Colab already provides a GPU-linked version. Reinstalling can lead to CUDA issues.
6.  **GPU (Recommended for Deep Learning/Wav2Vec2)**: Ensure your runtime has a GPU enabled (e.g., on Colab: `Runtime > Change runtime type > Hardware accelerator > GPU`).

## Usage

Run the Jupyter/Colab notebook cells sequentially. The notebook is structured into logical sections:

1.  **Configuration**: Set `ZIP_PATH`, `DATA_DIR`, `CACHE_DIR`, etc.
2.  **Data Loading and Preprocessing**: Extracts labels and prepares audio files.
3.  **Handcrafted Feature Extraction**: Extracts traditional audio features.
4.  **Classical ML Models**: Trains and evaluates models like Random Forest, SVM, MLP, XGBoost, and Logistic Regression.
5.  **Sequence Data Preparation**: Extracts MFCC time-series for deep learning models.
6.  **Deep Learning Models**: Trains and evaluates CNN, RNN (LSTM), and BiLSTM.
7.  **Wav2Vec2 (Pretrained SSL Embeddings)**: Extracts embeddings and provides an option for fine-tuning.
8.  **Summary Comparison**: Compiles and displays a summary of all model performances.

## Results

Here's a summary of the mean accuracy across different models and protocols:

| Model                  | Protocol                               | Mean Accuracy |
| :--------------------- | :------------------------------------- | :------------ |
| **SVM_RBF**            | **standard 80/20 split**               | **0.736**     |
| VotingEnsemble         | standard 80/20 split                   | 0.715         |
| MLP                    | standard 80/20 split                   | 0.701         |
| LogisticRegression     | standard 80/20 split                   | 0.677         |
| XGBoost                | standard 80/20 split                   | 0.646         |
| SVM_RBF                | speaker-independent (speaker-norm+PCA) | 0.630         |
| MLP                    | speaker-independent (speaker-norm+PCA) | 0.609         |
| RandomForest           | standard 80/20 split                   | 0.580         |
| LogisticRegression     | speaker-independent (speaker-norm+PCA) | 0.573         |
| XGBoost                | speaker-independent (speaker-norm+PCA) | 0.569         |
| SVM_RBF                | speaker-independent (raw)              | 0.542         |
| MLP                    | speaker-independent (raw)              | 0.537         |
| RandomForest           | speaker-independent (speaker-norm+PCA) | 0.537         |
| XGBoost                | speaker-independent (raw)              | 0.531         |
| Wav2Vec2+SVM (frozen)  | speaker-independent                    | 0.506         |
| LogisticRegression     | speaker-independent (raw)              | 0.490         |
| RandomForest           | speaker-independent (raw)              | 0.467         |
| CNN1D                  | speaker-independent (deep learning)    | 0.463         |
| BiLSTM                 | speaker-independent (deep learning)    | 0.349         |
| RNN_LSTM               | speaker-independent (deep learning)    | 0.133         |

The **SVM_RBF model** achieved the highest accuracy of **73.6%** on the standard 80/20 split. For the more challenging speaker-independent protocol, the **SVM_RBF with speaker-normalization and PCA** performed best among classical models with **63.0%** accuracy. The deep learning models (CNN, BiLSTM) showed competitive but slightly lower performance in this setting with the given training epochs.

## Notebook Structure

The notebook is organized into the following major sections:

*   **1. Handcrafted feature extraction (462-dim)**
*   **2. Classical ML models**
    *   2a. Speaker-independent (GroupKFold, 6 folds) — raw features
    *   2b. Speaker-independent (GroupKFold, 6 folds) — per-speaker normalization + PCA
    *   2c. Standard stratified 80/20 split (same actors may appear in both sets)
*   **3. Sequence data prep for deep learning models**
*   **4. Deep learning: CNN, RNN (LSTM), BiLSTM**
*   **5. Wav2Vec2 (pretrained SSL embeddings)**
*   **6. Summary comparison across all models and protocols**

## Acknowledgements

This project utilizes the [RAVDESS dataset](https://smartlaboratory.org/ravdess/) for speech emotion recognition research.

