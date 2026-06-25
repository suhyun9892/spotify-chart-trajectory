# Predicting 30-Day Spotify Chart Trajectories
**MSc Data Analytics & AI Thesis — EDHEC Business School, 2026**

## Overview
This repository contains the full analysis pipeline for predicting 30-day Spotify chart trajectory clusters using early-stage rank dynamics and audio features. A Random Forest classifier trained on Day 1–7 signals achieves 60.76% accuracy and 53.73% macro F1-score across four trajectory types.

## Notebook Structure
| File | Description |
|------|-------------|
| `01_preprocessing.ipynb` | Data cleaning, wide-format reshaping, and feature construction |
| `02_EDA.ipynb` | Exploratory analysis of chart duration and audio features |
| `03_clustering.ipynb` | K-Means trajectory clustering (k=4) with track-level train/test split |
| `04_model.ipynb` | Random Forest and Logistic Regression classification with hyperparameter tuning |

## Data
Source: [Universal Top Spotify Songs — Kaggle](https://www.kaggle.com/datasets/asaniczka/universal-top-spotify-songs-2023-2024)

Not included in this repository due to licensing. Download the CSV and place it in `/data/` before running the notebooks.

## Setup
```bash
pip install -r requirements.txt
```

## Environment
Python 3.11.7 | pandas | numpy | scikit-learn | matplotlib | seaborn | scipy