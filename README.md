# WLU-MAC-Task: Traffic Prediction and LLM Research

This repository contains two main parts focused on traffic prediction using machine learning and research presentations on applying Large Language Models (LLMs) to traffic forecasting.

---

## Table of Contents

- [Part I - METR-LA Traffic Prediction](#part-i---metr-la-traffic-prediction)
- [Part II - Scientific Papers](#part-ii---scientific-papers)
- [Repository Structure](#repository-structure)
- [References](#references)

---

## Part I - METR-LA Traffic Prediction

### Overview

This section contains a complete implementation of **Spatio-Temporal Graph Attention Network (STGAT)** for traffic speed forecasting using the METR-LA dataset.

### Dataset

**METR-LA** (Los Angeles Metropolitan Traffic) dataset from Kaggle:
- **Source**: [METR-LA Dataset on Kaggle](https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset/data)
- **207 traffic sensors** on Los Angeles highways
- **5-minute intervals** of traffic speed measurements
- **44 days** of continuous data

### Model Architecture

The **STGAT (Spatio-Temporal Graph Attention Network)** combines:
- **Spatial Component**: Graph Attention Networks (GAT) to learn relationships between neighboring sensors
- **Temporal Component**: LSTM layers to capture time-dependent patterns (rush hours, daily trends)

### Task

- **Input**: Past 60 minutes of traffic speed data (12 time steps)
- **Output**: Predicted traffic speeds for the next 60 minutes (12 time steps)

### Files

| File | Description |
|------|-------------|
| `data/METR-LA.h5.zip` | Traffic speed data in HDF5 format |
| `data/adj_METR-LA.pkl` | Adjacency matrix (sensor connectivity graph) |
| `train code/traffic_prediction_using_gat.py` | Python script for training |
| `train code/traffic-prediction-using-gat.ipynb` | Jupyter notebook version |
| `model/stgat_trained_model.zip` | Pre-trained model weights (.pth) |

### Requirements

```bash
pip install torch torch-geometric pytorch-lightning numpy pandas matplotlib seaborn h5py
```

### Usage

1. Extract the data files from zip archives
2. Run the notebook or Python script:

```bash
# Using Python script
python "Part I - METR-LA/train code/traffic_prediction_using_gat.py"

# Or open the Jupyter notebook
jupyter notebook "Part I - METR-LA/train code/traffic-prediction-using-gat.ipynb"
```

---

## Part II - Scientific Papers

This section contains presentation slides summarizing two important research papers in the domain of traffic prediction and connected vehicles.

### Presentation 1: Explainable Traffic Flow Prediction with LLMs

**File**: `tf_llm_traffic_prediction_20260128073852.pptx`

**Paper**: [Explainable Traffic Flow Prediction with Large Language Models](https://arxiv.org/html/2404.02937v3)

**Authors**: Xusen Guo, Qiming Zhang, et al. (Hong Kong University of Science and Technology)

**Key Highlights**:
- **TF-LLM**: A novel approach using Large Language Models for interpretable traffic flow prediction
- Converts multi-modal traffic data (historical flows, weather, POIs, dates) into natural language prompts
- Fine-tuned on Llama2-7B using LoRA technique
- Achieves competitive accuracy while providing human-readable explanations
- Demonstrates strong zero-shot capabilities on unseen datasets

### Presentation 2: Federated Learning for Connected and Automated Vehicles

**File**: `traffic_flow_llm_research_20260128065921.pptx`

**Paper**: [A Survey of Federated Learning for Connected and Automated Vehicles](https://arxiv.org/pdf/2303.10677)

**Authors**: Vishnu Pandi Chellapandi, Liangqi Yuan, et al.

**Key Highlights**:
- Comprehensive survey of Federated Learning (FL) applications in Connected and Automated Vehicles (CAVs)
- Reviews data modalities: RGB images, LiDAR, vehicle status data
- Applications covered: steering angle prediction, trajectory prediction, object detection, driver monitoring
- Addresses privacy-preserving collaborative learning across multiple vehicles
- Discusses challenges: resource limitations, data heterogeneity, security

---

## Repository Structure

```
WLU-MAC-Task/
├── README.md
├── LICENSE
├── .gitignore
├── Part I - METR-LA/
│   ├── data/
│   │   ├── METR-LA.h5.zip          # Traffic speed data
│   │   └── adj_METR-LA.pkl         # Adjacency matrix
│   ├── model/
│   │   └── stgat_trained_model.zip # Trained model weights
│   └── train code/
│       ├── traffic_prediction_using_gat.py
│       └── traffic-prediction-using-gat.ipynb
└── Part II - Scientific papers/
    ├── tf_llm_traffic_prediction_20260128073852.pptx
    └── traffic_flow_llm_research_20260128065921.pptx
```

---

## References

1. **METR-LA Dataset**: [Kaggle - METR-LA Dataset](https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset/data)

2. **TF-LLM Paper**: Guo, X., Zhang, Q., et al. (2024). *Explainable Traffic Flow Prediction with Large Language Models*. arXiv:2404.02937. [Link](https://arxiv.org/html/2404.02937v3)

3. **FL for CAVs Survey**: Chellapandi, V. P., Yuan, L., et al. (2023). *A Survey of Federated Learning for Connected and Automated Vehicles*. arXiv:2303.10677. [Link](https://arxiv.org/pdf/2303.10677)

---

## License

See [LICENSE](LICENSE) file for details.
