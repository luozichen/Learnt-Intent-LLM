# Learnt-Intent-LLM: Researching Dimensional Diversity in SLMs

This repository contains the official implementation of the **Learnt Intent** architecture, designed to enhance the dimensional throughput and reasoning capabilities of Small Language Models (SLMs).

## 🔬 Research Objective
We hypothesize that the combination of **Learnt Intent Gating** and **Stabilized Orthogonal Optimization (Muon)** creates a synergistic "Diversity Engine" that prevents the dimensional collapse common in standard Transformer SLMs.

## 🧪 The 6-Model Ablation Matrix
To validate the architecture, we conduct a systematic study across 6 variants at 25M and 100M parameter scales:

1.  **Baseline**: Standard Transformer (Muon).
2.  **Qwen-Style**: Calculated Gating (Q-derived).
3.  **Learnt-Intent**: Dedicated $I$ Projection (No Convolutions).
4.  **Spatial-Base**: Standard Attention + Convolutions ($k=21$).
5.  **Core Synergy**: Learnt Intent + Convolutions ($k=21$).
6.  **Full SOTA**: Learnt Intent + Progressive Convolutions ($k=1 \to 21$).

## 🛠️ Repository Structure
- `models/`: Modular architecture definition (`base_model.py`).
- `optimizer/`: Standalone Muon implementation (`muon.py`).
- `utils/`: Data utilities and Participation Ratio (PR) diagnostics.
- `scripts/`: Unified training manager (`train_ablation.py`).
- `config.py`: Global hyperparameter definitions.

## 🚀 Quick Start
To run the 25M full SOTA training:
```bash
python scripts/train_ablation.py --variant 6_full_sota --scale 25M --data path/to/data.bin
```

## 📊 Analytics
Training logs track both **Validation Loss** and **Participation Ratio (PR)** to measure the relationship between architectural diversity and performance.
