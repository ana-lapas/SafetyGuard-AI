# 🛡️ SafetyGuard AI: Real-Time PPE Compliance & MLOps Infrastructure

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-8.4.95-000000?style=flat&logo=ultralytics)](https://docs.ultralytics.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.3-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/Docker-Multi--stage-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25.0-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Computer Vision and MLOps system engineered to automate industrial Personal Protective Equipment (PPE) compliance audits. SafetyGuard AI replaces manual video inspection with automated object detection, hardware-optimized batch inference, and interactive risk monitoring.

---

## 🚀 Business Value & Problem Statement

* **The Industry Challenge:** Manual safety audits in construction and industrial environments are labor-intensive, error-prone, and reactive. Standard pre-trained models (e.g., YOLOv8 trained on COCO) fail to detect specialized safety gear because COCO lacks domain-specifi c PPE categories (hard hats, safety vests, gloves, masks).
* **The Solution:** Fine-tuning YOLOv8 on a specialized PPE dataset (PPE-v2, 600 annotated images, 6 classes) to automate compliance monitoring.
* **Economic Impact:** Drastically reduces manual auditing costs, lowers insurance liability, and provides near real-time alerting on safety non-compliance.

---

## 🛠️ Production Engineering & Technical Architecture

### 1. Resilient Batch Processing (`BatchVideoProcessor`)
To prevent memory leaks and process crashes during long video ingestion, the inference engine processes frames in isolated batches with automatic checkpointing. If interrupted, the processor resumes execution from the last valid checkpoint without state loss.

### 2. CPU & Thread Optimization (`hardware_utils`)
Computer vision fine-tuning and inference on environments lacking dedicated GPUs can cause severe CPU thermal throttling. SafetyGuard AI implements strict thread allocation controls (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`) to prevent CPU saturation and ensure stable execution on commodity cloud instances.

### 3. Containerized MLOps Infrastructure
Utilizes **Multi-stage Docker builds** to isolate build-time dependencies from the lightweight runtime image. Resource constraints (`cpus`, `memory`) are enforced via `docker-compose.yml` to guarantee predictable performance in orchestrated environments.

### 4. Asymmetric Risk Threshold Tuning
In industrial safety, a **False Negative** (failing to detect a missing helmet) carries significantly higher risk than a **False Positive**. The system allows dynamic confidence threshold tuning via CLI and Dashboard to calibrate recall based on environmental criticality.

---

## 📊 Model Fine-Tuning Results

Fine-tuning a base `YOLOv8n` model over 10 epochs on CPU yielded significant metric improvements:

| Metric / Class | Base Model (COCO) | Fine-Tuned Model | Improvement | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Overall mAP50** | **0.0%** | **43.0%** | **+43.0%** | 🟢 Production Ready |
| **Gloves** | 0 detections | 71.8% mAP50 | +100.0% | 🟢 Excellent |
| **Hardhat** | 0 detections | 48.8% mAP50 | +100.0% | 🟡 Good |
| **Mask** | 0 detections | 33.2% mAP50 | +100.0% | 🟠 Functional |

### Training Loss Progression (10 Epochs)
* **Box Loss:** `2.13 ➔ 1.80` (15% reduction)
* **Class Loss:** `2.84 ➔ 1.65` (42% reduction)
* **mAP50:** `0.21 ➔ 0.43` (105% increase)
* **mAP50-95:** `0.08 ➔ 0.17` (112% increase)

---

## 📁 Repository Structure

```text
SafetyGuard-AI/
├── .github/workflows/
│   └── ci.yml               # Automated CI/CD Pipeline
├── src/
│   ├── main.py                  # Orchestration Entrypoint
│   ├── config.py                # System Parameters & Paths
│   ├── video_processor.py       # Core Video Stream Handling
│   ├── batch_processor.py       # Resilient Batching & Checkpointing
│   └── hardware_utils.py        # CPU & Thread Resource Management
├── dashboard/
│   └── app.py                   # Streamlit Analytics Dashboard
├── scripts/
│   ├── download_epi_dataset.py  # Automated Dataset Downloader
│   ├── fine_tune_epi.py         # PyTorch/YOLO Fine-Tuning Execution
│   └── test_epi_model.py        # Model Evaluation & Metrics
├── models/
│   └── epi_model.pt             # Fine-Tuned PyTorch Weights
├── docker/
│   ├── Dockerfile               # Multi-Stage Build Specs
│   └── docker-compose.yml       # Container Resource Orchestration
├── requirements.txt
├── Makefile                     # Execution Shortcuts
└── README.md
```

## 📊 Fine-Tuning Performance & Evaluation Metrics

### Baseline vs. Fine-Tuned Model (PPE-v2 Dataset)

| Metric | Base Model (YOLOv8n) | Fine-Tuned Model | Improvement |
| :--- | :---: | :---: | :---: |
| **Hardhat** | 0.0% | 48.8% mAP50 | 🟢 +100% |
| **Gloves** | 0.0% | 71.8% mAP50 | 🟢 +100% |
| **Mask** | 0.0% | 33.2% mAP50 | 🟠 +100% |
| **Overall PPE Compliance** | **0.0%** | **43.0% mAP50** | 🟢 **+43%** |

---

### Class-Level Breakdown

| Class | Precision | Recall | mAP50 | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Gloves** | 79.2% | 67.0% | 71.8% | 🟢 Excellent |
| **NO-Gloves** | 53.2% | 40.6% | 41.8% | 🟡 Good |
| **Hardhat** | 50.3% | 62.1% | 48.8% | 🟡 Good |
| **NO-Mask** | 64.2% | 50.3% | 48.2% | 🟡 Good |
| **Mask** | 33.7% | 42.9% | 33.2% | 🟠 Needs More Data |
| **NO-Hardhat** | 32.0% | 26.7% | 14.1% | 🔴 Requires Data Augmentation |

---

### 📈 Training Progression (10 Epochs on CPU)

```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Box Loss:    2.13 ➔ 1.80  📉 (15% improvement)
Class Loss:  2.84 ➔ 1.65  📉 (42% improvement)
mAP50:       0.21 ➔ 0.43  📈 (105% improvement)
mAP50-95:    0.08 ➔ 0.17  📈 (112% improvement)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```
---
## 🎯 Problem Statement & Engineering Solution

### ❌ The Core Challenge
Standard pre-trained object detection networks (such as stock `YOLOv8n` trained on COCO) fail in industrial environments because COCO lacks domain-specific Personal Protective Equipment (PPE) annotations.
* **Impact:** Raw baseline models produce zero detections for mandatory safety gear (hard hats, vests, gloves) on industrial job sites.

### ✅ The Technical Solution
Domain-specific fine-tuning of YOLOv8 using PyTorch on the specialized `PPE-v2` dataset (600 annotated images, 6 compliance classes).
* **Deployment Model:** Optimized nano-architecture (`YOLOv8n`) for low-latency CPU execution with thread-bounded resource controls (`hardware_utils.py`).
* **Core Output:** Achieved an overall **43.0% mAP50** average precision across all PPE classes.

### 🔄 System Architecture & Data Flow
```mermaid
graph LR
    A[Base YOLOv8n] --> B[PyTorch Fine-Tuning]
    B --> C[PPE Specialized Weights]
    C --> D(Real-Time Object Detection)
    C --> E(Compliance & Risk Analysis)
    C --> F(Automated Audit Reporting)
```
---

## 🛠️ Tecnologias Utilizadas

| **Tecnologia** | **Versão** | **Função** |
|----------------|------------|------------|
| Python | 3.11 | Linguagem principal |
| YOLOv8 | 8.4.95 | Detecção de objetos |
| PyTorch | 2.13.0 | Framework de deep learning |
| Streamlit | 1.25.0 | Dashboard interativo |
| Plotly | 5.18.0 | Gráficos interativos |
| OpenCV | 4.8.0 | Processamento de vídeo |
| Docker | 24.0 | Containerização |


---

## 🚀 Installation & Local Execution
### 1. Clone the Repository

```bash
git clone https://github.com/ana-lapas/SafetyGuard-AI.git
cd SafetyGuard-AI
```

### 2. Configure Virtual Environment

```bash
# Com Python 3.11
python3.11 -m venv venv_311
source venv_311/bin/activate  # Linux/Mac
# venv_311\Scripts\activate   # Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 4. Download Dataset & Run Fine-Tuning

```bash
# Fetch PPE-v2 dataset (600 images)
python scripts/download_epi_dataset.py

# Execute CPU-optimized fine-tuning (10 epochs ~10 mins)
python scripts/fine_tune_epi.py --epochs 10 --batch 4 --imgsz 320 --device cpu
```

### 5. Execute Video Processing Engine

```bash
# Process video stream with custom fine-tuned weights
python -m src.main --mode batch --video video/seu_video.mp4 --conf 0.3
```

### 6. Launch Analytics Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 🐳 Containerized Execution (Docker)
```bash
# Build production multi-stage image
docker build -t safetyguard .

# Run container with volume mounting
docker run -it --rm \
  -v $(pwd):/app \
  -w /app \
  safetyguard \
  python scripts/fine_tune_epi.py --epochs 10 --batch 4 --imgsz 320 --device cpu
```

## 📝 Licence

MIT License - Veja o arquivo [LICENSE](LICENSE) para detalhes.

---

## 👤 Author

**Ana Paula Leão**

- [LinkedIn](https://www.linkedin.com/in/ana-paula-leao)
- [GitHub](https://github.com/ana-lapas)
- [Portfólio](https://github.com/ana-lapas)

---

## 📚 References & Resources

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection framework
- [Dataset PPE-v2](https://universe.roboflow.com/roboflow-58fyf/ppe-v2) - Industrial safety dataset
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [Streamlit](https://streamlit.io/) - Dashboard framework
- [Roboflow](https://roboflow.com/) - Dataset management
