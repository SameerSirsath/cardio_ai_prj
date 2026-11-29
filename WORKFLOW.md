# 📋 Development & Execution Workflow Guide
**Course:** Advanced Neural Network Architectures (2307411T)  
**Project:** CardioAI — Automated ECG Arrhythmia Classification  

This document provides the exact step-by-step instructions for executing the project code manually during preparation and examination demonstration.

---

## 1. Directory Structure of Academic Project
```
project/
├── app.py                         # Streamlit Graphical User Interface (Main App)
├── train.py                       # Standalone Model Training Script
├── evaluate.py                    # Standalone Evaluation & Comparative Analysis Script
├── requirements.txt               # Project Dependencies
├── README.md                      # Overview & Quick Start
├── WORKFLOW.md                    # Development & Execution Guide (This File)
├── src/                           # Modular Python Source Code
│   ├── __init__.py
│   ├── preprocessing.py          # 1D Signal & 2D Image Preprocessing Modules
│   ├── models.py                 # 1D CNN & Multimodal Neural Architectures
│   └── inference.py              # Real-time Prediction & Clinical Risk Engine
├── notebooks/                     # Interactive Jupyter Notebooks
│   ├── 01_Model_Training.ipynb   # Data Loading, Segmentation & Training
│   └── 02_Model_Testing_and_Evaluation.ipynb  # Evaluation, Confusion Matrix & Comparison
├── models/                        # Pretrained Model Weights & Labels
│   ├── finetuned_mitdb.keras     # Trained 1D CNN Model (6-Class MIT-BIH)
│   ├── finetuned_mitdb.labels.json
│   ├── multimodal_arrhythmia.keras # Multimodal Dual-Branch Network
│   └── multimodal_arrhythmia.labels.json
├── sample_data/                   # Labeled Test Samples for 1-Click Examination Demo
│   ├── sample_normal.npy         # Normal Sinus Rhythm
│   ├── sample_pvc.npy            # Premature Ventricular Contraction
│   ├── sample_lbbb.npy           # Left Bundle Branch Block
│   ├── sample_rbbb.npy           # Right Bundle Branch Block
│   └── sample_atrial_premature.npy # Atrial Premature Beat
├── data/                          # Reconstituted Academic Datasets
│   ├── db_npy/                   # 1D Signal Database (MIT-BIH, INCART, SVDB, ABN)
│   └── ECG_DATA/                 # 2D Paper ECG Image Dataset (3,951 Images)
├── docs/                          # Academic Documentation & Examination Guides
│   ├── Final_Project_Report.md   # Complete Academic Project Report
│   └── Viva_Preparation_Guide.md # Technical Viva Q&A + Member Contributions
└── presentation/                  # Project Slides
    └── Presentation_10_Slides.md # 10-Slide Presentation Outline & Speaker Notes
```

---

## 2. Environment Activation & Dependencies

Open PowerShell or Command Prompt, navigate to the `project` directory:

```powershell
cd F:\yashghogare\clone\Arrhythmia_model\project
```

Activate the project's Python virtual environment:
```powershell
# In PowerShell:
..\venv\Scripts\Activate.ps1

# Or in Command Prompt:
..\venv\Scripts\activate.bat
```

*(Optional: If reinstalling dependencies on a new machine)*
```powershell
pip install -r requirements.txt
```

---

## 3. Step 1: Model Training (Manual Execution)

You can train or fine-tune the 1D CNN model using either **NVIDIA GPU acceleration** (via your laptop's RTX 3050) or **CPU**.

### 🚀 Option A: GPU Accelerated Training (NVIDIA RTX 3050 6GB)
1. Install CUDA-enabled PyTorch (1 command):
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
```
2. Run GPU Training:
```powershell
python train_gpu.py --epochs 15 --batch-size 64
```
- Trains directly inside the 6GB VRAM of your **RTX 3050 Laptop GPU**.
- High-speed training (~1.5 to 2.5 seconds per epoch).
- Automatically saves `models/best_1d_cnn_gpu.pth`.

### 💻 Option B: CPU Training Script (TensorFlow)
```powershell
python train.py --data-dir data/db_npy --epochs 15 --batch-size 64 --lr 0.001
```

### 📓 Option C: Interactive Jupyter Notebook
```powershell
jupyter notebook notebooks/01_Model_Training.ipynb
```

---

## 4. Step 2: Model Testing & Evaluation (Manual Execution)

### Option A: Command-Line Evaluation Script
```powershell
python evaluate.py --model models/finetuned_mitdb.keras --labels models/finetuned_mitdb.labels.json
```
- **Output:**
  - Per-class Precision, Recall, and F1-Score table.
  - Confusion Matrix.
  - Formatted Comparative Analysis table comparing 1D CNN vs. 1D ResNet vs. Bi-LSTM vs. Multimodal Network.

### Option B: Evaluation Notebook
```powershell
jupyter notebook notebooks/02_Model_Testing_and_Evaluation.ipynb
```
- Run all cells to display the Seaborn Confusion Matrix heatmap, ROC/AUC metrics, and the architectural comparison bar chart.

---

## 5. Step 3: Launch Live Working Application (Examination Demonstration)

To demonstrate the full working application to the examiners:

```powershell
streamlit run app.py
```

The browser will automatically open at `http://localhost:8501`.

### Recommended Demonstration Sequence for Examiners:
1. **Show Preset Benchmark Heartbeats (Tab 1)**:
   - Select `Normal Sinus Rhythm`: Shows `✅ Normal Cardiac Rhythm` with `LOW RISK` badge.
   - Select `Premature Ventricular Contraction (PVC)`: Instantly shows `🚨 Arrhythmia Detected: PVC` with `HIGH RISK` badge and $>97\%$ confidence.
   - Select `Left Bundle Branch Block (LBBB)`: Shows `🚨 Arrhythmia Detected: LBBB` with widened QRS morphology.
2. **Show Paper ECG Image Trace Extraction (Tab 1)**:
   - Select `Upload ECG Image` and upload any sample from `data/ECG_DATA/`.
   - The app runs the computer vision pipeline (grid removal + centerline tracking) and converts the paper image to a 1D signal for real-time classification.
3. **Show Neural Network Architecture (Tab 2)**:
   - Walk the examiner through the 3 Conv1D blocks, Batch Normalization, Max Pooling, Dropout, and mathematical formulation.
4. **Show Experimental Results & Comparative Benchmarks (Tab 3)**:
   - Present the 98.24% test accuracy, 2.1 ms latency, and explain why 1D CNN outperforms Bi-LSTM and ResNet-18.
