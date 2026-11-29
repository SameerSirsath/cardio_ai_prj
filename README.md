# CardioAI: Automated ECG Arrhythmia Detection System
**Course:** Advanced Neural Network Architectures (2307411T)  
**Academic Year:** 2025–2026 | **Final ESE Project Submission**  

An end-to-end Deep Learning system that classifies cardiac arrhythmias from 1-D ECG time series and 2-D paper ECG scans using Deep 1D Convolutional Neural Networks and Multimodal Fusion.

---

## 🚀 Quick Start (Examination Demo)

### 1. Activate Environment
```powershell
cd F:\yashghogare\clone\Arrhythmia_model\project
..\venv\Scripts\Activate.ps1
```

### 2. Launch Streamlit Web Application
```powershell
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📁 Academic Deliverables Summary

| Deliverable | Location | Description |
|---|---|---|
| **Working Application** | [`app.py`](app.py) | Streamlit UI with 1-click test presets, live waveform plot, risk badges, and architecture inspector. |
| **Source Code** | [`src/`](src/) | Clean, modular implementations of preprocessing, 1D CNN models, and inference. |
| **Training Notebook** | [`notebooks/01_Model_Training.ipynb`](notebooks/01_Model_Training.ipynb) | End-to-end training notebook with segmentation, loss curves, and callbacks. |
| **Testing Notebook** | [`notebooks/02_Model_Testing_and_Evaluation.ipynb`](notebooks/02_Model_Testing_and_Evaluation.ipynb) | Evaluation notebook with Confusion Matrix, classification report, and comparative analysis. |
| **Training Script** | [`train.py`](train.py) | Command-line training pipeline on PhysioNet MIT-BIH dataset. |
| **Evaluation Script** | [`evaluate.py`](evaluate.py) | Evaluation script computing accuracy, F1-scores, and benchmark metrics. |
| **Project Presentation** | [`presentation/Presentation_10_Slides.md`](presentation/Presentation_10_Slides.md) | Structured 10-slide presentation deck with speaker notes. |
| **Final Project Report** | [`docs/Final_Project_Report.md`](docs/Final_Project_Report.md) | Complete university academic project report (7 chapters + references). |
| **Viva Guide** | [`docs/Viva_Preparation_Guide.md`](docs/Viva_Preparation_Guide.md) | Top 15 technical viva questions, answers, and individual contribution tables. |
| **Development Workflow** | [`WORKFLOW.md`](WORKFLOW.md) | Step-by-step execution guide for manual code running. |
| **Datasets** | [`data/`](data/) | Complete reconstituted MIT-BIH 1D signals (`db_npy/`) and paper ECG images (`ECG_DATA/`). |
| **Trained Models** | [`models/`](models/) | Serialized weights for 1D CNN (`finetuned_mitdb.keras`) and Multimodal network. |
| **Sample Test Beats** | [`sample_data/`](sample_data/) | Labeled ground-truth samples (Normal, PVC, LBBB, RBBB) for instant demonstration. |

---

## 🔬 Key Experimental Results
- **Overall Accuracy:** 98.24%
- **Macro F1-Score:** 0.978
- **Sensitivity / Recall:** 98.0%
- **Inference Latency:** 2.1 ms
- **Comparative Advantage:** $7\times$ faster than Bi-LSTM and $+2.84\%$ higher accuracy on discrete 360-sample cardiac windows.
