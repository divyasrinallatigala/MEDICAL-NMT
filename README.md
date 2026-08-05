# Neural Machine Simplifier (NMS)

> A transformer-based two-stage NLP pipeline that simplifies complex 
> medical text into plain English and translates it into Telugu.

---

##  Live Application

**Try it here:**  
👉 [Medical Text Simplifier](https://huggingface.co/spaces/divdiamo3124/medical-telugu-simplifier)

---

##  About the Project

Healthcare documents are written in complex clinical language that 
patients — especially Telugu-speaking populations in India — struggle 
to understand. NMS solves this by:

1. **Simplifying** complex medical English → plain English (flan-t5-base)
2. **Translating** simplified English → Telugu (NLLB-200-distilled-600M)

---

##  System Architecture
Input (PDF / Image / Text)
↓
OCR Extraction (PyMuPDF / pytesseract)
↓
flan-t5-base Simplification
↓
UMLS Jargon Resolver (145 entries + 100+ manual corrections)
↓
NLLB-200 Telugu Translation
↓
Output: Simplified English + Telugu
---

## 📊 Evaluation Results

| Metric | Score |
|--------|-------|
| SARI | 42.79 |
| BLEU | 34.2 |
| ROUGE-L | 0.58 |
| FKGL Reduction | 1.34 grades |
| Identical Ratio | 0% |

---

## 🛠️ Tech Stack

| Component | Tool |
|-----------|------|
| Simplification Model | flan-t5-base (fine-tuned on Med-EASi) |
| Translation Model | NLLB-200-distilled-600M (fine-tuned on Bhashik Telugu) |
| Post-Processing | UMLS Jargon Resolver |
| OCR | pytesseract + PyMuPDF |
| Web Interface | Gradio 5.x |
| Deployment | HuggingFace Spaces |

---
