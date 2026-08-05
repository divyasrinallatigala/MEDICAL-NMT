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

```mermaid
graph TD
    A[Input: PDF / Image / Text] --> B[OCR Extraction: PyMuPDF / pytesseract]
    B --> C[Simplification: flan-t5-base]
    C --> D[UMLS Jargon Resolver:<br>145 entries + 100+ manual corrections]
    D --> E[Translation: NLLB-200 Telugu]
    E --> F[Output: Simplified English + Telugu]

    %% High-contrast accessible color styling
    style A fill:#1e3a8a,stroke:#0d9488,stroke-width:2px,color:#fff
    style B fill:#0f172a,stroke:#334155,stroke-width:1px,color:#fff
    style C fill:#0f172a,stroke:#334155,stroke-width:1px,color:#fff
    style D fill:#0f172a,stroke:#334155,stroke-width:1px,color:#fff
    style E fill:#0f172a,stroke:#334155,stroke-width:1px,color:#fff
    style F fill:#0d9488,stroke:#1e3a8a,stroke-width:2px,color:#fff
```

### Pipeline Steps

1. **Input Phase**
   * Accepts medical documents in PDF, image, or raw text formats.
2. **OCR Extraction**
   * Extracts text from visual formats using `PyMuPDF` and `pytesseract`.
3. **Simplification**
   * Simplifies complex medical narratives using the `flan-t5-base` language model.
4. **Medical Jargon Resolution**
   * Maps terms using a UMLS Jargon Resolver containing 145 core entries and over 100 manual text corrections.
5. **Language Translation**
   * Translates the simplified content using the `NLLB-200` model specifically fine-tuned/targeted for Telugu.
6. **Final Output**
   * Delivers the finalized, easy-to-read content in both **Simplified English** and **Telugu**.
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
