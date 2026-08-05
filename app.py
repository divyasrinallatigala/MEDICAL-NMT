import gradio as gr
import torch, re, json, fitz, os
from PIL import Image
import pytesseract
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from huggingface_hub import hf_hub_download

SIMP_REPO  = "divdiamo3124/medical-simplifier-flan-t5"
TRANS_REPO = "divdiamo3124/medical-telugu-nllb"
SRC_LANG   = "eng_Latn"
TGT_LANG   = "tel_Telu"
PREFIX     = "Simplify this medical sentence for a patient: "

MEDICAL_INDICATORS = [
    "patient","diagnosis","treatment","surgical","clinical",
    "therapy","syndrome","disorder","chronic","acute",
    "infection","inflammation","hemorrhage","hypertension",
    "tachycardia","dyspnea","edema","malignant","benign",
    "excision","resection","biopsy","pathology","prognosis"
]

print("Loading simplification model...")
tokenizer = AutoTokenizer.from_pretrained(SIMP_REPO)
model = AutoModelForSeq2SeqLM.from_pretrained(SIMP_REPO, torch_dtype=torch.float32, low_cpu_mem_usage=True)
model.eval()
print("Loading translation model...")
nllb_tokenizer = AutoTokenizer.from_pretrained(TRANS_REPO)
nllb_model = AutoModelForSeq2SeqLM.from_pretrained(TRANS_REPO, torch_dtype=torch.float32, low_cpu_mem_usage=True)
nllb_model.eval()
map_path  = hf_hub_download(repo_id=SIMP_REPO, filename="manual_map.json")
umls_path = hf_hub_download(repo_id=SIMP_REPO, filename="umls_dict.json")
with open(map_path)  as f: MANUAL_MAP = json.load(f)
with open(umls_path) as f: umls_dict  = json.load(f)
print("All models loaded")

class UMLSJargonResolver:
    def __init__(self, umls_dict, manual_map):
        self.umls   = umls_dict
        self.manual = manual_map
    def apply_to_text(self, text):
        all_terms = list(self.manual.items())
        for term, data in self.umls.items():
            plain = data.get('preferred_name', '')
            defn  = data.get('definition', '')[:50] if data.get('definition') else plain
            if plain and plain.lower() != term.lower():
                all_terms.append((term, plain + ' (' + defn + ')'))
        all_terms.sort(key=lambda x: len(x[0]), reverse=True)
        for term, replacement in all_terms:
            if replacement:
                text = re.sub(r'\b' + re.escape(term) + r'\b', replacement, text, flags=re.IGNORECASE, count=1)
        return text

resolver = UMLSJargonResolver(umls_dict=umls_dict, manual_map=MANUAL_MAP)

def restructure_output(text):
    text = re.sub(r'\bpatients\b', 'people', text, flags=re.IGNORECASE)
    text = re.sub(r'\bpatient\b',  'person', text, flags=re.IGNORECASE)
    text = re.sub(r'\bclinicians\b', 'doctors', text, flags=re.IGNORECASE)
    text = re.sub(r'\bwk\b', 'week',  text, flags=re.IGNORECASE)
    text = re.sub(r'\bmo\b', 'month', text, flags=re.IGNORECASE)
    text = re.sub(r'\byr\b', 'year',  text, flags=re.IGNORECASE)
    text = re.sub(r'\s*;\s*', ', or ', text)
    return text.strip()

def simplify(text):
    inputs = tokenizer(PREFIX + text, return_tensors='pt', max_length=256, truncation=True)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=250, num_beams=5,
            length_penalty=1.5, no_repeat_ngram_size=3,
            repetition_penalty=2.0, early_stopping=False, min_new_tokens=3)
    raw   = tokenizer.decode(outputs[0], skip_special_tokens=True)
    after = resolver.apply_to_text(raw)
    final = restructure_output(after)
    if not final.strip() or final.strip().lower() == text.strip().lower():
        if any(w in text.lower() for w in MEDICAL_INDICATORS):
            final = restructure_output(resolver.apply_to_text(text))
    if not final.strip():
        final = restructure_output(resolver.apply_to_text(text))
    return final

def translate_telugu(text):
    nllb_tokenizer.src_lang = SRC_LANG
    inputs = nllb_tokenizer(text, return_tensors='pt', max_length=256, truncation=True)
    forced_bos = nllb_tokenizer.convert_tokens_to_ids(TGT_LANG)
    with torch.no_grad():
        output = nllb_model.generate(**inputs, forced_bos_token_id=forced_bos,
            max_length=256, num_beams=4, early_stopping=True)
    return nllb_tokenizer.decode(output[0], skip_special_tokens=True)

def extract_from_pdf(file_path):
    try:
        doc = fitz.open(file_path)
        text = ''
        for page in doc:
            text += page.get_text()
        doc.close()
        if os.path.exists(file_path): os.remove(file_path)
        return text.strip()
    except Exception as e:
        return 'PDF error: ' + str(e)

def extract_from_image(img):
    try:
        if img is None: return ''
        text = pytesseract.image_to_string(Image.fromarray(img), lang='eng')
        return text.strip()
    except Exception as e:
        return 'Image error: ' + str(e)

def process_text_input(medical_text):
    if not medical_text or not medical_text.strip():
        return '', '', 'Please enter some text'
    try:
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', medical_text) if s.strip() and len(s.strip()) > 10]
        if not sentences: sentences = [medical_text]
        parts = [simplify(s) for s in sentences[:15]]
        simplified = ' '.join(parts)
        telugu = translate_telugu(simplified[:500])
        return simplified, telugu, 'Done - ' + str(len(sentences)) + ' sentences'
    except Exception as e:
        return '', '', 'Error: ' + str(e)

def process_image_input(img):
    if img is None: return '', '', '', 'No image uploaded'
    try:
        extracted = extract_from_image(img)
        if not extracted.strip(): return '', '', '', 'No text found in image'
        extracted = re.sub(r'\n{2,}', '\n', extracted)
        extracted = re.sub(r' {2,}', ' ', extracted).strip()
        simplified, telugu, status = process_text_input(extracted)
        return extracted, simplified, telugu, status
    except Exception as e:
        return '', '', '', 'Error: ' + str(e)

def process_pdf_path(pdf_path):
    if not pdf_path or not pdf_path.strip(): return '', '', '', 'No PDF path given'
    if not os.path.exists(pdf_path): return '', '', '', 'File not found: ' + pdf_path
    try:
        extracted = extract_from_pdf(pdf_path)
        if not extracted.strip(): return '', '', '', 'No text found in PDF'
        extracted = re.sub(r'\n{2,}', '\n', extracted)
        extracted = re.sub(r' {2,}', ' ', extracted).strip()
        simplified, telugu, status = process_text_input(extracted)
        return extracted, simplified, telugu, status
    except Exception as e:
        return '', '', '', 'Error: ' + str(e)

def clear_text():
    return '', '', '', ''

EXAMPLES = [
    ["The patient was diagnosed with hypermetropia."],
    ["The patient presents with tachycardia and dyspnea."],
    ["The patient has myocardial infarction and hypertension."],
    ["Most strabismus is caused by Refractive error; Muscle imbalance."],
    ["The patient presents with epistaxis and rhinorrhea."],
]

with gr.Blocks(title='Medical Telugu Simplifier', theme=gr.themes.Soft()) as demo:
    gr.Markdown('# Medical Report Simplifier + Telugu Translator')
    gr.Markdown('Upload image of report OR type text | Medical English to Simple English to Telugu')
    gr.HTML('<div style="background:#e8f5e9;border-left:4px solid green;padding:12px;border-radius:6px;margin:10px 0"><b>Your Privacy is Protected</b> — Files deleted immediately. No data stored.</div>')
    with gr.Tabs():
        with gr.TabItem('Upload Report Image'):
            gr.Markdown('Take a photo or upload a scanned image of your medical report')
            img_input     = gr.Image(label='Upload Report Image', type='numpy')
            img_btn       = gr.Button('Extract + Simplify + Translate', variant='primary')
            img_extracted = gr.Textbox(label='Extracted Text', lines=3, interactive=False)
            with gr.Row():
                img_simp  = gr.Textbox(label='Simplified English', lines=4, interactive=False)
                img_tel   = gr.Textbox(label='Telugu Translation', lines=4, interactive=False)
            img_status    = gr.Textbox(label='Status', interactive=False, max_lines=1)
            img_btn.click(fn=process_image_input, inputs=[img_input],
                outputs=[img_extracted, img_simp, img_tel, img_status])
        with gr.TabItem('Type Medical Text'):
            text_input    = gr.Textbox(label='Enter Medical Text', placeholder='Type or paste medical text here', lines=5)
            with gr.Row():
                text_btn  = gr.Button('Simplify + Translate', variant='primary', scale=3)
                text_clr  = gr.Button('Clear', variant='secondary', scale=1)
            with gr.Row():
                text_simp = gr.Textbox(label='Simplified English', lines=4, interactive=False)
                text_tel  = gr.Textbox(label='Telugu Translation', lines=4, interactive=False)
            text_status   = gr.Textbox(label='Status', interactive=False, max_lines=1)
            gr.Markdown('### Examples')
            gr.Examples(examples=EXAMPLES, inputs=[text_input])
            text_btn.click(fn=process_text_input, inputs=[text_input],
                outputs=[text_simp, text_tel, text_status])
            text_clr.click(fn=clear_text,
                outputs=[text_input, text_simp, text_tel, text_status])
            text_input.submit(fn=process_text_input, inputs=[text_input],
                outputs=[text_simp, text_tel, text_status])
    gr.HTML('<div style="font-size:0.82em;color:#888;text-align:center;padding:10px">For educational purposes only. Always consult a qualified doctor.</div>')
demo.launch()