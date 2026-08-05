"""
install libraries
pip install matplotlib seaborn wordcloud evaluate sacrebleu textstat --break-system-packages -q
pip install sacremoses
pip install rouge_score
"""
from datasets import load_dataset
import evaluate, sacrebleu, textstat, numpy as np

dataset  = load_dataset("cbasu/Med-EASi")
val_data = dataset["validation"]

sources     = []
predictions = []
references  = []

print(f"Generating predictions on {len(val_data)} examples...")
for i, ex in enumerate(val_data):
    src  = ex["Expert"]
    pred = simplify(src)
    ref  = ex["Simple"]
    sources.append(src)
    predictions.append(pred if pred.strip() else resolver.apply_to_text(src))
    references.append(ref)
    if i % 20 == 0:
        print(f"  {i}/{len(val_data)}...")