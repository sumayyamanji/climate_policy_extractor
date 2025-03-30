import os
import re
from langdetect import detect
from docx import Document
from tqdm import tqdm  # 🟩 for progress bar

def extract_text_from_docx(file_path):
    doc = Document(file_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return paragraphs

def split_arabic_paragraphs(paragraphs):
    return [(p.strip(), []) for p in paragraphs if len(p.strip()) > 40]

def chunk_and_label_worddoc(file_path, source_type):
    paragraphs_raw = extract_text_from_docx(file_path)

    try:
        language = detect(" ".join(paragraphs_raw[:5]))
    except:
        language = 'en'

    is_arabic = language == 'ar'
    paragraphs = split_arabic_paragraphs(paragraphs_raw) if is_arabic else [(p, []) for p in paragraphs_raw]
    source_file = os.path.basename(file_path)

    output_dir = f"data/ndc-docs-{source_type}"
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, os.path.basename(file_path).replace('.docx', '.txt'))

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n\n".join([p[0] for p in paragraphs]))

    print(f"📝 Saved raw extracted text to {output_path}")
    print(f"📄 Processed Word doc: {file_path} ({source_type}) with {len(paragraphs)} paragraphs")

# Your list of Word docs
worddoc_paths = [
    ("data/worddocs/iraq_arabic_20220601.docx", "robust"),
    ("data/worddocs/iraq_arabic_20220601.docx", "lazy"),
    ("data/worddocs/eswatini_english_20220601.docx", "lazy"),
    ("data/worddocs/eswatini_english_20220601.docx", "robust"),
    ("data/worddocs/israel_english_20220601.docx", "lazy"),
    ("data/worddocs/israel_english_20220601.docx", "robust"),
    ("data/worddocs/mauritius_english_20220601.docx", "lazy"),
    ("data/worddocs/mauritius_english_20220601.docx", "robust"),
]

# Loop with progress bar
for file_path, source_type in tqdm(worddoc_paths, desc="📂 Processing Word Docs", unit="file"):
    if os.path.exists(file_path):
        chunk_and_label_worddoc(file_path, source_type)
    else:
        print(f"❗ Word doc file not found: {file_path}")
