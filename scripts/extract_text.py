import os
import fitz
import pytesseract
from PIL import Image
from unstructured.partition.auto import partition
import sys

# Force flush output
sys.stdout.reconfigure(line_buffering=True)

# Manual PDF list
# pdf_paths = [
    #"/Users/sumayyamanji/Downloads/DS205/problem-set-2-sumayyamanji/data/pdfs/united_states_of_america_english_20241201.pdf",
    #"/Users/sumayyamanji/Downloads/DS205/problem-set-2-sumayyamanji/data/pdfs/uruguay_spanish_20221201.pdf",
#]

# Uncomment for dynamic folder-based processing
import glob
pdf_paths = glob.glob("data/pdfs/*.pdf")

# --- Filtering keywords ---
contents_keywords = ["Contents", "Index", "Contenido", "Sommaire", "Índice", "Table des matières", "Indice", "Содержание", "فهرس الوثيقة", "目录"]
glossary_keywords = ["Glossary", "Glosario", "Glossaire", "Glosario", "Словарь", "الفهرس", "术语表"]
acknowledgements_keywords = ["Acknowledgements", "Agradecimientos", "Remerciements", "Слова благодарности", "شكر وتقدير", "鸣谢"]
acronyms_keywords = ["Acronyms", "Acrónimos", "Acronymes", "Abreviaturas", "Sigles", "Siglas"]

def is_skippable_page(text):
    lowered = text.lower()
    return any(k.lower() in lowered for k in (
        contents_keywords + glossary_keywords + acknowledgements_keywords + acronyms_keywords
    ))

# --- Lazy extraction ---
def extract_text_lazy(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        page_text = page.get_text("text")
        if not page_text:
            continue
        if is_skippable_page(page_text):
            continue
        text += page_text

    if not text.strip():
        print(f"🧾 OCR fallback for {pdf_path}", flush=True)
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            img = page.get_pixmap()
            img_path = f"page_{page_num}.png"
            img.save(img_path)
            text += pytesseract.image_to_string(Image.open(img_path))
            os.remove(img_path)

    return text

# --- Robust extraction ---
def extract_text_robust(pdf_path):
    elements = partition(filename=pdf_path)
    # Filter out skippable pages and join the text
    filtered_elements = []
    for e in elements:
        if e.text and not is_skippable_page(e.text):
            filtered_elements.append(e.text)
    return "\n".join(filtered_elements)

# --- Main processing loop ---
for method in ["robust"]:  # Only process robust method, keeping lazy commented out
    output_dir = f"data/ndc-docs-{method}"
    os.makedirs(output_dir, exist_ok=True)

    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            print(f"❌ File not found: {pdf_path}", flush=True)
            continue

        print(f"\n📄 Processing: {pdf_path} with method='{method}'", flush=True)

        try:
            # if method == "lazy":
            #     extracted = extract_text_lazy(pdf_path)
            # elif method == "robust":
            extracted = extract_text_robust(pdf_path)
            # else:
            #     raise ValueError("Method must be 'lazy' or 'robust'")

            filename = os.path.splitext(os.path.basename(pdf_path))[0]
            out_path = os.path.join(output_dir, f"{filename}.txt")

            with open(out_path, 'w', encoding='utf-8') as f:
                f.write(extracted)

            print(f"✅ Saved to: {out_path}", flush=True)

        except Exception as e:
            print(f"❌ Error processing {pdf_path}: {e}", flush=True)
