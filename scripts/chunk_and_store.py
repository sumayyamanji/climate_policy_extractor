import re
import os
import nltk
from langdetect import detect
from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from nltk.tokenize import sent_tokenize
from difflib import SequenceMatcher

nltk.download('punkt', quiet=True)

# SQLAlchemy setup
Base = declarative_base()

class DocumentChunk(Base):
    __tablename__ = 'document_chunks'

    id = Column(Integer, primary_key=True)
    heading = Column(String, nullable=True)
    section_text = Column(Text, nullable=False)
    page_number = Column(Integer, nullable=False)
    paragraph_number = Column(Integer, nullable=False)
    language = Column(String, nullable=False)
    source_file = Column(String, nullable=False)
    source_type = Column(String, nullable=False)

DATABASE_URL = "postgresql://climate:climate@localhost:5433/climate"
engine = create_engine(DATABASE_URL)
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)
session = Session()

def extract_headings_from_lines(lines):
    headings = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if (
            10 < len(line) < 120 and
            (line.isupper() or line.istitle()) and
            re.search(r'[A-Za-z]', line) and
            not re.match(r'^\d+$', line)
        ):
            merged_heading = line
            j = i + 1
            while j < len(lines):
                next_line = lines[j].strip()
                if (
                    10 < len(next_line) < 120 and
                    (next_line.isupper() or next_line.istitle()) and
                    re.search(r'[A-Za-z]', next_line) and
                    not re.match(r'^\d+$', next_line)
                ):
                    merged_heading += ' ' + next_line
                    j += 1
                else:
                    break
            headings.append((i, merged_heading.strip()))
            i = j
        else:
            i += 1
    return headings

def find_nearest_heading(line_number, headings):
    nearest = None
    for idx, heading in headings:
        if idx <= line_number:
            nearest = heading
        else:
            break
    return nearest

def split_arabic_paragraphs(text):
    paras = re.split(r'[\n\r]+', text)
    return [(p.strip(), []) for p in paras if len(p.strip()) > 40]

def split_into_paragraphs(text, is_robust=False, is_arabic=False):
    if is_arabic:
        return split_arabic_paragraphs(text)

    lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    paragraphs = []
    current_paragraph = []
    current_lines = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            if current_paragraph:
                paragraphs.append((' '.join(current_paragraph).strip(), current_lines))
                current_paragraph = []
                current_lines = []
            continue

        if is_robust:
            if current_paragraph and re.search(r'[.?!:]$', current_paragraph[-1].strip()) and re.match(r'^[A-Z]', stripped):
                paragraphs.append((' '.join(current_paragraph).strip(), current_lines))
                current_paragraph = [stripped]
                current_lines = [i]
            else:
                current_paragraph.append(stripped)
                current_lines.append(i)
        else:
            if current_paragraph:
                prev_line = current_paragraph[-1].strip()
                if re.search(r'[.?!:]$', prev_line) and re.match(r'^[A-Z]', stripped):
                    paragraphs.append((' '.join(current_paragraph).strip(), current_lines))
                    current_paragraph = [stripped]
                    current_lines = [i]
                else:
                    current_paragraph.append(stripped)
                    current_lines.append(i)
            else:
                current_paragraph.append(stripped)
                current_lines = [i]

    if current_paragraph:
        paragraphs.append((' '.join(current_paragraph).strip(), current_lines))

    return paragraphs

def find_best_line_index(paragraph, lines):
    best_score = 0
    best_index = 0
    for i, line in enumerate(lines):
        score = SequenceMatcher(None, paragraph[:60].lower(), line.lower()).ratio()
        if score > best_score:
            best_score = score
            best_index = i
    return best_index

def extract_page_number_linewise(lines):
    page_map = {}
    current_page = 1
    max_reasonable_page = len(lines) // 50  
    for idx, line in enumerate(lines):
        match = re.match(r'^\s*(\d{1,3})\s*$', line)
        if match:
            page_num = int(match.group(1))
            if 1 <= page_num <= max_reasonable_page:
                current_page = page_num
        page_map[idx] = current_page
    return page_map

def chunk_and_label_text(extracted_text_file, source_type):
    with open(extracted_text_file, 'r', encoding='utf-8') as file:
        original_text = file.read()

    print(f"\n📄 Processing file: {extracted_text_file} ({source_type})")

    raw_lines = original_text.splitlines()
    headings = extract_headings_from_lines(raw_lines)
    is_robust = source_type == 'robust'

    try:
        doc_language = detect(original_text[:1000])
    except:
        doc_language = 'en'

    is_arabic = doc_language == 'ar'
    paragraphs = split_into_paragraphs(original_text, is_robust=is_robust, is_arabic=is_arabic)
    print(f"📑 Found {len(paragraphs)} paragraphs")
    print(f"📚 First paragraph preview:\n{paragraphs[0][0][:300]}...\n")

    source_file = os.path.basename(extracted_text_file)

    # Identify .docx-derived files that lack page numbers
    word_docs_without_pages = [
        "eswatini_english_20220601.txt",
        "iraq_arabic_20220601.txt",
        "israel_english_20220601.txt",
        "mauritius_english_20220601.txt"
    ]
    is_word_doc = any(name in source_file for name in word_docs_without_pages)

    chunks = []
    paragraph_number = 1
    current_page = 1
    page_map = extract_page_number_linewise(raw_lines)

    for i, (paragraph, line_indices) in enumerate(paragraphs):
        if re.match(r'\[\[\[PAGE_BREAK:\d+\]\]\]', paragraph.strip()):
            new_page = int(re.search(r'\d+', paragraph).group())
            if new_page >= current_page or current_page - new_page <= 2:
                current_page = new_page
            else:
                print(f"⚠️ Ignoring suspicious page jump from {current_page} to {new_page}")
            continue

        if not paragraph.strip():
            continue

        try:
            language = detect(paragraph)
        except:
            language = doc_language

        clean_paragraph = paragraph.replace('\n', ' ').replace('\r', ' ').strip()
        sentences = sent_tokenize(clean_paragraph)

        if is_robust:
            if line_indices:
                current_page = max([page_map.get(idx, current_page) for idx in line_indices])
            line_index = line_indices[0] if line_indices else 0
        else:
            line_index = find_best_line_index(paragraph, raw_lines)
            current_page = page_map.get(line_index, current_page)

        heading = find_nearest_heading(line_index, headings)
        if is_robust and not heading:
            heading = "[robust block]"
        heading = re.sub(r'[^A-Za-z0-9 \-()&]', '', heading) if heading else "[no heading]"

        page_display = current_page if not is_word_doc else "N/A"
        print(f"🧩 Paragraph {paragraph_number} (Page {page_display}) has {len(sentences)} sentences")

        for sentence in sentences:
            if not sentence.strip():
                continue
            chunks.append({
                "heading": heading,
                "section_text": sentence.strip(),
                "page_number": current_page if not is_word_doc else -1,
                "paragraph_number": paragraph_number,
                "language": language,
                "source_file": source_file,
                "source_type": source_type
            })

        paragraph_number += 1

    print(f"✅ Created {len(chunks)} chunks")

    try:
        for chunk in chunks:
            doc_chunk = DocumentChunk(**chunk)
            session.add(doc_chunk)
        session.commit()
        print(f"✅ Successfully inserted chunks for {extracted_text_file}")
    except Exception as e:
        session.rollback()
        print(f"❌ Error inserting chunks: {e}")
    finally:
        session.close()

extracted_text_files_and_types = [
    ("data/ndc-docs-lazy/united_states_of_america_english_20241201.txt", "lazy"),
    ("data/ndc-docs-robust/united_states_of_america_english_20241201.txt", "robust"),
    ("data/ndc-docs-lazy/uruguay_spanish_20221201.txt", "lazy"),
    ("data/ndc-docs-robust/uruguay_spanish_20221201.txt", "robust"),
    ("data/ndc-docs-robust/iraq_arabic_20220601.txt", "robust"),
    ("data/ndc-docs-lazy/iraq_arabic_20220601.txt", "lazy"),
    ("data/ndc-docs-lazy/eswatini_english_20220601.txt", "lazy"),
    ("data/ndc-docs-robust/eswatini_english_20220601.txt", "robust"),
    ("data/ndc-docs-lazy/israel_english_20220601.txt", "lazy"),
    ("data/ndc-docs-robust/israel_english_20220601.txt", "robust"),
    ("data/ndc-docs-lazy/mauritius_english_20220601.txt", "lazy"),
    ("data/ndc-docs-robust/mauritius_english_20220601.txt", "robust"),
]

# Optional: uncomment for full corpus processing
# import glob
# lazy_files = glob.glob("data/ndc-docs-lazy/*.txt")
# robust_files = glob.glob("data/ndc-docs-robust/*.txt")
# extracted_text_files_and_types = [(f, "lazy") for f in lazy_files] + [(f, "robust") for f in robust_files]


for file_path, source_type in extracted_text_files_and_types:
    if os.path.exists(file_path):
        chunk_and_label_text(file_path, source_type)
    else:
        print(f"❗ Extracted text file not found: {file_path}")
