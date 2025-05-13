import re
import os
import nltk
from langdetect import detect
from sqlalchemy import create_engine, Column, Integer, String, Text, text
from sqlalchemy.orm import declarative_base, sessionmaker
from nltk.tokenize import sent_tokenize
from difflib import SequenceMatcher
from climate_policy_extractor.models import DocChunk, NDCDocumentModel, Base
from datetime import datetime
import glob


nltk.download('punkt', quiet=True)

# SQLAlchemy setup
DATABASE_URL = "postgresql://climate:climate@localhost:5433/climate"
engine = create_engine(DATABASE_URL)

# Ensure database schema is up to date
def ensure_schema_up_to_date():
    """Ensure all required columns exist in the database tables."""
    with engine.connect() as conn:
        # Check if extracted_text_lazy column exists
        result = conn.execute(text("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = 'documents' 
            AND column_name = 'extracted_text_lazy'
        """))
        if not result.fetchone():
            print("Adding extracted_text_lazy column to documents table")
            conn.execute(text("""
                ALTER TABLE documents 
                ADD COLUMN extracted_text_lazy TEXT
            """))
            conn.commit()

        # Check if extracted_text_robust column exists
        result = conn.execute(text("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = 'documents' 
            AND column_name = 'extracted_text_robust'
        """))
        if not result.fetchone():
            print("Adding extracted_text_robust column to documents table")
            conn.execute(text("""
                ALTER TABLE documents 
                ADD COLUMN extracted_text_robust TEXT
            """))
            conn.commit()

# Create tables and ensure schema is up to date
Base.metadata.create_all(engine)
ensure_schema_up_to_date()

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

def create_document_entry(doc_id, source_file):
    """Create a document entry if it doesn't exist."""
    # Extract country and language from filename
    parts = doc_id.split('_')
    country = ' '.join(parts[:-2]).title()  # Everything except last two parts
    language = parts[-2]  # Second to last part
    
    # Check if document exists
    doc = session.query(NDCDocumentModel).filter_by(doc_id=doc_id).first()
    if not doc:
        doc = NDCDocumentModel(
            doc_id=doc_id,
            country=country,
            title=f"NDC Document - {country}",
            url=f"file://{source_file}",  # Local file URL
            language=language,
            submission_date=datetime.now().date(),  # Default date
            file_path=source_file,
            file_size=0,  # Default size
            extracted_text_lazy=None,
            extracted_text_robust=None,
            chunks=None
        )
        session.add(doc)
        session.commit()
        print(f"✅ Created document entry for {doc_id}")
    return doc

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

    # Store full path relative to data directory
    source_file = f"ndc-docs-{source_type}/" + os.path.basename(extracted_text_file)
    
    # Generate doc_id from filename
    doc_id = os.path.basename(extracted_text_file).replace('.txt', '')
    
    # Create document entry first
    create_document_entry(doc_id, source_file)
    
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
    skipped_chunks = 0
    empty_sentences = 0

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
                empty_sentences += 1
                continue
            # Generate unique ID by including source_type
            chunk_id = f"{doc_id}_{source_type}_{len(chunks)}"
            chunks.append({
                "id": chunk_id,
                "doc_id": doc_id,
                "section_heading": heading,
                "content": sentence.strip(),
                "page_number": current_page if not is_word_doc else -1,
                "paragraph_number": paragraph_number,
                "source_file": source_file,
                "chunk_index": len(chunks),
                "chunk_metadata": {
                    "language": language,
                    "source_type": source_type,
                    "tokens": [],  # Move tokens to metadata
                    "entities": []  # Move entities to metadata
                }
            })

        paragraph_number += 1

    print(f"📊 Chunk Statistics:")
    print(f"✅ Total chunks created: {len(chunks)}")
    print(f"⚠️ Empty sentences skipped: {empty_sentences}")
    print(f"⚠️ Other skipped chunks: {skipped_chunks}")

    try:
        inserted_count = 0
        for chunk in chunks:
            try:
                doc_chunk = DocChunk(**chunk)
                session.add(doc_chunk)
                inserted_count += 1
            except Exception as e:
                print(f"❌ Failed to insert chunk {chunk['id']}: {str(e)}")
                skipped_chunks += 1
                continue
        
        session.commit()
        print(f"✅ Successfully inserted {inserted_count} chunks for {extracted_text_file}")
        print(f"⚠️ Total chunks skipped: {skipped_chunks}")
    except Exception as e:
        session.rollback()
        print(f"❌ Error inserting chunks: {e}")
    finally:
        session.close()

# Process both lazy and robust files
lazy_files = glob.glob("data/ndc-docs-lazy/*.txt")
robust_files = glob.glob("data/ndc-docs-robust/*.txt")

# Create list of files with their types
extracted_text_files_and_types = (
    [(f, "lazy") for f in lazy_files] + 
    [(f, "robust") for f in robust_files]
)

print(f"Found {len(lazy_files)} lazy files and {len(robust_files)} robust files")

# Process in batches of 2
batch_size = 2
total_files = len(extracted_text_files_and_types)
total_batches = (total_files + batch_size - 1) // batch_size

for batch_num in range(total_batches):
    start_idx = batch_num * batch_size
    end_idx = min(start_idx + batch_size, total_files)
    batch = extracted_text_files_and_types[start_idx:end_idx]
    
    print(f"\nProcessing batch {batch_num + 1}/{total_batches}")
    print(f"Files {start_idx + 1} to {end_idx} of {total_files}")
    
    for file_path, source_type in batch:
        if os.path.exists(file_path):
            print(f"Processing {source_type} file: {file_path}")
            chunk_and_label_text(file_path, source_type)
        else:
            print(f"❗ Extracted text file not found: {file_path}")
    
    print(f"\nCompleted batch {batch_num + 1}/{total_batches}")
    print("=" * 80)

print("\nAll batches completed!")
