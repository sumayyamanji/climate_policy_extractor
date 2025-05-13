import os
import fitz  # PyMuPDF
import shutil  # For moving files

# Directory where your PDFs are stored
pdf_dir = "data/pdfs"
worddocs_dir = "data/worddocs"  # Directory to move Word documents

# Function to check if a file is a valid PDF
def is_pdf(file_path):
    try:
        # Try to open the file using PyMuPDF (fitz)
        with fitz.open(file_path):
            return True
    except Exception:
        return False

# List all files in the directory
files_in_directory = os.listdir(pdf_dir)

# Check all files in the directory
non_pdf_files = []

# Make sure the worddocs directory exists
if not os.path.exists(worddocs_dir):
    os.makedirs(worddocs_dir)

for file_name in files_in_directory:
    file_path = os.path.join(pdf_dir, file_name)
    
    # Only check files with a .pdf extension
    if file_name.lower().endswith('.pdf'):
        if not is_pdf(file_path):
            non_pdf_files.append(file_name)
            # Move the non-PDF file to the worddocs folder
            shutil.move(file_path, os.path.join(worddocs_dir, file_name))
    else:
        non_pdf_files.append(file_name)
        # Move non-pdf files to the worddocs folder
        shutil.move(file_path, os.path.join(worddocs_dir, file_name))

# Print the files that are not valid PDFs or not PDFs at all
if non_pdf_files:
    print("Non-PDF files found and moved:")
    for file in non_pdf_files:
        print(file)
else:
    print("All files in the directory are valid PDFs.")
