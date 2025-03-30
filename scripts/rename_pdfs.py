import os

# Directory where your files are located
directory_path = 'data/worddocs'

# List all files in the directory
files_in_directory = os.listdir(directory_path)

# Loop through each file
for file_name in files_in_directory:
    file_path = os.path.join(directory_path, file_name)
    
    # Check if the file has a .pdf extension
    if file_name.lower().endswith('.pdf'):
        # Renaming the file to .docx
        new_name = file_name.replace('.pdf', '.docx')
        new_path = os.path.join(directory_path, new_name)
        
        # Rename the file
        os.rename(file_path, new_path)
        print(f"Renamed {file_name} to {new_name}")
