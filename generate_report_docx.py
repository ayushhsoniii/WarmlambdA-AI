import os
import sys
from pathlib import Path

# Ensure python-docx is available
try:
    from docx import Document
except ImportError:
    print('python-docx not installed. Install via pip install python-docx')
    sys.exit(1)

# Paths
artifact_dir = Path(os.getenv('AGY_ARTIFACT_DIR', Path.cwd()))
md_path = Path('C:/Users/hp/.gemini/antigravity/brain/8c03bced-f5c6-4cc9-b359-6260deecff50/Warm_Lambda_AI_Extended_Report.md')
output_path = artifact_dir / 'Warm_Lambda_AI_Extended_Report.docx'

if not md_path.is_file():
    print(f'Markdown source not found: {md_path}')
    sys.exit(1)

# Read markdown lines
with md_path.open('r', encoding='utf-8') as f:
    lines = f.readlines()

# Create docx document
doc = Document()

# Simple conversion: treat headings starting with # as heading styles
for line in lines:
    stripped = line.rstrip('\n')
    if stripped.startswith('#'):
        # Count level of heading
        level = len(stripped) - len(stripped.lstrip('#'))
        heading_text = stripped.lstrip('#').strip()
        if level == 1:
            doc.add_heading(heading_text, level=0)
        elif level == 2:
            doc.add_heading(heading_text, level=1)
        elif level == 3:
            doc.add_heading(heading_text, level=2)
        else:
            doc.add_heading(heading_text, level=3)
    elif stripped.startswith('```mermaid'):
        # Skip mermaid block start, capture until closing backticks
        continue
    elif stripped.startswith('```'):
        # Skip code block delimiters
        continue
    elif stripped.strip() == '---':
        # Add a horizontal rule as a line
        doc.add_paragraph('\u2015' * 30)
    elif stripped.strip() == '':
        doc.add_paragraph('')
    else:
        doc.add_paragraph(stripped)

# Save document
doc.save(str(output_path))
print(f'Docx report generated at {output_path}')
