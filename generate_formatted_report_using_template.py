import os
import sys
from pathlib import Path

try:
    from docx import Document
except ImportError:
    print('python-docx not installed')
    sys.exit(1)

# Paths
artifact_dir = Path(os.getenv('AGY_ARTIFACT_DIR', Path.cwd()))
template_path = Path(r'C:\Users\hp\.gemini\antigravity\brain\8c03bced-f5c6-4cc9-b359-6260deecff50\.user_uploaded\media_1795758364309_cf87fb6a.docx')
md_path = Path(r'C:\Users\hp\.gemini\antigravity\brain\8c03bced-f5c6-4cc9-b359-6260deecff50\Warm_Lambda_AI_Extended_Report.md')
output_path = artifact_dir / 'Warm_Lambda_AI_Extended_Report_Formatted.docx'

if not template_path.is_file():
    print(f'Template not found: {template_path}')
    sys.exit(1)
if not md_path.is_file():
    print(f'Markdown source not found: {md_path}')
    sys.exit(1)

# Load template to copy its style definitions
template_doc = Document(template_path)
# Create a new document (starting from a fresh doc but we can copy styles by using template_doc styles)
new_doc = Document()
# Copy all styles from template to new_doc (docx library does not support direct style copy, but we can reuse style names)
style_names = {s.name for s in template_doc.styles}

# Helper to add paragraph with a style if it exists
def add_paragraph(text, style_name=None):
    p = new_doc.add_paragraph(text)
    if style_name and style_name in style_names:
        p.style = style_name
    return p

# Read markdown and translate to Word using common styles (Heading 1-3, Normal)
with md_path.open('r', encoding='utf-8') as f:
    lines = f.readlines()

in_code_block = False
for line in lines:
    stripped = line.rstrip('\n')
    if stripped.startswith('```'):
        # toggle code block handling – we will add as Normal text prefixed with "Code: "
        in_code_block = not in_code_block
        continue
    if in_code_block:
        add_paragraph(stripped, 'Normal')
        continue
    if stripped.startswith('#'):
        level = len(stripped) - len(stripped.lstrip('#'))
        heading = stripped.lstrip('#').strip()
        style = f'Heading {level}'
        add_paragraph(heading, style)
    elif stripped == '---':
        # Horizontal line – use a simple separator line
        add_paragraph('―' * 30, 'Normal')
    elif stripped.strip() == '':
        new_doc.add_paragraph('')
    else:
        add_paragraph(stripped, 'Normal')

new_doc.save(str(output_path))
print(f'Formatted report saved to {output_path}')
