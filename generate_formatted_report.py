import os
import sys
from pathlib import Path

try:
    from docx import Document
except ImportError:
    print('python-docx not installed')
    sys.exit(1)

# Paths (adjust if needed)
artifact_dir = Path(os.getenv('AGY_ARTIFACT_DIR', Path.cwd()))
orig_docx_path = Path('C:/Users/hp/.gemini/antigravity/brain/8c03bced-f5c6-4cc9-b359-6260deecff50/media_1795758364309_cf87fb6a.docx')
md_path = Path('C:/Users/hp/.gemini/antigravity/brain/8c03bced-f5c6-4cc9-b359-6260deecff50/Warm_Lambda_AI_Extended_Report.md')
output_path = artifact_dir / 'Warm_Lambda_AI_Extended_Report_Formatted.docx'

if not orig_docx_path.is_file():
    print(f'Original template not found: {orig_docx_path}')
    sys.exit(1)
if not md_path.is_file():
    print(f'Markdown source not found: {md_path}')
    sys.exit(1)

# Load original document to copy styles
orig_doc = Document(orig_docx_path)
# Build a map of style names to style objects for quick lookup
style_map = {style.name: style for style in orig_doc.styles}

# Create a new document based on the original (copy sections)
new_doc = Document()
# Copy core properties like default font if needed – we just reuse existing styles.

# Helper to add paragraph with given style name
def add_paragraph(text, style_name=None):
    p = new_doc.add_paragraph(text)
    if style_name and style_name in style_map:
        p.style = style_map[style_name].name
    return p

# Simple conversion from markdown to Word using original style naming conventions
with md_path.open('r', encoding='utf-8') as f:
    lines = f.readlines()

for line in lines:
    stripped = line.rstrip('\n')
    if stripped.startswith('#'):
        level = len(stripped) - len(stripped.lstrip('#'))
        heading_text = stripped.lstrip('#').strip()
        style_name = f'Heading {level}' if f'Heading {level}' in style_map else None
        add_paragraph(heading_text, style_name)
    elif stripped.startswith('```mermaid'):
        # Skip mermaid code block
        continue
    elif stripped.startswith('```'):
        continue
    elif stripped.strip() == '---':
        # Insert a horizontal line using a border bottom on an empty paragraph
        p = new_doc.add_paragraph()
        p.add_run('\u2015' * 30)
    elif stripped.strip() == '':
        new_doc.add_paragraph('')
    else:
        # Normal paragraph
        add_paragraph(stripped, 'Normal')

new_doc.save(str(output_path))
print(f'Formatted DOCX saved to {output_path}')
