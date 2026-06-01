# PDF Conversion

`pdf_converter.py` converts one PDF into rendered page images. It is meant to
be imported by the PySide6 app, Dataiku code, or tests.

It does not do OCR, FVL extraction, table extraction, or ML classification.

## Use From Python

```python
from pathlib import Path
from mp_cgh.extraction.pdf_converter import convert_pdf_to_images

result = convert_pdf_to_images(
    pdf_path=Path(r"C:\Users\weibo\Downloads\All_Cases\DEID_Case 22.pdf"),
    dpi=300,
)

print(result)
```

## Output Folders

```text
data/results/[YYYY MM DD HHMMSS]/[case_id]/
├── page_images/
│   ├── 0.png
│   ├── 1.png
│   └── ...
├── all_images/
│   └── .gitkeep
├── metadata.json
└── input.pdf
```

`page_images/` stores full rendered PDF pages. `all_images/` is reserved for
future extracted candidate crops such as possible FVL graphs or tables.

If another PDF in the same batch has the same case name, the converter keeps the
folder readable and adds a File Explorer-style suffix:

```text
data/results/[YYYY MM DD HHMMSS]/report/
data/results/[YYYY MM DD HHMMSS]/report (1)/
data/results/[YYYY MM DD HHMMSS]/report (2)/
```

The returned metadata includes `requested_case_id` and `case_id_was_renamed`,
so the PySide6 app can show a simple duplicate-name warning after upload.

## Local Testing

From PowerShell:

```powershell
$env:PYTHONPATH="src"
python -m py_compile src/mp_cgh/extraction/pdf_converter.py
```

For VS Code Run-button testing, use the local manual test block at the bottom
of `pdf_converter.py`. Make sure VS Code is using the project `.venv`
interpreter.
