# Document Image Enhancement

## Run (VS Code terminal, inside this folder)
    pip install -r requirements.txt
    python -m streamlit run app.py

For OCR, page cropping and rotation install Tesseract once:

    winget install -e --id UB-Mannheim.TesseractOCR

Put dataset images in `dataset/original`, or upload an image in the app.

## Files
- `app.py`: Streamlit app.
- `page_extraction.py`: page detection, perspective correction, orientation, deskew.
- `enhance.py`: adaptive enhancement and binarization.
- `dataset_analysis.py`: image-quality analysis.
- `REPORT.pdf`: project report (describes the earlier desktop version).
