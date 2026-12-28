# Document Image Enhancement

## Demo video

[Watch the demo video](demo/demo.mp4) (1 minute) — the Streamlit app running end to end: selecting a photo from the dataset, producing a clean binary scan, comparing the detected page before and after, and reading the page with Tesseract OCR.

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
- `demo/demo.mp4`: demo video of the app running.
- `REPORT.pdf`: project report (describes the earlier desktop version).
