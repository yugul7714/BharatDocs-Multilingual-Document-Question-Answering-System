from pdf2image import convert_from_path
from pathlib import Path

def pdf_to_images(pdf_path: str, out_dir: str, dpi: int = 300):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pages = convert_from_path(pdf_path, dpi=dpi)
    paths = []
    for i, page in enumerate(pages, start=1):
        p = Path(out_dir) / f"page_{i:03d}.png"
        page.save(p, "PNG")
        paths.append(str(p))
    return paths