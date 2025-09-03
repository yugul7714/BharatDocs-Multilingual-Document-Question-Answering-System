# backend/pipelines/ocr.py
import os

_USE_PADDLE = False
try:
    from paddleocr import PaddleOCR
    _USE_PADDLE = True
except Exception:
    _USE_PADDLE = False

if not _USE_PADDLE:
    import pytesseract
    from PIL import Image

if "TESSDATA_PREFIX" not in os.environ:
    candidate = "/opt/homebrew/share/tessdata"
    if os.path.isdir(candidate):
        os.environ["TESSDATA_PREFIX"] = candidate

_ocr_en = _ocr_hi = None
if _USE_PADDLE:
    try:
        _ocr_en = PaddleOCR(lang="en", use_angle_cls=True)
        _ocr_hi = PaddleOCR(lang="hi", use_angle_cls=True)
    except TypeError:
        _ocr_en = PaddleOCR(lang="en")
        _ocr_hi = PaddleOCR(lang="hi")

def _paddle_run(image_path: str, lang: str):
    o = _ocr_hi if lang == "hi" else _ocr_en
    try:
        result = o.ocr(image_path, cls=True)
    except TypeError:
        result = o.ocr(image_path)
    tokens, full = [], []
    if not result or not result[0]:
        return tokens, ""
    for line in result[0]:
        text = line[1][0]
        conf = float(line[1][1])
        box = [int(v) for pt in line[0] for v in pt]
        tokens.append({"text": text, "bbox": box, "conf": conf})
        full.append(text)
    return tokens, " ".join(full)

def _tesseract_run(image_path: str, lang: str):
    import pytesseract
    from PIL import Image
    tess_lang = "hin" if lang == "hi" else "eng"
    img = Image.open(image_path)
    data = pytesseract.image_to_data(img, lang=tess_lang, output_type=pytesseract.Output.DICT)
    tokens, full = [], []
    for i in range(len(data["text"])):
        txt = data["text"][i].strip()
        if not txt: continue
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        tokens.append({"text": txt, "bbox": [x, y, x + w, y + h], "conf": conf})
        full.append(txt)
    return tokens, " ".join(full)

def run_ocr(image_path: str, lang_hint: str = "en", engine: str = "auto"):
    """
    engine: "auto" | "paddle" | "tesseract"
    """
    use_paddle = (_USE_PADDLE and _ocr_en is not None and engine in ("auto", "paddle"))
    if engine == "tesseract" or not use_paddle:
        return _tesseract_run(image_path, lang_hint)
    return _paddle_run(image_path, lang_hint)