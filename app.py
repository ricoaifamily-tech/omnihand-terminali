import io
import os
import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

app = FastAPI(title="ISAMA AI Camera - Image API")

# যেকোনো ফ্রন্টএন্ড/ওয়েব অ্যাপ থেকে কল করার জন্য CORS অন করা হলো
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def run_zero_dce(img_bgr: np.ndarray) -> np.ndarray:
    """Zero-DCE++ ONNX থাকলে সেটি দিয়ে রাতের আলো বাড়ায়, না থাকলে CLAHE ফলব্যাক।"""
    model_path = os.path.join(MODEL_DIR, "zero_dce_pp.onnx")
    if os.path.exists(model_path):
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
        res = np.transpose(out[0], (1, 2, 0))
        res = np.clip(res * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(res, cv2.COLOR_RGB2BGR)

    # Fallback: রাতের অন্ধকারে ন্যাচারাল ব্রাইটনেস বাড়ানো
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def enhance_moon_zoom(img_bgr: np.ndarray) -> np.ndarray:
    """দূরের জুম বা চাঁদের ছবির জন্য ডিনয়েজ + শার্পনেস।"""
    cleaned = cv2.fastNlMeansDenoisingColored(img_bgr, None, 4, 4, 7, 15)
    gaussian = cv2.GaussianBlur(cleaned, (0, 0), 1.8)
    return cv2.addWeighted(cleaned, 1.6, gaussian, -0.6, 0)


def enhance_portrait(img_bgr: np.ndarray) -> np.ndarray:
    """মেলার ভিড়ে মুখ পরিষ্কার রাখার জন্য হালকা ব্রাইটনেস + সফট ডিনয়েজ।"""
    bright = run_zero_dce(img_bgr)
    return cv2.bilateralFilter(bright, 7, 40, 40)


@app.get("/")
def health_check():
    models_found = os.listdir(MODEL_DIR) if os.path.exists(MODEL_DIR) else []
    return {
        "status": "ok",
        "project": "ISAMA AI Camera (Image API)",
        "loaded_models": models_found,
    }


@app.post("/enhance")
async def enhance_photo(
    file: UploadFile = File(...),
    mode: str = Form("night"),  # "night", "moon", বা "portrait"
):
    contents = await file.read()
    img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Invalid image file"}

    # Render 512 MB RAM সেফটি: খুব বড় ছবি হলে max 1280px এ রিসাইজ
    h, w = img.shape[:2]
    max_dim = 1280
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    if mode == "night":
        out_img = run_zero_dce(img)
        out_img = cv2.fastNlMeansDenoisingColored(out_img, None, 5, 5, 7, 15)
    elif mode == "moon":
        out_img = enhance_moon_zoom(img)
    elif mode == "portrait":
        out_img = enhance_portrait(img)
    else:
        out_img = run_zero_dce(img)

    _, encoded = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/jpeg")
  
