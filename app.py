import gc
import io
import os
import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

app = FastAPI(title="ISAMA AI Camera - Image API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def run_zero_dce(img_bgr: np.ndarray) -> np.ndarray:
    """রাতের আলো বাড়ানোর জন্য: models/zero_dce_pp.onnx"""
    model_path = os.path.join(MODEL_DIR, "zero_dce_pp.onnx")
    if os.path.exists(model_path):
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
        del sess
        gc.collect()

        res = np.transpose(out[0], (1, 2, 0))
        res = np.clip(res * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(res, cv2.COLOR_RGB2BGR)

    # Fallback: CLAHE
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def run_realesrgan_moon(img_bgr: np.ndarray) -> np.ndarray:
    """জুম ও চাঁদের ছবির জন্য: models/realesr-general-x4v3.onnx"""
    model_path = os.path.join(MODEL_DIR, "realesr-general-x4v3.onnx")
    if os.path.exists(model_path):
        # RAM বাঁচাতে ইনপুট ছোট (max 512px) করে x4 আপস্কেল করা হচ্ছে
        h, w = img_bgr.shape[:2]
        if max(h, w) > 512:
            scale = 512 / max(h, w)
            small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            small = img_bgr

        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
        del sess
        gc.collect()

        res = np.transpose(out[0], (1, 2, 0))
        res = np.clip(res * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(res, cv2.COLOR_RGB2BGR)

    # Fallback: Denoise + Unsharp Masking
    cleaned = cv2.fastNlMeansDenoisingColored(img_bgr, None, 4, 4, 7, 15)
    gaussian = cv2.GaussianBlur(cleaned, (0, 0), 1.8)
    return cv2.addWeighted(cleaned, 1.6, gaussian, -0.6, 0)


def run_u2netp_portrait(img_bgr: np.ndarray) -> np.ndarray:
    """DSLR-এর মতো ব্যাকগ্রাউন্ড ব্লার: models/u2netp.onnx"""
    bright = run_zero_dce(img_bgr)
    model_path = os.path.join(MODEL_DIR, "u2netp.onnx")

    if os.path.exists(model_path):
        orig_h, orig_w = bright.shape[:2]
        # U-2-Netp এর ইনপুট সাইজ 320x320
        resized = cv2.resize(bright, (320, 320), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]

        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
        del sess
        gc.collect()

        mask = out[0, 0]
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask = mask[..., None]

        # ব্যাকগ্রাউন্ড ব্লার করে সাবজেক্টের সাথে মেশানো
        blurred_bg = cv2.GaussianBlur(bright, (25, 25), 0)
        blended = (bright * mask + blurred_bg * (1.0 - mask)).astype(np.uint8)
        return blended

    # Fallback: সফট স্কিন ও হালকা ডিনয়েজ
    return cv2.bilateralFilter(bright, 7, 40, 40)


@app.get("/")
def health_check():
    models_found = os.listdir(MODEL_DIR) if os.path.exists(MODEL_DIR) else []
    return {
        "status": "ok",
        "project": "ISAMA AI Camera (Image API)",
        "loaded_models": models_found,
        "modes": ["night", "moon", "portrait"],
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

    # Render 512 MB RAM সেফটি: max 1280px
    h, w = img.shape[:2]
    max_dim = 1280
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    if mode == "night":
        out_img = run_zero_dce(img)
        out_img = cv2.fastNlMeansDenoisingColored(out_img, None, 5, 5, 7, 15)
    elif mode == "moon":
        out_img = run_realesrgan_moon(img)
    elif mode == "portrait":
        out_img = run_u2netp_portrait(img)
    else:
        out_img = run_zero_dce(img)

    _, encoded = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/jpeg")
    
