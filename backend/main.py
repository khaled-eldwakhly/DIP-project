from io import BytesIO
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageOps
from filters import (to_gray, threshold, brighter, darker, contrast_stretching, histogram_equalization, fix_exposure)
from filters import average_filter, median_filter, sobel, laplacian
from filters import (ideal_low, ideal_high, gaussian_low,gaussian_high, butterworth_low, sharpen)
from filters import edge_segmentation, knn_segmentation

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_origin_regex=r"https://frontend-.*\.vercel\.app",
    allow_methods=["*"],
    allow_headers=["*"],
)

FILTERS = {
    "gray": to_gray,
    "binary": threshold,
    "brighter": brighter,
    "darker": darker,
    "stretch": contrast_stretching,
    "equalize": histogram_equalization,
    "exposure": fix_exposure,
    "average": average_filter,
    "median": median_filter,
    "sobel": sobel,
    "laplacian": laplacian,
    "ideal_low": ideal_low,
    "ideal_high": ideal_high,
    "gaussian_low": gaussian_low,
    "gaussian_high": gaussian_high,
    "butterworth_low": butterworth_low,
    "sharpen": sharpen,
    "edge_seg": edge_segmentation,
    "knn_seg": knn_segmentation,
}

@app.post("/process")
def process(file: UploadFile = File(...), filter_name: str = Form(...)):
    if filter_name not in FILTERS:
        raise HTTPException(400, "Unknown filter")

    img = ImageOps.exif_transpose(Image.open(file.file))  # fix phone rotation
    if img.mode != "L":
        img = img.convert("RGB")
    img.thumbnail((600, 600))  # keeps the loops fast

    result = FILTERS[filter_name](np.array(img))

    buffer = BytesIO()
    Image.fromarray(result).save(buffer, format="PNG")
    return Response(buffer.getvalue(), media_type="image/png")
