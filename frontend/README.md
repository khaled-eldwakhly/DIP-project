# Image Processing Studio

A web app that lets you upload an image (JPG / PNG, RGB or grayscale), choose the result you want, and see the original and processed images side by side. The result can be downloaded as a PNG.

- **Frontend:** Next.js, React, Tailwind CSS
- **Backend:** Python, FastAPI, NumPy, Pillow

## Features

- Grayscale and black & white (thresholding)
- Brighter / darker
- Contrast stretching, histogram equalization, gamma correction
- Noise removal (median), blur (average, Gaussian, Butterworth)
- Edge detection (Sobel, Laplacian)
- Sharpening (Butterworth high pass)
- Ideal and Gaussian low / high pass filters
- Segmentation (edge-based with hole filling, KNN color)

## Requirements

- Python 3.10 or newer
- Node.js 20.9 or newer

## Project Structure

image-project/
├── backend/
│ ├── main.py # API
│ └── filters.py # image processing algorithms
└── frontend/
├── app/page.js # user interface
└── package.json

### 1. Backend

cd backend
python -m venv venv
venv\Scripts\activate
pip install fastapi uvicorn pillow numpy python-multipart

### 2. Frontend

Open a second terminal in the project folder:

cd frontend
npm install

## Running the App

Keep both terminals open.

**Terminal 1 (backend):**

cd backend
venv\Scripts\activate # macOS / Linux: source venv/bin/activate
uvicorn main:app --reload

**Terminal 2 (frontend):**

cd frontend
npm run dev

Open <http://localhost:3000> in your browser.

To stop the app, press `Ctrl + C` in each terminal.

## How to Use

1. Upload a JPG or PNG image.
2. Choose a filter from the list.
3. Click **Apply**.
4. Click **Download** to save the result.
