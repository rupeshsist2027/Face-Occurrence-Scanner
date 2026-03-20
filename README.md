# AI Person Occurrence Counter

A high-performance AI-based application that detects and counts occurrences of a specific person within large image datasets using **ArcFace** embeddings and **FastAPI**.

## Features

- **ArcFace Recognition**: Uses state-of-the-art ArcFace embeddings for industry-leading accuracy.
- **FastAPI Backend**: Built for speed and efficiency.
- **Modern UI**: A dark-mode, colorful, responsive dashboard with glassmorphism and real-time result stats.
- **Batch Processing**: Optimized to handle 1000+ images with one-time model loading.
- **Confidence Scoring**: Each match includes a visual bounding box and a matching confidence score (e.g., "High • 92%").
- **Automatic Extraction**: All matched images are highlighted and stored for review.

## Tech Stack

- **Core**: Python 3.10+
- **AI Framework**: DeepFace (ArcFace model)
- **Backend**: FastAPI & Uvicorn
- **Frontend**: HTML5, Tailwind CSS, & Vanilla JS (vivid dark-mode aesthetic)

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/person-occurrence-counter.git
   cd person-occurrence-counter
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv backend/venv
   source backend/venv/bin/activate  # On Windows: backend\venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

To start the server, run the following command from the root directory:

```bash
backend\venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --host 0.0.0.0 --port 8000 --reload
```

Then visit **[http://localhost:8000](http://localhost:8000)** in your browser.

## Project Structure

```
person_counter/
├── backend/
│   ├── face_utils.py        # Core AI matching logic
│   ├── main.py              # FastAPI endpoints
│   ├── templates/
│   │   └── index.html       # Web UI
│   └── uploads/             # Temporary upload storage (auto-cleaned)
├── .gitignore               # Files to ignore in Git
├── README.md                # Project documentation
└── requirements.txt         # Dependency list
```

---
*Created with ❤️ using AI*
