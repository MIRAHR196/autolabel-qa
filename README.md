cat << 'EOF' > README.md
# AutoLabel QA API

Automated image annotation and quality assurance (QA) backend built with **FastAPI**, **YOLOv8**, and **PostgreSQL**. Generates **Label Studio**-compatible bounding box annotations (`rectanglelabels`) and routes low-confidence predictions to a human review queue.

## Features

- **Auto-Annotation (`POST /annotate`)** — Runs YOLOv8 inference on uploaded images, returns Label Studio `rectanglelabels` JSON, assigns `qa_status` (`auto_approved` or `needs_review`), and persists results in PostgreSQL.
- **Visual Preview (`POST /annotate/preview`)** — Returns the annotated JPEG image with bounding boxes and confidence scores rendered.
- **Review Queue (`GET /reviews`)** — Lists all predictions flagged as `needs_review`.
- **QA Approval (`PATCH /reviews/{prediction_id}/approve`)** — Marks a reviewed prediction as approved.

## Tech Stack

- **Backend:** FastAPI, Uvicorn
- **Computer Vision:** Ultralytics YOLOv8
- **Database:** PostgreSQL, SQLAlchemy

## Project Structure

```text
autolabel-qa/
├── main.py             # FastAPI app & API endpoints
├── models.py           # SQLAlchemy database models
├── database.py         # PostgreSQL connection & session setup
├── requirements.txt    # Python dependencies
└── .env                # Environment variables (not tracked by git)

Quick Start
Clone the repository

Bash
git clone [https://github.com/MIRAHR196/autolabel-qa.git](https://github.com/MIRAHR196/autolabel-qa.git)
cd autolabel-qa
Create and activate a virtual environment

Bash
python -m venv venv
source venv/Scripts/activate   # Windows (Git Bash)
# source venv/bin/activate     # Linux / macOS
Install dependencies

Bash
pip install -r requirements.txt
Configure environment variables
Create a .env file in the project root:

Kod parchasi
DATABASE_URL=postgresql://postgres:your_password@localhost:5432/autolabel_qa
(Make sure the autolabel_qa database exists in PostgreSQL.)

Run the server

Bash
uvicorn main:app --reload
Open interactive Swagger docs at http://127.0.0.1:8000/docs.
EOF
