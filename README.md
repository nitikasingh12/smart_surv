# AI-Powered Smart Surveillance and Object Detection System

A computer vision-based smart surveillance application that analyzes uploaded images and videos through a modular pipeline of image processing, feature extraction, face detection, object detection, motion analysis, object tracking, and Optical Character Recognition (OCR).

Built using **Python, Flask, OpenCV, YOLO, PyTorch, and Supabase**, the application provides an interactive web dashboard for visual analysis, processing progress, detection summaries, and result management.

---

## Overview

Traditional surveillance footage often requires manual inspection, making the identification and review of visual events time-consuming.

This project integrates multiple computer vision techniques into a unified web application that automatically processes uploaded visual media, detects objects and faces, analyzes motion, tracks objects across frames, and extracts text using OCR.

The system is designed with a modular architecture that combines a Flask backend, a browser-based dashboard, a computer vision processing pipeline, and optional cloud storage integration.

## Features

- **Image Processing:** Preprocessing and enhancement of input frames.
- **Image Segmentation:** Image region separation with optional K-Means clustering.
- **HOG Feature Extraction:** Extracts Histogram of Oriented Gradients features.
- **ORB Feature Extraction:** Detects keypoints and computes image descriptors.
- **Face Detection:** Detects faces using Haar Cascade classifiers.
- **Object Detection:** Detects objects using YOLO with PyTorch.
- **Motion Detection:** Detects movement using MOG2 background subtraction and optical flow.
- **Object Tracking:** Tracks detected objects across video frames.
- **Optical Character Recognition:** Extracts text from selected frames using Tesseract OCR.
- **Interactive Dashboard:** Displays analysis progress, live frame previews, and result summaries.
- **Analysis History:** Stores analysis records and frame-level statistics using Supabase.
- **Result Storage:** Stores processed videos, reports, and images in cloud storage.
- **Command-Line Execution:** Runs the computer vision pipeline independently of the web interface.
- **Docker Deployment:** Containerized application deployment using Docker and Render.

---

## System Architecture

```mermaid
flowchart TD
    A[User Uploads Image or Video] --> B[Flask Application]
    B --> C[Background Processing Job]
    C --> D[Computer Vision Pipeline]

    D --> E[Image Processing]
    E --> F[Image Segmentation]
    F --> G[HOG and ORB Features]
    G --> H[Face Detection]
    H --> I[YOLO Object Detection]
    I --> J[Motion Analysis]
    J --> K[Object Tracking]
    K --> L[OCR]

    L --> M[Analysis Summary]
    M --> N[Web Dashboard]
    M --> O[Supabase Database]
    M --> P[Supabase Storage]
```

## Workflow

1. The user uploads an image or video through the web interface.
2. The frontend sends the uploaded file and analysis options to the Flask backend.
3. The backend creates a processing job and returns a unique job ID.
4. The computer vision pipeline processes the uploaded media through its analysis modules.
5. Processing progress and frame-level statistics are updated.
6. The frontend retrieves processing status and the latest preview frames.
7. The final analysis summary and generated files are displayed.
8. If Supabase is configured, analysis records, frame statistics, and result files are stored for future access.

---

## Computer Vision Modules

| Module | Technique | Purpose |
|---|---|---|
| Image Processing | OpenCV | Preprocessing and frame enhancement |
| Segmentation | K-Means (optional) | Region segmentation and clustering |
| HOG | Histogram of Oriented Gradients | Gradient-based feature extraction |
| ORB | Oriented FAST and Rotated BRIEF | Keypoint detection and description |
| Face Detection | Haar Cascade | Face detection in frames |
| Object Detection | YOLO | Object identification and detection |
| Motion Detection | MOG2, Optical Flow | Motion analysis across frames |
| Object Tracking | Tracking module | Tracking detected objects across frames |
| OCR | Tesseract | Text extraction from video frames |

---

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| Flask | Backend web framework |
| OpenCV | Computer vision and image processing |
| YOLO | Object detection |
| PyTorch | Deep learning inference |
| NumPy | Numerical computation |
| HOG | Feature extraction |
| ORB | Feature detection and description |
| Haar Cascade | Face detection |
| MOG2 | Background subtraction |
| Optical Flow | Motion analysis |
| Tesseract OCR | Text extraction |
| HTML | Web interface structure |
| CSS | Interface styling |
| JavaScript | Frontend functionality |
| Supabase | Database and cloud storage |
| PostgreSQL | Database |
| FFmpeg | Video processing support |
| Docker | Containerization |
| Render | Cloud deployment |

---

## Project Structure

```text
ss-web/
│
├── app.py
├── db.py
├── smart_surveillance.py
├── supabase_schema.sql
├── requirements.txt
├── Dockerfile
├── render.yaml
├── .env.example
├── .dockerignore
├── .gitignore
│
├── templates/
│   └── index.html
│
└── static/
    ├── style.css
    └── app.js
```

### File Description

| File | Description |
|---|---|
| `app.py` | Flask application, API routes, and processing job management. |
| `db.py` | Supabase database and storage integration. |
| `smart_surveillance.py` | Core computer vision pipeline and command-line execution. |
| `supabase_schema.sql` | Database tables and storage configuration setup. |
| `requirements.txt` | Required Python packages. |
| `Dockerfile` | Docker container configuration. |
| `render.yaml` | Render deployment configuration. |
| `.env.example` | Environment variable template. |
| `templates/index.html` | Main dashboard interface. |
| `static/style.css` | Frontend styling. |
| `static/app.js` | Frontend logic and API communication. |

---

## Installation and Setup

### Prerequisites

- Python 3.9 or newer
- Git
- Tesseract OCR (optional)
- FFmpeg (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/nitikasingh12/ss-web.git
cd ss-web
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file using the provided example.

```bash
copy .env.example .env
```

On Linux or macOS:

```bash
cp .env.example .env
```

Configure your Supabase credentials if database and cloud storage integration are required.

### 6. Run the Application

```bash
python app.py
```

Open the application in your browser:

```text
http://localhost:8000
```

---

## Supabase Configuration

Supabase provides persistent database storage and cloud file storage for the application.

### Setup Instructions

1. Create a project at [Supabase](https://supabase.com).
2. Open the SQL Editor in your Supabase dashboard.
3. Copy the contents of `supabase_schema.sql`.
4. Execute the SQL script.
5. Obtain the Supabase Project URL and server-side API key from your project settings.
6. Configure the credentials in your environment variables.

### Database Structure

| Resource | Description |
|---|---|
| `analyses` | Stores analysis summaries, file information, detection statistics, OCR output, and result URLs. |
| `frame_stats` | Stores frame-level statistics for individual analyses. |
| `results` storage bucket | Stores generated reports, processed videos, and images. |

### Environment Variables

| Variable | Description |
|---|---|
| `SUPABASE_URL` | Supabase project URL. |
| `SUPABASE_SERVICE_KEY` | Server-side Supabase service key. |

> Supabase is optional. The application can run without it, but persistent history and cloud storage will not be available.

> **Security:** Never expose the Supabase service key in frontend JavaScript, public repositories, or committed `.env` files. This key provides privileged access to your project.

---

## Analysis Configuration

The application supports configurable analysis parameters.

| Parameter | Description |
|---|---|
| `max_frames` | Limits the number of video frames processed during analysis. |
| `ocr_every` | Controls how frequently OCR is executed during frame processing. |
| `kmeans` | Enables or disables K-Means segmentation. |

These parameters help control processing time and computational requirements.

---

## API Documentation

The Flask backend exposes endpoints for uploading files, retrieving analysis progress, accessing previews, and managing stored results.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/analyze` | Uploads a file and starts an analysis job. |
| `GET` | `/api/status/<id>` | Retrieves the status and results of a job. |
| `GET` | `/api/live/<id>` | Retrieves the latest preview frame during processing. |
| `GET` | `/files/<id>/<name>` | Accesses generated result files. |
| `GET` | `/api/config` | Retrieves application configuration status. |
| `GET` | `/api/history` | Retrieves saved analysis history. |
| `GET` | `/api/history/<id>/frames` | Retrieves frame statistics for an analysis. |
| `DELETE` | `/api/history/<id>` | Deletes an analysis record and associated stored files. |
| `GET` | `/health` | Health check endpoint for deployment. |

### Example: Upload a Video for Analysis

```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@video.mp4" \
  -F "max_frames=200" \
  -F "ocr_every=30"
```

### Example: Retrieve Processing Status

```bash
curl http://localhost:8000/api/status/JOB_ID
```

Replace `JOB_ID` with the ID returned when the analysis job was created.

---

## Command-Line Execution

The computer vision pipeline can also be executed independently without starting the web application.

```bash
python smart_surveillance.py --source video.mp4 --out output
```

| Argument | Description |
|---|---|
| `--source` | Input video file or supported source. |
| `--out` | Directory where the output will be saved. |

Generated outputs are saved in the specified output directory.

---

## Deployment with Docker and Render

The application supports Docker-based deployment on Render.

### Deployment Steps

1. Push the project repository to GitHub.
2. Ensure the `Dockerfile` and `app.py` are located in the repository root.
3. Open the [Render Dashboard](https://render.com).
4. Create a new Blueprint or Docker Web Service.
5. Connect your GitHub repository.
6. Configure environment variables if Supabase is enabled.
7. Configure the health check endpoint as `/health`.
8. Deploy the application.

### Deployment Considerations

- Docker is used to package the application and its system dependencies.
- Tesseract and FFmpeg may be installed through the Docker configuration.
- YOLO and PyTorch inference require adequate memory.
- A deployment instance with approximately 2 GB RAM or more is recommended for the configured workload.
- The initial deployment may take longer due to dependency installation and model weight downloads.

---

## Troubleshooting

| Issue | Possible Solution |
|---|---|
| Docker build fails | Ensure the Dockerfile is in the repository root. |
| Application crashes during processing | Check memory usage and consider a larger deployment instance. |
| OCR is not working | Install Tesseract and configure the system PATH. |
| History is unavailable | Check Supabase credentials and configuration. |
| Database insertion fails | Verify the SQL schema and database connection. |
| Storage upload fails | Verify the storage bucket and credentials. |
| Processing is slow | Reduce `max_frames`, increase `ocr_every`, or disable K-Means. |
| Video processing fails | Verify FFmpeg installation and input video compatibility. |

---

## Future Scope

- GPU acceleration for faster inference.
- Live webcam and RTSP stream integration.
- Automated alerts for configurable detection events.
- Email or webhook notifications.
- User authentication and access management.
- Advanced analytics and visualization.
- Enhanced monitoring and reporting.
- Scalable multi-camera support.

---

## Limitations

- Processing speed depends on available hardware and video resolution.
- YOLO inference is configured for CPU-based processing in the documented setup.
- OCR performance depends on image quality and text visibility.
- Persistent analysis history requires Supabase configuration.
- The system currently focuses on uploaded image and video analysis rather than a complete live CCTV monitoring infrastructure.

---

## Author

**Nitika Singh**

B.Tech Computer Science Engineering | Artificial Intelligence & Machine Learning

- GitHub: [@nitikasingh12](https://github.com/nitikasingh12)

---

## Disclaimer

This project is intended for educational, research, and computer vision experimentation purposes. Detection results may contain errors and should not be considered definitive evidence. Any real-world surveillance implementation should comply with applicable privacy laws, ethical guidelines, and consent requirements.

---

<sub>Developed as a computer vision and AI-based smart surveillance project.</sub>
