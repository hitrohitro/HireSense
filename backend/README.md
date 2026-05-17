# HireSense - AI-Powered Resume Evaluator

An intelligent resume evaluation system that uses LLMs to match resumes against job descriptions and provide structured feedback.

## Architecture

### Backend
- **model.py**: Loads the Qwen3 LLM and provides the evaluation function
- **parser.py**: Parses PDF resumes into structured JSON format
- **main.py**: Flask API that orchestrates the backend

### Frontend
- **index.html**: Interactive web interface for resume upload and job description input

## Setup

### 1. Create Virtual Environment
```bash
cd backend
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Server
```bash
python main.py
```

The server will start on `http://localhost:5000`

## API Endpoints

### POST `/api/evaluate`
Evaluate a resume against a job description.

**Request:**
- `resume` (file): PDF resume file
- `job_description` (text): Job description text

**Response:**
```json
{
  "status": "success",
  "resume": {
    "roll_number": "23PT10",
    "cgpa": 7.48,
    "skill_set": {...},
    "areas_of_interest": [...],
    "projects": [...]
  },
  "evaluation": {
    "score": 85,
    "decision": "SHORTLIST",
    "remarks": "..."
  }
}
```

### POST `/api/parse-resume`
Parse a resume PDF and return structured data (without evaluation).

**Request:**
- `resume` (file): PDF resume file

**Response:**
```json
{
  "status": "success",
  "resume": {...}
}
```

### GET `/api/health`
Health check endpoint.

## Usage

1. Open browser to `http://localhost:5000`
2. Upload a PDF resume
3. Enter the job description
4. Click "Evaluate Resume"
5. View the match score, decision, and detailed results

## Features

- **Resume Parsing**: Automatically extracts structured information from PDF resumes
- **Skill Matching**: Compares candidate skills with job requirements
- **Scoring Algorithm**: LLM-based scoring that considers:
  - Skill match
  - CGPA vs minimum requirements
  - Project relevance
  - Areas of interest alignment
- **Quick Decision**: SHORTLIST (score ≥ 70) or REJECT
- **Detailed Remarks**: Comprehensive explanation of the decision

## File Structure

```
backend/
├── main.py              # Flask API server
├── model.py             # LLM loading and evaluation
├── parser.py            # Resume PDF parsing
├── index.html           # Frontend UI
├── requirements.txt     # Python dependencies
├── quen_lora/           # LoRA adapter weights
└── uploads/             # Temporary resume uploads
```

## Performance Notes

- **First run**: Model loading takes ~30 seconds
- **Evaluation time**: 
  - With GPU: ~10-30 seconds per resume
  - With CPU: ~5-15 minutes per resume
- **Model**: Qwen3 4B parameters
- **Output**: JSON with match score (0-100) and decision

## Troubleshooting

### Model loading is slow
- This is normal for first run (model download and compilation)
- Subsequent evaluations will be faster

### GPU not being used
- Check CUDA installation: `python -c "import torch; print(torch.cuda.is_available())"`
- Install PyTorch with CUDA support if needed

### Parser errors
- Ensure PDF is valid and readable
- Check PDF is not encrypted or corrupted

## Future Enhancements

- Batch evaluation of multiple resumes
- Customizable scoring weights
- Resume improvement suggestions
- Integration with job boards
- Multi-language support
