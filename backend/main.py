from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
import json
from parser import parse_resume
from model import evaluate_resume, parse_job_description

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'pdf'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/api/evaluate', methods=['POST'])
def evaluate():
    """
    Evaluate a resume against a job description.
    
    Expected multipart form data:
    - resume (file): PDF file of the resume
    - job_description (text): Job description text
    """
    try:
        # Check if resume file is provided
        if 'resume' not in request.files:
            return jsonify({"error": "No resume file provided"}), 400
        
        file = request.files['resume']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Only PDF files are allowed"}), 400
        
        # Check if job description is provided
        job_description = request.form.get('job_description', '').strip()
        if not job_description:
            return jsonify({"error": "Job description is required"}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Parse resume
        print(f"Parsing resume from {filepath}...")
        resume_json = parse_resume(filepath)
        
        # Parse job description
        print("Parsing job description...")
        jd_json = parse_job_description(job_description)
        
        # Evaluate resume
        print("Evaluating resume against job description...")
        evaluation = evaluate_resume(resume_json, job_description)
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            "status": "success",
            "resume": resume_json,
            "job_description": {
                "original": job_description,
                "parsed": jd_json
            },
            "evaluation": evaluation
        }), 200
    
    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/parse-resume', methods=['POST'])
def parse():
    """
    Parse a resume PDF and return structured JSON.
    
    Expected multipart form data:
    - resume (file): PDF file of the resume
    """
    try:
        if 'resume' not in request.files:
            return jsonify({"error": "No resume file provided"}), 400
        
        file = request.files['resume']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": "Only PDF files are allowed"}), 400
        
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        print(f"Parsing resume from {filepath}...")
        resume_json = parse_resume(filepath)
        
        os.remove(filepath)
        
        return jsonify({
            "status": "success",
            "resume": resume_json
        }), 200
    
    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({"status": "API is running"}), 200


if __name__ == '__main__':
    app.run(debug=True, port=5000)