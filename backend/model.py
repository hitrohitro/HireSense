from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import os
import json
import re

base_model = "unsloth/qwen3-4b-instruct-2507-unsloth-bnb-4bit"

# Load model and tokenizer once
tokenizer = AutoTokenizer.from_pretrained(base_model)

model = AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype="auto",
    device_map="auto"
)

adapter_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "quen_lora")).replace("\\", "/")
try:
    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        local_files_only=True
    )
    print("LoRA adapter loaded successfully")
except Exception as e:
    print(f"Warning: Could not load LoRA adapter: {e}")
    print("Using base model without LoRA")


def parse_job_description(jd_text: str) -> dict:
    """
    Parse job description text into structured JSON.
    
    Args:
        jd_text: Job description as plain text
        
    Returns:
        Dictionary with 'title', 'required_skills', 'required_tools', 
        'min_cgpa', 'experience', and 'description'
    """
    prompt = f"""
Job Description:
{jd_text}

Extract structured information from this job description. Output a JSON object with these fields:
- "title": Job title (string)
- "required_languages": Required programming languages (array of strings)
- "required_tools": Required tools/frameworks (array of strings)
- "required_skills": Required skills (array of strings)
- "min_cgpa": Minimum CGPA if mentioned (float or null)
- "min_experience": Minimum experience in years if mentioned (float or null)
- "key_responsibilities": Main responsibilities (array of strings, max 3)
- "description": Brief description (string)

Return ONLY the JSON object, nothing else.
"""

    messages = [
        {
            "role": "system",
            "content": "You are a job description parser. Extract structured information from job postings. Return ONLY valid JSON, no markdown or extra text."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        temperature=0.1
    )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
    
    # Extract JSON from response
    try:
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            return result
        else:
            return {"error": "Could not parse job description", "raw_response": response}
    except json.JSONDecodeError as e:
        return {"error": str(e), "raw_response": response}


def evaluate_resume(resume_json: dict, job_description: str) -> dict:
    """
    Evaluate a resume against a job description.
    
    Args:
        resume_json: Parsed resume as dictionary
        job_description: Job description text
        
    Returns:
        Dictionary with 'score', 'decision', and 'remarks'
    """
    prompt = f"""
Resume:
{json.dumps(resume_json)}

Job Description:
{job_description}
"""

    messages = [
        {
            "role": "system",
            "content": "You are an ATS resume evaluator. Given a candidate resume and a job description, output a JSON object with three fields: 'score' (integer 0-100 reflecting match quality), 'decision' (SHORTLIST if score >= 70, else REJECT), and 'remarks' (a concise explanation covering skill match, CGPA, interest alignment, and project relevance). Return ONLY the JSON object, nothing else."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        temperature=0.1
    )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
    
    # Extract JSON from response
    try:
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            return result
        else:
            return {"error": "Could not parse response", "raw_response": response}
    except json.JSONDecodeError as e:
        return {"error": str(e), "raw_response": response}


if __name__ == "__main__":
    # Test
    sample_resume = {
        "roll_number": "23PT10",
        "cgpa": 7.48,
        "skill_set": {
            "languages": ["Kotlin", "Assembly", "SQL", "C", "Rust"],
            "tools": ["Celery", "Azure", "Kubernetes", "Docker", "Tableau"],
            "platforms": ["Android", "Raspberry Pi"]
        }
    }
    
    sample_jd = "Looking for a Software Development Engineer with Python, Java, SQL skills and experience with Docker and Kubernetes."
    
    result = evaluate_resume(sample_resume, sample_jd)
    print(json.dumps(result, indent=2))