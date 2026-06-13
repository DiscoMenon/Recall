import os
from dotenv import load_dotenv
from openai import OpenAI
import json

load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

def load_transcript(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

def classify_content(transcript):
    model = "openrouter/free"
    
    prompt = f"""You are analyzing a transcript. Based on the content, classify it as one of:
- meeting (work discussion, decisions, action items, multiple participants)
- lecture (educational content, one main speaker explaining concepts)
- podcast (casual conversation, opinions, interviews)

Respond with ONLY one word: meeting, lecture, or podcast.

Transcript:
{transcript[:2000]}"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content.strip().lower()

def save_results(content_type, extraction, output_path="data/output.json"):
    data = {
        "content_type": content_type,
        "extraction": extraction
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to {output_path}")

def extract_content(transcript, content_type):
    model = "openrouter/free"
    
    if content_type == "meeting":
        extraction_prompt = f"""Analyze this meeting transcript and extract the following. Be precise and only include what is explicitly stated.

        
        
TRANSCRIPT:
{transcript}

Extract and return in this exact format:

SUMMARY:
(2-3 sentence overview of what the meeting was about)

DECISIONS MADE:
- (list each decision that was explicitly made)

ACTION ITEMS:
- (person if mentioned): (what needs to be done)

OPEN QUESTIONS:
- (questions raised that were not resolved)

KEY DEADLINES:
- (any dates or deadlines mentioned)"""

    elif content_type == "lecture":
        extraction_prompt = f"""Analyze this lecture transcript and extract the following. Be precise.

TRANSCRIPT:
{transcript}

Extract and return in this exact format:

SUMMARY:
(2-3 sentence overview of the lecture)

KEY CONCEPTS:
- (list main concepts explained)

IMPORTANT POINTS:
- (critical facts or ideas the lecturer emphasized)

OPEN QUESTIONS:
- (questions raised or left for the student to think about)

HOMEWORK/TASKS:
- (any assignments or tasks mentioned)"""

    else:  # podcast
        extraction_prompt = f"""Analyze this podcast transcript and extract the following.

TRANSCRIPT:
{transcript}

Extract and return in this exact format:

SUMMARY:
(2-3 sentence overview)

MAIN TOPICS:
- (list topics discussed)

NOTABLE CLAIMS:
- (speaker if mentioned): (interesting claim or take)

RESOURCES MENTIONED:
- (any books, tools, people, links mentioned)"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": extraction_prompt}
        ]
    )

    return response.choices[0].message.content.strip()

def process_transcript(filepath):
    print(f"Loading transcript from {filepath}...\n")
    transcript = load_transcript(filepath)
    
    print("Classifying content type...")
    content_type = classify_content(transcript)
    print(f"Detected: {content_type}\n")
    
    print("Extracting structured information...")
    extraction = extract_content(transcript, content_type)
    
    print("=" * 50)
    print(f"CONTENT TYPE: {content_type.upper()}")
    print("=" * 50)
    print(extraction)
    save_results(content_type, extraction)
    return content_type, extraction

if __name__ == "__main__":
    process_transcript("data/sample.txt")