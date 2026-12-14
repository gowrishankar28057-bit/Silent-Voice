import os, json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel
from typing import Literal
from pathlib import Path

class Summary(BaseModel):
    observation: Literal['still','repositioning','repeated_movement','guarding_like','uncertain']
    review_priority: Literal['routine_review','caregiver_review']
    limitation: Literal['cause_and_pain_not_established']

def summarize(pattern,score):
    load_dotenv(Path(__file__).with_name('.env'))
    if not os.getenv('GEMINI_API_KEY') or not os.getenv('GEMINI_MODEL'):
        raise RuntimeError('Configure .env first')
    client=genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    evidence={'observed_model_pattern':pattern,'uncalibrated_model_score':round(score,2),'pain_signal':'not_connected','source':'consenting volunteer prototype'}
    response=client.models.generate_content(model=os.environ['GEMINI_MODEL'],contents=json.dumps(evidence),config=types.GenerateContentConfig(system_instruction='Summarize only observed evidence. Do not infer disease, pain, injury, or treatment. Use the provided movement pattern unchanged. Return routine_review for still, otherwise caregiver_review. The cause of pain is not established. No action to move or treat a patient.',response_mime_type='application/json',response_schema=Summary))
    data=Summary.model_validate_json(response.text)
    if data.observation!=pattern or data.review_priority!=('routine_review' if pattern=='still' else 'caregiver_review'): raise ValueError('Unexpected model output')
    return data.model_dump_json()
