import os,json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel
from typing import Literal

class Report(BaseModel):
    observation: str
    limitations: list[str]
    review: Literal['review_positioning_and_existing_care_plan','seek_caregiver_assessment','insufficient_evidence']

def report(evidence):
    load_dotenv()
    client=genai.Client(api_key=os.environ['GEMINI_API_KEY'])
    response=client.models.generate_content(model=os.getenv('GEMINI_MODEL','gemini-flash-latest'),contents='Summarize only this simulated or non-identifying movement evidence: '+json.dumps(evidence),config=types.GenerateContentConfig(system_instruction='Research demo. Do not diagnose pain or its cause, prescribe treatment, recommend moving a patient, or assume missing data. Describe evidence and uncertainty only. Caregiver review is required.',response_mime_type='application/json',response_schema=Report))
    result=Report.model_validate_json(response.text).model_dump()
    result.update({'pain_status':'undetermined','medical_cause':'undetermined','caregiver_review_required':True})
    return result

if __name__=='__main__':
    print(json.dumps(report({'posture':'lying','observed_seconds':20,'source':'simulated demonstration','facial_evidence':'not available','sensor_evidence':'not available'}),indent=2))
