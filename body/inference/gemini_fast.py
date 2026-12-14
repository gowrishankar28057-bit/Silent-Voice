"""Optional short cloud interpretation. Local detection never waits for this."""
import json, os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from gemini_report import Report

_client=None

def report(evidence):
    global _client
    load_dotenv()
    if _client is None:
        _client=genai.Client(api_key=os.environ['GEMINI_API_KEY'],http_options=types.HttpOptions(timeout=15000))
    model=os.getenv('GEMINI_MODEL','gemini-flash-latest')
    response=_client.models.generate_content(model=model,contents=json.dumps(evidence,separators=(',',':')),config=types.GenerateContentConfig(system_instruction='Research demonstration. In at most 60 words describe only provided observations, uncertainty and caregiver review. Projected hand proximity is not proven touch or pain. Lying-like geometry is not proof of lying. Do not diagnose, prescribe, infer a medical cause or recommend moving a patient. Do not contradict observed region or fill missing evidence.',response_mime_type='application/json',response_schema=Report))
    result=Report.model_validate_json(response.text).model_dump()
    result.update(pain_status='undetermined',medical_cause='undetermined',caregiver_review_required=True)
    return result

if __name__=='__main__':
    print(json.dumps(report({'posture':'sitting','event':{'region':'left_shoulder','source':'simulated test'},'pain_status':'undetermined','medical_cause':'undetermined'}),indent=2))
