"""Explanation engine: deterministic local explanations, optional Gemini layer.

The PRIMARY assessment always comes from the model outputs + deterministic decision
engine. This layer only phrases a structured explanation:
  * observed indicators
  * evidence source (live / recorded / simulated)
  * important uncertainty
  * suggested caregiver assessment
It never overrides model availability, invents measurements, or recommends
medication/dosage/treatment. Only minimal, non-identifying fields are ever passed to
an external API, and only when GEMINI is explicitly enabled with a key; otherwise the
deterministic local explanation is used.
"""
import os

DISCLAIMER = ("Research prototype. Not a clinical determination. Evidence may be "
              "simulated. Missing evidence is 'unavailable', not pain-free.")


class ExplanationEngine:
    """`gemini_transport(prompt_fields) -> str` is injectable for tests; the real
    transport would call the Gemini API. Without an enabled key, local only."""

    def __init__(self, enabled=None, api_key=None, gemini_transport=None, env=None):
        env = env or os.environ
        self.enabled = (str(env.get("GEMINI_ENABLED", "")).lower() in ("1", "true", "yes")
                        if enabled is None else bool(enabled))
        self.api_key = api_key if api_key is not None else env.get("GEMINI_API_KEY", "")
        self.transport = gemini_transport

    def _local(self, status, alert_active, source, model_state, available_modalities,
               region_label=None):
        indicators = []
        if alert_active:
            indicators.append("persistent qualifying windows met the demonstration "
                              "scenario threshold")
        if available_modalities:
            indicators.append("evidence present from: " + ", ".join(sorted(available_modalities)))
        else:
            indicators.append("no fresh modality evidence available")
        suggested = ("Assess the patient directly and follow the approved care protocol."
                     if alert_active else
                     "Continue routine observation; no active alert.")
        return {
            "engine": "local",
            "observed_indicators": indicators,
            "evidence_source": source,
            "model_state": model_state,
            "region_label": region_label,
            "uncertainty": ("High: synthetic/recorded demonstration; not clinically "
                            "validated. Scores are not pain severity."),
            "suggested_assessment": suggested,
            "disclaimer": DISCLAIMER,
        }

    def explain(self, status, alert_active=False, source="simulated",
                model_state="unavailable", available_modalities=None, region_label=None):
        available_modalities = available_modalities or []
        local = self._local(status, alert_active, source, model_state,
                            available_modalities, region_label)
        if not (self.enabled and self.api_key and self.transport):
            return local
        try:                                        # minimal, non-identifying fields only
            fields = {"status": status, "alert_active": bool(alert_active),
                      "source": source, "model_state": model_state,
                      "available_modalities": sorted(available_modalities)}
            text = self.transport(fields)
            out = dict(local)
            out["engine"] = "gemini"
            out["narrative"] = text
            return out                              # structure preserved; model state intact
        except Exception as e:
            local["engine_note"] = f"Gemini unavailable ({type(e).__name__}); local explanation"
            return local


if __name__ == "__main__":
    eng = ExplanationEngine(enabled=False)
    e = eng.explain("alert", alert_active=True, source="simulated",
                    model_state="loaded (synthetic-trained; not clinical)",
                    available_modalities=["spinal"], region_label="schematic-C7")
    assert e["engine"] == "local" and e["suggested_assessment"].startswith("Assess")
    assert "not clinically validated" in e["uncertainty"] or "not clinically" in e["uncertainty"]
    # Gemini layer (mock) preserves structure and never overrides model state
    eng2 = ExplanationEngine(enabled=True, api_key="g-test",
                             gemini_transport=lambda f: "Structured caregiver summary.")
    e2 = eng2.explain("alert", alert_active=True, source="simulated",
                      model_state="unavailable", available_modalities=["body"])
    assert e2["engine"] == "gemini" and e2["model_state"] == "unavailable"
    assert e2["narrative"] == "Structured caregiver summary."
    # failure -> local fallback
    eng3 = ExplanationEngine(enabled=True, api_key="g",
                             gemini_transport=lambda f: (_ for _ in ()).throw(RuntimeError()))
    assert eng3.explain("normal")["engine"] == "local"
    print("PASS explain  local + optional gemini layer (never overrides model state)")
