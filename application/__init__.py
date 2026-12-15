"""SilentVoice local test application (research prototype).

Two explicitly separated modes served on 127.0.0.1 loopback:
  A. LIVE CAMERA/MIC CHECK  -- face + body + sound measured signals from one
     camera and one microphone (no spinal; no pain induction).
  B. NEUROTWIN SPINAL REPLAY -- virtual hammer -> simulated/recorded ESG window ->
     amplifier/ADC -> NSTF-Net (or 'unavailable') -> demo monitor + voice.

Normal means 'no active alert', never 'pain-free'. Alerts in the replay demo are
driven by explicitly-labelled deterministic scenario rules, SEPARATE from any
trained inference, and are simulation alerts only. No patient-connected hardware.
"""
