"""Health monitor: ties modality records to the alert engine + voice notifier.

'Normal' = no active alert (NOT pain-free). 'Unavailable' = insufficient/stale
evidence (NOT a negative finding). In the replay demo the alert is raised from the
explicit scenario rule and labelled a simulation alert; no learned clinical alert
is raised while trained fusion is unavailable. Acknowledge + dedupe + cooldown are
handled by the AlertEngine.
"""
from application.backend.alerts import AlertEngine
from application.backend.voice import VoiceNotifier
from application.backend.explain import ExplanationEngine


class HealthMonitor:
    def __init__(self, alert_engine=None, voice=None, explainer=None):
        self.alerts = alert_engine or AlertEngine()
        self.voice = voice or VoiceNotifier(enable_external=False)
        self.explain = explainer or ExplanationEngine()
        self.last_voice = None
        self.last_explanation = None
        self.last_summary = None

    def ingest_replay(self, step):
        """Feed one NeuroTwin replay step. Uses the demo scenario score, not the
        trained model, to drive the simulation alert."""
        rec = step["record"]
        quality_ok = (rec.get("quality") is not None and rec.get("status") != "error")
        scen = step["scenario"]
        valid = rec.get("status") != "error"
        alert = self.alerts.update(
            p=scen["score"] if valid else None, valid=valid,
            event_id=step["event_id"], quality_ok=quality_ok, label="simulation")
        if alert is not None:
            # simulated spinal replay -> the spinal template; de-identified line
            self.last_voice = self.voice.notify(template="spinal_sim")
            self.last_explanation = self.explain.explain(
                status="alert", alert_active=True, source=step["source"],
                model_state=step["model_state"], available_modalities=["spinal"],
                region_label=scen.get("region_label"))
            alert["voice"] = self.last_voice
            alert["explanation"] = self.last_explanation
        self.last_summary = {
            "event_id": step["event_id"], "condition": step["condition"],
            "source": step["source"], "model_state": step["model_state"],
            "record_status": rec.get("status"), "quality": rec.get("quality"),
            "scenario_qualifying": scen["qualifying"],
        }
        return self.state()

    def state(self):
        active = self.alerts.active()
        if active is not None:
            status = "alert"
        elif self.last_summary and self.last_summary.get("record_status") in ("available", "unavailable") \
                and self.last_summary.get("record_status") != "error" \
                and self.last_summary.get("quality") is not None:
            status = "normal"
        else:
            status = "unavailable"
        return {
            "status": status,                    # normal | alert | unavailable
            "alert_state": self.alerts.state,    # MONITORING|EVALUATING|ALERT_ACTIVE|ACKNOWLEDGED|UNAVAILABLE
            "normal_means": "no active alert (not pain-free)",
            "active_alert": active,
            "last": self.last_summary,
            "voice": self.last_voice,
            "explanation": self.last_explanation,
        }


def live_monitor_state(combined, active_alert=None):
    """Monitor state for the LIVE session from a combined multimodal record.
    Trained fusion is unavailable, so no learned alert is raised here."""
    if active_alert is not None:
        status = "alert"
    elif combined.get("status") == "available":
        status = "normal"
    else:
        status = "unavailable"
    return {"status": status, "normal_means": "no active alert (not pain-free)",
            "fusion_status": combined.get("fusion_status"),
            "active_alert": active_alert,
            "note": "live session: trained fusion unavailable; independent evidence only"}


if __name__ == "__main__":
    from application.backend.replay import SpinalReplay
    import time
    t = {"v": 0.0}
    mon = HealthMonitor(AlertEngine(beta=1.0, persistence_k=3, cooldown_s=10.0,
                                    clock=lambda: t["v"]))
    rp = SpinalReplay(use_checkpoint=False)
    # control windows -> stays normal (no alert)
    for _ in range(3):
        t["v"] += 1
        s = mon.ingest_replay(rp.step("control"))
    assert s["status"] == "normal" and s["active_alert"] is None
    # evoked windows persist -> simulation alert + voice fallback
    for _ in range(3):
        t["v"] += 1
        s = mon.ingest_replay(rp.step("evoked"))
    assert s["status"] == "alert" and s["active_alert"]["kind"] == "simulation-alert"
    assert s["voice"]["mode"] == "local-fallback"
    # acknowledge -> back to normal
    assert mon.alerts.acknowledge(s["active_alert"]["alert_id"])
    assert mon.state()["status"] == "normal"
    # corrupted window -> error, resets persistence, no alert
    mon2 = HealthMonitor(AlertEngine(beta=1.0, persistence_k=2, clock=lambda: t["v"]))
    for _ in range(3):
        t["v"] += 1
        s2 = mon2.ingest_replay(rp.step("evoked", corrupt=True))
    assert s2["status"] == "unavailable" and s2["active_alert"] is None
    print("PASS monitor  normal/alert/ack/unavailable ok; voice=%s" % s["voice"]["mode"])
