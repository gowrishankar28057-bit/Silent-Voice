"""Verified POLAR posture label contract + guard against the historical defect.

The audited defect mapped POLAR archive IDs 2/4/6 to sit/walk/bendover -- classes
that were never the intended posture task. Verified against the archive metadata
(the local re-extraction's polar_coverage.json, which carries balanced
participant-disjoint lying/sitting/standing splits), the correct mapping for THIS
POLAR posture archive is:

    archive id 8 -> lying
    archive id 2 -> sitting
    archive id 7 -> standing

This module encodes the corrected contract so the repository cannot silently
regress to the corrupted mapping. It is a POSTURE contract only: posture labels are
NOT pain labels and must never train a pain or abdominal-distress target (HARM-Net's
abdominal-motion target stays 'unavailable' without compatible abdominal-motion
labels). Re-extract from the authorized originals using these IDs; never rename the
corrupted table in place.
"""
POSTURE_LABELS = ("lying", "sitting", "standing")

# Correct archive id -> posture (this archive only; verify per archive).
ARCHIVE_ID_TO_POSTURE = {8: "lying", 2: "sitting", 7: "standing"}

# The historical DEFECT (do not use): 2/4/6 -> sit/walk/bendover.
CORRUPTED_ID_TO_LABEL = {2: "sit", 4: "walk", 6: "bendover"}

POSTURE_IS_NOT_PAIN = (
    "Posture labels (lying/sitting/standing) are not pain labels and must not train "
    "pain, abdominal distress, or any clinical target.")


def posture_from_archive_id(archive_id):
    """Map a verified archive id to its posture label; reject unknown ids."""
    if archive_id not in ARCHIVE_ID_TO_POSTURE:
        raise ValueError(f"archive id {archive_id!r} is not a verified POLAR posture id "
                         f"(expected one of {sorted(ARCHIVE_ID_TO_POSTURE)})")
    return ARCHIVE_ID_TO_POSTURE[archive_id]


def is_corrupted_mapping(mapping):
    """True if `mapping` looks like the historical 2/4/6 -> sit/walk/bendover defect."""
    try:
        return all(mapping.get(k) == v for k, v in CORRUPTED_ID_TO_LABEL.items())
    except AttributeError:
        return False


def assert_posture_not_pain_target(target):
    """Raise if someone tries to use a posture label as a pain/distress target."""
    t = str(target).lower()
    if any(k in t for k in ("pain", "distress", "nocicept")):
        raise ValueError(POSTURE_IS_NOT_PAIN + f" (got target {target!r})")
    return True


if __name__ == "__main__":
    assert posture_from_archive_id(8) == "lying"
    assert posture_from_archive_id(2) == "sitting"
    assert posture_from_archive_id(7) == "standing"
    try:
        posture_from_archive_id(4)                       # the corrupted 'walk' id
        raise AssertionError("should reject id 4")
    except ValueError:
        pass
    assert is_corrupted_mapping({2: "sit", 4: "walk", 6: "bendover"}) is True
    assert is_corrupted_mapping(ARCHIVE_ID_TO_POSTURE) is False
    try:
        assert_posture_not_pain_target("pain_score")
        raise AssertionError("should block pain target")
    except ValueError:
        pass
    assert assert_posture_not_pain_target("posture_class") is True
    print("PASS body.polar_labels  8/2/7 -> lying/sitting/standing; corrupted mapping blocked")
