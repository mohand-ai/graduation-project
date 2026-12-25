"""Educational comparison with user-supplied laboratory reference intervals."""
from dataclasses import dataclass, asdict
import math

TESTS = {
    "TSH": "Thyroid function; abnormalities may warrant thyroid assessment.",
    "Vitamin D": "Vitamin D status; interpretation depends on assay and clinical context.",
    "Vitamin B12": "Vitamin B12 status; deficiency can have neurological and hematological effects.",
    "Hemoglobin": "Oxygen-carrying capacity; low values may indicate anemia.",
    "Ferritin": "Iron stores; inflammation can affect interpretation.",
    "Folate": "Folate status; interpretation depends on sample type and context."
}

@dataclass(frozen=True)
class LabResult:
    test: str
    value: float
    unit: str
    lower: float
    upper: float
    status: str
    explanation: str

def analyze_lab(test, value, unit, lower, upper):
    if test not in TESTS:
        raise ValueError("Unsupported test")
    value, lower, upper = map(float, (value, lower, upper))
    if not all(math.isfinite(v) for v in (value, lower, upper)):
        raise ValueError("Values must be finite")
    if min(value, lower, upper) < 0 or lower >= upper:
        raise ValueError("Use nonnegative values and a valid reference interval")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("Provide the unit shared by result and reference interval")
    status = "Below range" if value < lower else "Above range" if value > upper else "Within range"
    return asdict(LabResult(test,value,unit.strip(),lower,upper,status,TESTS[test] + " This comparison does not establish a diagnosis or explain depression. Review with a clinician."))

def analyze_panel(entries):
    return [analyze_lab(**entry) for entry in entries]
