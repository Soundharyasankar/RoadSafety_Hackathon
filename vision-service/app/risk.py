from dataclasses import dataclass
from math import inf

@dataclass(frozen=True)
class RiskResult:
    ttc_seconds: float
    risk: str
    source: str

def calculate_ttc(distance_meters: float, closing_speed_mps: float) -> float:
    distance = max(0.0, float(distance_meters))
    speed = max(0.0, float(closing_speed_mps))
    return distance / speed if speed else inf

def classify_risk(distance_meters: float, closing_speed_mps: float, source: str = "video-derived") -> RiskResult:
    ttc = calculate_ttc(distance_meters, closing_speed_mps)
    risk = "critical" if ttc <= 2 else "high" if ttc <= 5 else "low"
    return RiskResult(ttc, risk, source)
