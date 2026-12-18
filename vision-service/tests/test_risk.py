from math import inf
from app.risk import calculate_ttc, classify_risk

def test_ttc_converts_distance_and_speed():
    assert calculate_ttc(10, 5) == 2

def test_zero_speed_is_infinite():
    assert calculate_ttc(10, 0) == inf

def test_classification_is_explicitly_video_derived():
    assert classify_risk(10, 5).source == "video-derived"
