import pytest

from app.near_miss_detection import NearMissConfig, NearMissEventDetector


def interaction(
    pedestrian_id=1,
    vehicle_id=8,
    vehicle_class="car",
    timestamp=1.0,
    risk="HIGH",
    conflict=True,
    time_to_conflict=0.4,
    status="approaching",
):
    return {
        "pedestrian_track_id": pedestrian_id,
        "vehicle_track_id": vehicle_id,
        "vehicle_class": vehicle_class,
        "timestamp": timestamp,
        "risk_level": risk,
        "trajectory_conflict": conflict,
        "estimated_time_to_conflict": time_to_conflict,
        "interaction_status": status,
    }


def test_high_observation_creates_candidate_event():
    detector = NearMissEventDetector()
    update = detector.process_interaction(interaction())
    assert update.action == "created"
    assert update.event.event_status == "ACTIVE"
    assert update.event.observation_count == 1


def test_repeated_high_observations_update_one_event():
    detector = NearMissEventDetector()
    first = detector.process_interaction(interaction(timestamp=1.0))
    second = detector.process_interaction(interaction(timestamp=1.1, time_to_conflict=0.2))
    assert second.action == "updated"
    assert second.event.event_id == first.event.event_id
    assert second.event.observation_count == 2
    assert second.event.minimum_estimated_time_to_conflict == 0.2


def test_different_pairs_and_vehicle_classes_are_isolated():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(pedestrian_id=1, vehicle_id=8))
    detector.process_interaction(
        interaction(pedestrian_id=2, vehicle_id=12, vehicle_class="truck")
    )
    events = detector.get_active_events()
    assert {(event.pedestrian_track_id, event.vehicle_track_id) for event in events} == {
        (1, 8),
        (2, 12),
    }
    assert {event.vehicle_class for event in events} == {"car", "truck"}


@pytest.mark.parametrize("risk", ["MEDIUM", "LOW"])
def test_non_high_risk_does_not_create_event(risk):
    detector = NearMissEventDetector()
    update = detector.process_interaction(interaction(risk=risk))
    assert update.action == "ignored"
    assert detector.summary()["total_events"] == 0


def test_proximity_without_trajectory_conflict_does_not_create_event():
    detector = NearMissEventDetector()
    update = detector.process_interaction(interaction(conflict=False))
    assert update.action == "ignored"


def test_gap_within_tolerance_continues_event():
    detector = NearMissEventDetector(NearMissConfig(event_gap_tolerance_seconds=0.5))
    first = detector.process_interaction(interaction(timestamp=1.0))
    second = detector.process_interaction(interaction(timestamp=1.4))
    assert second.event.event_id == first.event.event_id
    assert second.event.observation_count == 2
    assert not detector.get_completed_events()


def test_gap_exactly_at_tolerance_continues_event():
    detector = NearMissEventDetector(NearMissConfig(event_gap_tolerance_seconds=0.5))
    first = detector.process_interaction(interaction(timestamp=1.0))
    second = detector.process_interaction(interaction(timestamp=1.5))
    assert second.event.event_id == first.event.event_id
    assert second.event.observation_count == 2


def test_gap_beyond_tolerance_closes_and_starts_new_event():
    detector = NearMissEventDetector(NearMissConfig(event_gap_tolerance_seconds=0.5))
    first = detector.process_interaction(interaction(timestamp=1.0))
    second = detector.process_interaction(interaction(timestamp=2.0))
    assert second.action == "created"
    assert second.event.event_id != first.event.event_id
    assert second.closed_events[0].event_id == first.event.event_id
    assert second.closed_events[0].end_timestamp == 1.0


def test_new_event_after_explicit_closure_has_distinct_id():
    detector = NearMissEventDetector()
    first = detector.process_interaction(interaction(timestamp=1.0))
    detector.finalize()
    second = detector.process_interaction(interaction(timestamp=2.0))
    assert second.event.event_id != first.event.event_id
    assert len(detector.get_completed_events()) == 1


def test_finalize_closes_active_events_and_preserves_duration():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(timestamp=2.0))
    detector.process_interaction(interaction(timestamp=2.4))
    completed = detector.finalize()
    assert len(completed) == 1
    assert completed[0].event_status == "CLOSED"
    assert completed[0].end_timestamp == 2.4
    assert completed[0].duration_seconds == pytest.approx(0.4)
    assert not detector.get_active_events()


def test_single_observation_and_repeated_finalize_have_zero_duration():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(timestamp=2.0))
    first_finalize = detector.finalize()
    second_finalize = detector.finalize()
    assert first_finalize[0].duration_seconds == 0.0
    assert second_finalize == []
    assert detector.summary()["closed_events"] == 1


def test_peak_status_and_minimum_time_are_preserved():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(timestamp=1.0, time_to_conflict=0.8))
    detector.process_interaction(
        interaction(timestamp=1.1, time_to_conflict=0.2, status="urgent")
    )
    event = detector.get_active_events()[0]
    assert event.minimum_estimated_time_to_conflict == 0.2
    assert event.peak_interaction_status == "urgent"
    assert event.interaction_status_history == ["approaching", "urgent"]


@pytest.mark.parametrize(
    "payload",
    [
        interaction(pedestrian_id=None),
        interaction(vehicle_id="bad"),
        interaction(timestamp=None),
        interaction(timestamp=float("nan")),
        interaction(time_to_conflict=None),
        interaction(time_to_conflict=float("inf")),
    ],
)
def test_invalid_observations_are_ignored(payload):
    detector = NearMissEventDetector()
    assert detector.process_interaction(payload).action == "ignored"
    assert detector.summary()["total_events"] == 0


def test_boolean_and_string_ids_or_timestamps_are_invalid():
    detector = NearMissEventDetector()
    assert detector.process_interaction(
        interaction(pedestrian_id=True)
    ).action == "ignored"
    assert detector.process_interaction(
        interaction(vehicle_id="8")
    ).action == "ignored"
    assert detector.process_interaction(
        interaction(timestamp=True)
    ).action == "ignored"
    assert detector.process_interaction(
        interaction(timestamp="1.0")
    ).action == "ignored"


def test_boolean_and_string_conflict_times_are_invalid():
    detector = NearMissEventDetector()
    assert detector.process_interaction(
        interaction(time_to_conflict=True)
    ).action == "ignored"
    assert detector.process_interaction(
        interaction(time_to_conflict="0.4")
    ).action == "ignored"


def test_out_of_order_and_duplicate_observations_do_not_mutate_event():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(timestamp=2.0))
    duplicate = detector.process_interaction(interaction(timestamp=2.0, time_to_conflict=0.1))
    old = detector.process_interaction(interaction(timestamp=1.0, time_to_conflict=0.1))
    event = detector.get_active_events()[0]
    assert duplicate.action == "ignored"
    assert old.action == "ignored"
    assert event.observation_count == 1
    assert event.minimum_estimated_time_to_conflict == 0.4


def test_summary_reports_counts_groupings_and_durations():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(vehicle_class="car", timestamp=1.0))
    detector.process_interaction(
        interaction(pedestrian_id=2, vehicle_id=9, vehicle_class="bus", timestamp=3.0)
    )
    detector.finalize()
    summary = detector.summary()
    assert summary["total_events"] == 2
    assert summary["active_events"] == 0
    assert summary["closed_events"] == 2
    assert summary["events_by_vehicle_class"] == {"car": 1, "bus": 1}
    assert summary["events_by_risk_level"] == {"HIGH": 2}


def test_repeated_summaries_are_consistent_and_do_not_mutate_history():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(timestamp=1.0))
    first = detector.summary()
    second = detector.summary()
    assert second == first
    second["events"][0]["interaction_status_history"].append("mutated")
    assert detector.summary() == first


def test_finalized_event_is_not_modified_by_later_observation():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(timestamp=1.0))
    finalized = detector.finalize()[0]
    detector.process_interaction(interaction(timestamp=2.0, time_to_conflict=0.1))
    assert finalized.event_status == "CLOSED"
    assert finalized.observation_count == 1
    assert len(detector.get_completed_events()) == 1
    assert len(detector.get_active_events()) == 1


def test_out_of_order_observation_after_finalize_does_not_create_event():
    detector = NearMissEventDetector()
    detector.process_interaction(interaction(timestamp=2.0))
    detector.finalize()
    update = detector.process_interaction(interaction(timestamp=1.0))
    assert update.action == "ignored"
    assert detector.summary()["total_events"] == 1


def test_config_rejects_invalid_gap_tolerance():
    with pytest.raises(ValueError):
        NearMissConfig(event_gap_tolerance_seconds=-1)
    with pytest.raises(ValueError):
        NearMissConfig(event_gap_tolerance_seconds=float("inf"))
