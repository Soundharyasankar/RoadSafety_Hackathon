import copy

import pytest

from app.warning_system import WarningConfig, WarningManager


def interaction(
    pedestrian_id=1,
    vehicle_id=8,
    vehicle_class="car",
    timestamp=1.0,
    risk="HIGH",
    time_to_conflict=0.4,
    status="approaching",
):
    return {
        "pedestrian_track_id": pedestrian_id,
        "vehicle_track_id": vehicle_id,
        "vehicle_class": vehicle_class,
        "timestamp": timestamp,
        "risk_level": risk,
        "estimated_time_to_conflict": time_to_conflict,
        "interaction_status": status,
        "pedestrian_position": {"x": 10.0, "y": 20.0},
        "vehicle_position": {"x": 30.0, "y": 40.0},
    }


def test_high_alert_generation():
    manager = WarningManager()
    update = manager.process_interaction(interaction())
    assert update.action == "created"
    assert update.alert.risk_level == "HIGH"
    assert update.alert.status == "ACTIVE"
    assert update.alert.alert_message.startswith("CRITICAL:")
    assert "image-space time-to-conflict" in update.alert.alert_message


def test_medium_alert_generation():
    manager = WarningManager()
    update = manager.process_interaction(interaction(risk="MEDIUM"))
    assert update.action == "created"
    assert update.alert.risk_level == "MEDIUM"
    assert update.alert.alert_message.startswith("CAUTION:")


def test_low_risk_is_suppressed():
    manager = WarningManager()
    update = manager.process_interaction(interaction(risk="LOW"))
    assert update.action == "ignored"
    assert manager.summary()["total_alerts"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"pedestrian_track_id": None},
        {"vehicle_track_id": "8"},
        {"timestamp": -1},
        {"timestamp": float("nan")},
        {"estimated_time_to_conflict": float("inf")},
        {"estimated_time_to_conflict": True},
    ],
)
def test_missing_or_invalid_data_is_suppressed(changes):
    payload = interaction()
    payload.update(changes)
    manager = WarningManager()
    assert manager.process_interaction(payload).action == "ignored"


def test_missing_conflict_time_is_allowed_and_message_omits_it():
    manager = WarningManager()
    alert = manager.process_interaction(
        interaction(time_to_conflict=None)
    ).alert
    assert alert.estimated_time_to_conflict is None
    assert "image-space time-to-conflict" not in alert.alert_message


def test_alert_ids_are_unique_for_new_alerts():
    manager = WarningManager(WarningConfig(resolution_timeout_seconds=0, cooldown_seconds=0))
    first = manager.process_interaction(interaction(timestamp=1.0)).alert
    manager.advance_time(2.0)
    second = manager.process_interaction(interaction(timestamp=2.0)).alert
    assert first.alert_id != second.alert_id


def test_repeated_interactions_update_without_duplicate_alerts():
    manager = WarningManager()
    first = manager.process_interaction(interaction(timestamp=1.0))
    second = manager.process_interaction(interaction(timestamp=1.1, time_to_conflict=0.2))
    assert second.action == "updated"
    assert second.alert.alert_id == first.alert.alert_id
    assert manager.summary()["total_alerts"] == 1


def test_cooldown_suppresses_recreation_until_elapsed():
    manager = WarningManager(
        WarningConfig(resolution_timeout_seconds=0.5, cooldown_seconds=1.0)
    )
    first = manager.process_interaction(interaction(timestamp=1.0)).alert
    manager.advance_time(1.6)
    suppressed = manager.process_interaction(interaction(timestamp=2.0))
    assert suppressed.action == "suppressed"
    recreated = manager.process_interaction(interaction(timestamp=2.6))
    assert recreated.action == "created"
    assert recreated.alert.alert_id != first.alert_id


def test_independent_pairs_do_not_share_timestamp_ordering():
    manager = WarningManager()
    first = manager.process_interaction(
        interaction(pedestrian_id=1, vehicle_id=8, timestamp=10.0)
    )
    second = manager.process_interaction(
        interaction(pedestrian_id=2, vehicle_id=9, timestamp=1.0)
    )
    assert first.action == "created"
    assert second.action == "created"
    assert len(manager.get_active_alerts()) == 2


def test_stale_observation_cannot_recreate_resolved_alert():
    manager = WarningManager(
        WarningConfig(resolution_timeout_seconds=0.5, cooldown_seconds=0)
    )
    manager.process_interaction(interaction(timestamp=1.0))
    manager.advance_time(2.0)
    stale = manager.process_interaction(interaction(timestamp=1.5))
    assert stale.action == "ignored"
    assert manager.summary()["total_alerts"] == 1


def test_medium_to_high_escalation_updates_alert():
    manager = WarningManager()
    manager.process_interaction(interaction(timestamp=1.0, risk="MEDIUM"))
    update = manager.process_interaction(interaction(timestamp=1.1, risk="HIGH"))
    assert update.action == "updated"
    assert update.alert.risk_level == "HIGH"
    assert update.alert.peak_risk_level == "HIGH"
    assert update.alert.alert_message.startswith("CRITICAL:")


def test_high_to_medium_updates_current_risk_but_retains_peak_risk():
    manager = WarningManager()
    manager.process_interaction(interaction(timestamp=1.0, risk="HIGH"))
    update = manager.process_interaction(interaction(timestamp=1.1, risk="MEDIUM"))
    assert update.action == "updated"
    assert update.alert.risk_level == "MEDIUM"
    assert update.alert.peak_risk_level == "HIGH"
    assert update.alert.alert_message.startswith("CAUTION:")


def test_resolution_timeout_resolves_alert():
    manager = WarningManager(WarningConfig(resolution_timeout_seconds=0.5))
    manager.process_interaction(interaction(timestamp=1.0))
    resolved = manager.advance_time(1.5)
    assert len(resolved) == 1
    assert resolved[0].status == "RESOLVED"
    assert not manager.get_active_alerts()


def test_zero_conflict_time_is_preserved():
    manager = WarningManager()
    alert = manager.process_interaction(
        interaction(time_to_conflict=0)
    ).alert
    assert alert.estimated_time_to_conflict == 0.0
    assert "0.000s" in alert.alert_message


def test_duplicate_and_out_of_order_timestamps_are_ignored():
    manager = WarningManager()
    manager.process_interaction(interaction(timestamp=2.0))
    duplicate = manager.process_interaction(interaction(timestamp=2.0, risk="MEDIUM"))
    older = manager.process_interaction(interaction(timestamp=1.0, risk="MEDIUM"))
    assert duplicate.action == "ignored"
    assert older.action == "ignored"
    assert manager.summary()["total_alerts"] == 1


def test_multiple_pairs_are_isolated():
    manager = WarningManager()
    first = manager.process_interaction(interaction(pedestrian_id=1, vehicle_id=8))
    second = manager.process_interaction(interaction(pedestrian_id=2, vehicle_id=9))
    assert first.alert.alert_id != second.alert.alert_id
    assert len(manager.get_active_alerts()) == 2


def test_finalize_is_idempotent():
    manager = WarningManager()
    manager.process_interaction(interaction(timestamp=1.0))
    first = manager.finalize(2.0)
    second = manager.finalize(3.0)
    assert len(first) == 1
    assert second == ()
    assert manager.summary()["resolved_alerts"] == 1


def test_summary_accuracy():
    manager = WarningManager()
    manager.process_interaction(interaction(timestamp=1.0, risk="HIGH"))
    manager.process_interaction(
        interaction(
            pedestrian_id=2,
            vehicle_id=9,
            vehicle_class="bus",
            timestamp=1.0,
            risk="MEDIUM",
        )
    )
    summary = manager.summary()
    assert summary["total_alerts"] == 2
    assert summary["active_alerts"] == 2
    assert summary["resolved_alerts"] == 0
    assert summary["alerts_by_risk_level"] == {"MEDIUM": 1, "HIGH": 1}


def test_input_interaction_is_not_mutated():
    payload = interaction()
    original = copy.deepcopy(payload)
    WarningManager().process_interaction(payload)
    assert payload == original


def test_invalid_warning_configuration_is_rejected():
    with pytest.raises(ValueError):
        WarningConfig(resolution_timeout_seconds=-1)
    with pytest.raises(ValueError):
        WarningConfig(cooldown_seconds=float("inf"))
