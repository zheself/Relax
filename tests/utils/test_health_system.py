# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio

import ray

from relax.utils import health_system
from relax.utils.health_system import HealthChecker, HealthStatus, ServiceHealthState


def _health_status_instance():
    """Instantiate the class wrapped by @ray.remote without starting Ray."""
    return HealthStatus.__ray_metadata__.modified_class()


def test_claim_stale_services_marks_only_currently_stale(monkeypatch):
    status = _health_status_instance()
    status.state = {
        "stale": ServiceHealthState(last_heartbeat=10.0, task_running=True),
        "fresh": ServiceHealthState(last_heartbeat=125.0, task_running=True),
        "finished": ServiceHealthState(last_heartbeat=10.0, task_running=False),
        "already_unhealthy": ServiceHealthState(last_heartbeat=10.0, task_running=True, healthy=False),
    }
    monkeypatch.setattr(health_system.time, "time", lambda: 131.0)

    stale = status.claim_stale_services()

    assert stale == {"stale": 121.0}
    assert status.state["stale"].healthy is False
    assert status.state["stale"].error == "Heartbeat timeout"
    assert status.state["fresh"].healthy is True
    assert status.state["finished"].healthy is True
    assert status.state["already_unhealthy"].healthy is False


def test_heartbeat_recovery_before_atomic_claim_is_not_stale(monkeypatch):
    status = _health_status_instance()
    status.state["actor"] = ServiceHealthState(last_heartbeat=1.0, task_running=True)

    monkeypatch.setattr(health_system.time, "time", lambda: 130.0)
    status.update_heartbeat("actor", step=3)
    monkeypatch.setattr(health_system.time, "time", lambda: 131.0)

    assert status.claim_stale_services() == {}
    assert status.state["actor"].healthy is True
    assert status.state["actor"].current_step == 3


def test_health_checker_restarts_only_roles_claimed_atomically(monkeypatch):
    class Method:
        def __init__(self, result):
            self.result = result

        def remote(self, *args):
            return self.result

    class FakeStatus:
        get_unhealthy_services = Method([])
        claim_stale_services = Method({"actor": 121.5})

    restarted = []
    checker = HealthChecker(FakeStatus(), on_unhealthy=restarted.append, check_interval=0.01)
    monkeypatch.setattr(ray, "get", lambda value: value)

    def restart_once(role):
        restarted.append(role)
        checker._stop_event.set()

    checker.on_unhealthy = restart_once
    asyncio.run(checker._check_loop())

    assert restarted == ["actor"]
