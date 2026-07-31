# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import threading
import time
from unittest.mock import Mock

from relax.core.service import Service


def test_heartbeat_loop_waits_for_ack_and_logs_failure_recovery(monkeypatch):
    service = Service.__new__(Service)
    service.role = "actor"
    service.healthy = Mock()
    service.healthy.update_heartbeat.remote.side_effect = ["first-ref", "second-ref"]
    service._heartbeat_thread = None
    service._stop_heartbeat = threading.Event()
    service.HEARTBEAT_INTERVAL_SECONDS = 0.01
    service.HEARTBEAT_ACK_TIMEOUT_SECONDS = 0.1

    calls = []

    def fake_get(ref, timeout):
        calls.append((ref, timeout))
        if ref == "first-ref":
            raise TimeoutError("simulated timeout")
        service._stop_heartbeat.set()

    monkeypatch.setattr("relax.core.service.ray.get", fake_get)
    warning = Mock()
    info = Mock()
    monkeypatch.setattr("relax.core.service.logger.warning", warning)
    monkeypatch.setattr("relax.core.service.logger.info", info)

    service._start_heartbeat()
    service._heartbeat_thread.join(timeout=1.0)

    assert calls == [("first-ref", 0.1), ("second-ref", 0.1)]
    assert any("Heartbeat delivery failed for actor" in call.args[0] for call in warning.call_args_list)
    assert any("Heartbeat delivery recovered for actor" in call.args[0] for call in info.call_args_list)


def test_stop_heartbeat_interrupts_interval_wait(monkeypatch):
    service = Service.__new__(Service)
    service.role = "actor"
    service.healthy = Mock()
    service.healthy.update_heartbeat.remote.return_value = "ref"
    service._heartbeat_thread = None
    service._stop_heartbeat = threading.Event()
    service.HEARTBEAT_INTERVAL_SECONDS = 60.0
    service.HEARTBEAT_ACK_TIMEOUT_SECONDS = 0.1
    monkeypatch.setattr("relax.core.service.ray.get", lambda ref, timeout: None)

    service._start_heartbeat()
    deadline = time.monotonic() + 1.0
    while not service.healthy.update_heartbeat.remote.called and time.monotonic() < deadline:
        time.sleep(0.01)
    started = time.monotonic()
    service._stop_heartbeat_thread()

    assert time.monotonic() - started < 1.0
