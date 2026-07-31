# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.utils import utils


def test_get_serve_port_defaults_to_8000(monkeypatch):
    monkeypatch.delenv("RELAX_SERVE_PORT", raising=False)

    assert utils.get_serve_port() == 8000
    assert utils.get_serve_http_options() == {"host": "0.0.0.0", "port": 8000}


def test_get_serve_port_uses_environment_override(monkeypatch):
    monkeypatch.setenv("RELAX_SERVE_PORT", "61234")

    assert utils.get_serve_port() == 61234
    assert utils.get_serve_http_options() == {"host": "0.0.0.0", "port": 61234}


@pytest.mark.parametrize("value", ["", "not-a-port", "0", "65536", "-1"])
def test_get_serve_port_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("RELAX_SERVE_PORT", value)

    with pytest.raises(ValueError, match="RELAX_SERVE_PORT"):
        utils.get_serve_port()


@pytest.mark.parametrize(
    ("route_prefix", "expected_suffix"),
    [
        ("", ":61234"),
        ("metrics", ":61234/metrics"),
        ("/metrics", ":61234/metrics"),
    ],
)
def test_get_serve_url_uses_configured_port(monkeypatch, route_prefix, expected_suffix):
    monkeypatch.setenv("RELAX_SERVE_PORT", "61234")
    monkeypatch.setattr(
        utils.ray,
        "nodes",
        lambda: [
            {
                "Alive": True,
                "NodeManagerAddress": "10.0.0.8",
                "Resources": {"node:__internal_head__": 1},
            }
        ],
    )

    assert utils.get_serve_url(route_prefix=route_prefix) == f"http://10.0.0.8{expected_suffix}"
