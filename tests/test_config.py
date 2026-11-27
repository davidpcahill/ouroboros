import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from ouroboros.config import EXAMPLE_TOML, Config


def test_example_config_is_valid_and_matches_file():
    Config.model_validate(tomllib.loads(EXAMPLE_TOML))
    root = Path(__file__).resolve().parents[1]
    assert (root / "ouroboros.example.toml").read_text() == EXAMPLE_TOML


def test_relative_paths_resolve_against_config_file(tmp_path):
    p = tmp_path / "sub" / "ouroboros.toml"
    p.parent.mkdir()
    p.write_text('data_dir = "d"\n[research]\ntask_dirs = ["tasks"]\n[sandbox]\nread_paths = ["data"]\n')
    cfg = Config.load(p)
    assert cfg.data_dir == p.parent / "d"
    assert cfg.research.task_dirs == [p.parent / "tasks"]
    assert cfg.sandbox.read_paths == [p.parent / "data"]


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        Config.model_validate({"sandbox": {"netwrok": True}})


def test_web_accepts_booleans():
    assert Config.model_validate({"research": {"web": True}}).research.web == "server"
    assert Config.model_validate({"research": {"web": False}}).research.web == "off"


def test_defaults_keep_functionality_and_human_halting():
    c = Config()
    assert c.research.web == "server" and c.research.web_allowed_domains == []
    assert c.sandbox.allow_package_install
    assert c.safety.watchdog == "alert"
    assert c.safety.max_policy_denials == 0 and c.safety.max_halts_before_stop == 0
    assert c.sandbox.network is False and c.sandbox.harden is True


def test_host_web_guards_and_sandbox_runtime():
    r = Config().research
    assert (r.web_proxy, r.web_on_denied, r.web_min_interval_s) == ("none", "host", 1.0)
    assert Config().sandbox.runtime is None
    c = Config.model_validate({"research": {"web_proxy": "env", "web_on_denied": "url", "web_min_interval_s": 0},
                               "sandbox": {"runtime": "runsc"}})
    assert (c.research.web_proxy, c.research.web_on_denied, c.research.web_min_interval_s) == ("env", "url", 0)
    assert c.sandbox.runtime == "runsc"
    for bad in ({"web_proxy": "system"}, {"web_on_denied": "domain"}, {"web_min_interval_s": -1}):
        with pytest.raises(ValidationError):
            Config.model_validate({"research": bad})
