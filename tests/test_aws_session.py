"""AWS credential lookup: no access keys, profile / login session through boto3's own chain."""
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("boto3")

SRC = Path(__file__).resolve().parents[1] / "src"
MOD = SRC / "kg_extractor/utils/aws_session.py"


def _load():
    spec = importlib.util.spec_from_file_location("aws_session_under_test", MOD)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
              "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    return tmp_path


def test_no_credentials_gives_a_helpful_error_and_try_returns_none(clean_env, capsys):
    m = _load()
    with pytest.raises(RuntimeError, match="aws login"):
        m.get_s3_client()
    assert m.try_get_client("s3") is None
    assert "skipping" in capsys.readouterr().out


def test_named_profile_is_used_without_any_access_key_env(clean_env, monkeypatch):
    (clean_env / "config").write_text("[profile kg]\nregion = ap-southeast-1\n")
    (clean_env / "credentials").write_text(
        "[kg]\naws_access_key_id = AKIATEST\naws_secret_access_key = secret\naws_session_token = tok\n")
    monkeypatch.setenv("AWS_PROFILE", "kg")
    m = _load()
    s3 = m.get_s3_client()
    assert s3.meta.region_name == "ap-southeast-1"
    assert s3._request_signer._credentials.access_key == "AKIATEST"


def test_region_env_overrides_profile_region(clean_env, monkeypatch):
    (clean_env / "credentials").write_text("[default]\naws_access_key_id=A\naws_secret_access_key=B\n")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    assert _load().get_s3_client().meta.region_name == "eu-west-1"


def test_login_profile_without_a_cached_session_is_skipped_not_a_crash(clean_env, monkeypatch):
    """A profile written by `aws login` but with no cached session yields no credentials.
    (This does NOT prove the login provider works: that needs a real `aws login` on your machine.)"""
    (clean_env / "config").write_text(
        "[profile console]\nlogin_session = arn:aws:iam::123456789012:user/u\nregion = us-east-1\n")
    monkeypatch.setenv("AWS_PROFILE", "console")
    monkeypatch.setenv("AWS_LOGIN_CACHE_DIRECTORY", str(clean_env / "cache"))
    assert _load().try_get_client("s3") is None
