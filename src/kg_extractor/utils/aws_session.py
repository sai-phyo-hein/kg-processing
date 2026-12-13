"""AWS client creation that uses boto3's normal credential lookup.

No access keys are needed.  Sign in once with the AWS CLI and boto3 picks the session up:

    aws login                       # console credentials (AWS CLI >= 2.32), or
    aws sso login --profile NAME    # IAM Identity Center

Optional environment variables (``.env``):
    AWS_PROFILE   profile to use (omit to use ``default``)
    AWS_REGION    region (falls back to AWS_DEFAULT_REGION, then the profile's region)

boto3 checks, in order: explicit keys in the environment, assume-role / SSO / shared
credentials, the ``aws login`` session, then the config file.  If ``AWS_ACCESS_KEY_ID`` is
still set (for example left over in ``.env``) it WINS over your login, so remove it.

``aws login`` credentials need the ``awscrt`` package (installed via ``boto3[crt]``).
"""
from __future__ import annotations

import os
from typing import Optional

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    HAS_BOTO3 = True
except ImportError:  # pragma: no cover
    HAS_BOTO3 = False
    BotoCoreError = ClientError = Exception  # type: ignore[assignment,misc]

# Errors worth catching around an AWS call: API errors plus credential problems
# (expired login, missing awscrt, no profile) which botocore raises as BotoCoreError.
AWS_ERRORS = (ClientError, BotoCoreError)


def get_session():
    """A boto3 Session for ``AWS_PROFILE`` / ``AWS_REGION`` (both optional)."""
    if not HAS_BOTO3:
        raise RuntimeError("boto3 is not installed. Run: uv sync")
    return boto3.Session(
        profile_name=os.getenv("AWS_PROFILE") or None,
        region_name=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or None,
    )


def get_client(service: str, session=None):
    """Create a client for ``service``; raises if no credentials can be found."""
    session = session or get_session()
    if session.get_credentials() is None:
        raise RuntimeError(no_credentials_hint())
    return session.client(service)


def get_s3_client():
    return get_client("s3")


def try_get_client(service: str) -> Optional[object]:
    """Like :func:`get_client` but returns ``None`` (and prints why) instead of raising.

    For best-effort side effects such as the chunk upload.
    """
    try:
        return get_client(service)
    except Exception as exc:  # BotoCoreError, ProfileNotFound, missing awscrt, ...
        print(f"⚠️  AWS not available — skipping: {exc}")
        return None


def no_credentials_hint() -> str:
    profile = os.getenv("AWS_PROFILE")
    where = f"profile '{profile}'" if profile else "the default profile"
    return (
        f"No AWS credentials found for {where}. Run `aws login` "
        "(or `aws sso login --profile NAME`) and, if needed, set AWS_PROFILE in .env."
    )
