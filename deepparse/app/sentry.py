"""Sentry configuration."""

from importlib.metadata import version as get_version

import sentry_sdk
from decouple import config


def configure_sentry() -> None:
    """Configure Sentry.

    Sampling rates default to a conservative 0.1 and are overridable via the ``SENTRY_TRACES_SAMPLE_RATE`` and
    ``SENTRY_PROFILES_SAMPLE_RATE`` environment variables. The profiling rate applies to the process as a whole: it is
    drawn once at startup, and a sampled process is profiled while a trace is active.

    Parsed addresses are personal data and must not be shipped to a third party. Sentry collects most data by default,
    so every category that can hold request data is turned off, including the local variables of stack traces.
    """
    sentry_dsn = config("SENTRY_DSN", "")
    environment = config("ENVIRONMENT", "local")
    traces_sample_rate = config("SENTRY_TRACES_SAMPLE_RATE", 0.1, cast=float)
    profiles_sample_rate = config("SENTRY_PROFILES_SAMPLE_RATE", 0.1, cast=float)
    sentry_sdk.init(
        dsn=sentry_dsn,
        traces_sample_rate=traces_sample_rate,
        release=f"deepparse@{get_version('deepparse')}",
        profile_session_sample_rate=profiles_sample_rate,
        profile_lifecycle="trace",
        environment=environment,
        max_request_body_size="never",
        data_collection={
            "user_info": False,
            "cookies": {"mode": "off"},
            "http_headers": {"request": {"mode": "off"}},
            "http_bodies": [],
            "url_query_params": {"mode": "off"},
            "stack_frame_variables": False,
        },
    )
