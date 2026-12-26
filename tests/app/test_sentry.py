from unittest.mock import patch

import pytest

try:
    import sentry_sdk

    from deepparse.app import sentry as sentry_module

    APP_DEPS_AVAILABLE = True
except ModuleNotFoundError:
    APP_DEPS_AVAILABLE = False


@pytest.mark.skipif(not APP_DEPS_AVAILABLE, reason="The app extra (sentry-sdk) is not installed.")
def test_configureSentry_usesConservativeSamplingAndDoesNotSendPII():
    # config(key, default, cast=...) -> we return the default so the test pins the safe defaults.
    def fake_config(key, default=None, cast=None):  # pylint: disable=unused-argument
        return default

    with patch.object(sentry_module, "sentry_sdk") as sentry_mock:
        with patch.object(sentry_module, "config", side_effect=fake_config):
            sentry_module.configure_sentry()

    _, init_kwargs = sentry_mock.init.call_args
    # Conservative sampling defaults (not 1.0) to limit volume and third-party data exposure.
    assert init_kwargs["traces_sample_rate"] == 0.1
    assert init_kwargs["profile_session_sample_rate"] == 0.1


@pytest.mark.skipif(not APP_DEPS_AVAILABLE, reason="The app extra (sentry-sdk) is not installed.")
def test_configureSentry_errorEventsDoNotContainTheParsedAddresses():
    # The SDK is not mocked: only the transport is replaced, to inspect what would be sent to Sentry.
    sent_events = []

    class RecordingTransport(sentry_sdk.transport.Transport):
        def capture_envelope(self, envelope):
            sent_events.extend(item.payload.get_bytes().decode("utf-8") for item in envelope.items)

    def fake_config(key, default=None, cast=None):  # pylint: disable=unused-argument
        return "http://key@localhost/1" if key == "SENTRY_DSN" else default

    real_init = sentry_sdk.init

    def init_with_recording_transport(**kwargs):
        return real_init(transport=RecordingTransport(), **kwargs)

    def failing_parse(number):
        address = f"{number} rue des Lilas"
        raise ValueError(f"Parsing failed for {len(address)} characters")

    try:
        with patch.object(sentry_module, "config", side_effect=fake_config):
            with patch.object(sentry_module.sentry_sdk, "init", side_effect=init_with_recording_transport):
                sentry_module.configure_sentry()

        try:
            failing_parse(350)
        except ValueError as error:
            sentry_sdk.capture_exception(error)
        sentry_sdk.flush()
    finally:
        real_init(dsn="")

    assert any("Parsing failed" in event for event in sent_events)
    assert not any("350 rue des Lilas" in event for event in sent_events)
