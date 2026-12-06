"""Tests for managed streamed job-artifact downloads.

Covers ``Gitlab(managed_artifact_streams=True)`` and the lifecycle rules of
``ProjectJob.artifacts(...)`` and ``ProjectJob.artifact(path, ...)`` for both
iterator (``iterator=True``) and callback (``streamed=True``) usage.
"""

from __future__ import annotations

import ast
import threading

import pytest
import requests
import responses

import gitlab
from gitlab.v4.objects import ProjectJob

ARTIFACTS_URL = "http://localhost/api/v4/projects/1/jobs/1/artifacts"
ARTIFACT_FILE_URL = "http://localhost/api/v4/projects/1/jobs/1/artifacts/some/path"


@pytest.fixture
def resp_artifacts(binary_content):
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        rsps.add(
            method=responses.GET,
            url=ARTIFACTS_URL,
            body=binary_content,
            content_type="application/octet-stream",
            status=200,
        )
        rsps.add(
            method=responses.GET,
            url=ARTIFACT_FILE_URL,
            body=binary_content,
            content_type="application/octet-stream",
            status=200,
        )
        yield rsps


@pytest.fixture
def managed_job(gl_managed):
    return gl_managed.projects.get(1, lazy=True).jobs.get(1, lazy=True)


def _url_called(rsps: responses.RequestsMock, url: str) -> bool:
    return any(call.request.url == url for call in rsps.calls)


def test_flag_disabled_keeps_legacy_behavior(gl, binary_content, resp_artifacts):
    """Without the flag everything works as before, even outside a context."""
    job = gl.projects.get(1, lazy=True).jobs.get(1, lazy=True)

    assert job.artifacts() == binary_content
    assert job.artifact("some/path") == binary_content

    iterator = job.artifacts(iterator=True, chunk_size=4)
    assert b"".join(iterator) == binary_content

    chunks: list[bytes] = []
    assert job.artifacts(streamed=True, action=chunks.append, chunk_size=4) is None
    assert b"".join(chunks) == binary_content


def test_managed_non_streaming_calls_work_without_context(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    """With the flag on, plain ``bytes`` downloads remain unconstrained."""
    assert managed_job.artifacts() == binary_content
    assert managed_job.artifact("some/path") == binary_content
    with gl_managed:
        assert managed_job.artifacts() == binary_content


@pytest.mark.parametrize("streamed", [True, False])
@pytest.mark.parametrize("use_iterator", [True, False])
def test_streaming_outside_context_raises_without_request(
    managed_job, resp_artifacts, use_iterator, streamed
):
    if not use_iterator and not streamed:
        pytest.skip("non-streaming downloads are not context-bound")

    with pytest.raises(RuntimeError):
        if use_iterator:
            managed_job.artifacts(iterator=True, streamed=streamed)
        else:
            managed_job.artifacts(streamed=True)

    # No request must have been sent.
    assert len(resp_artifacts.calls) == 0


def test_iterator_reads_all_chunks(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        assert iter(iterator) is iterator
        chunks = list(iterator)

    assert b"".join(chunks) == binary_content
    assert len(resp_artifacts.calls) == 1


def test_iterator_works_for_single_artifact_file(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        iterator = managed_job.artifact("some/path", iterator=True, chunk_size=4)
        assert b"".join(iterator) == binary_content

    assert _url_called(resp_artifacts, ARTIFACT_FILE_URL)


def test_iterator_streamed_flag_also_enables_managed_mode(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    """Both iterator=True and streamed=True count as streamed downloads."""
    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, streamed=True, chunk_size=4)
        assert b"".join(iterator) == binary_content


def test_iterator_exhaustion_closes_response(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        response = iterator._tracked.response
        assert not response.raw.closed
        list(iterator)
        assert response.raw.closed

    # Further iteration simply ends.
    with pytest.raises(StopIteration):
        next(iterator)


def test_iterator_close_is_idempotent(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        response = iterator._tracked.response
        iterator.close()
        assert response.raw.closed
        iterator.close()
        with pytest.raises(StopIteration):
            next(iterator)


def test_iterator_partial_read_then_context_exit(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        response = iterator._tracked.response
        assert next(iterator) == binary_content[:4]
        assert not response.raw.closed

    # The context owns the unfinished stream and closes it on exit.
    assert response.raw.closed
    with pytest.raises(RuntimeError):
        next(iterator)


def test_iterator_after_exit_and_reentry(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        stale_iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        next(stale_iterator)

    with pytest.raises(RuntimeError):
        next(stale_iterator)

    # Even after re-entering the same client, the old stream stays invalid.
    with gl_managed:
        with pytest.raises(RuntimeError):
            next(stale_iterator)
        # while a new stream created by this context works normally.
        fresh = managed_job.artifacts(iterator=True, chunk_size=4)
        assert b"".join(fresh) == binary_content


def test_reentering_active_context_raises(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        with pytest.raises(RuntimeError):
            gl_managed.__enter__()
        # Streams opened before the failed re-entry keep working.
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        assert b"".join(iterator) == binary_content


def test_callback_delivers_non_empty_chunks_in_calling_thread(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    seen: list[bytes] = []
    callback_threads: set[int] = set()
    caller_thread = threading.get_ident()

    def action(chunk: bytes) -> None:
        assert chunk  # never an empty chunk
        callback_threads.add(threading.get_ident())
        seen.append(chunk)

    with gl_managed:
        result = managed_job.artifacts(streamed=True, action=action, chunk_size=4)

    assert result is None
    assert b"".join(seen) == binary_content
    assert callback_threads == {caller_thread}


def test_callback_default_action_prints_chunks(
    gl_managed, managed_job, binary_content, resp_artifacts, capsys
):
    with gl_managed:
        result = managed_job.artifacts(streamed=True, chunk_size=4)
    assert result is None
    # The default action prints each chunk with its bytes repr, e.g. b'bina'.
    printed = capsys.readouterr().out
    reconstructed = b"".join(
        ast.literal_eval(line.strip()) for line in printed.splitlines()
    )
    assert reconstructed == binary_content


def test_callback_mode_for_single_artifact_file(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    seen: list[bytes] = []
    with gl_managed:
        managed_job.artifact(
            "some/path", streamed=True, action=seen.append, chunk_size=4
        )
    assert b"".join(seen) == binary_content
    assert _url_called(resp_artifacts, ARTIFACT_FILE_URL)


def test_callback_success_releases_tracked_response(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        managed_job.artifacts(streamed=True, action=lambda chunk: None)
        assert gl_managed._artifact_stream_manager._responses == set()


def test_callback_exception_closes_response_and_propagates(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    class Boom(Exception):
        pass

    responses_holder: dict[str, requests.Response] = {}

    def failing_action(chunk: bytes) -> None:
        tracked = next(iter(gl_managed._artifact_stream_manager._responses))
        responses_holder["response"] = tracked.response
        raise Boom

    with gl_managed:
        with pytest.raises(Boom):
            managed_job.artifacts(streamed=True, action=failing_action)

    assert responses_holder["response"].raw.closed


def test_read_error_closes_response(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    class ReadFailure(Exception):
        pass

    def broken_iter_content(*args, **kwargs):
        yield b"first"
        raise ReadFailure("connection lost")

    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        response = iterator._tracked.response
        iterator._chunks = broken_iter_content()

        assert next(iterator) == b"first"
        with pytest.raises(ReadFailure):
            next(iterator)
        assert response.raw.closed
        # After the failure the iterator is finished and further use ends it.
        with pytest.raises(StopIteration):
            next(iterator)


def test_callback_read_error_closes_response(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    class ReadFailure(Exception):
        pass

    def broken_iter_content(*args, **kwargs):
        yield b"first"
        raise ReadFailure("connection lost")

    original_http_get = gl_managed.http_get
    responses_holder: dict[str, requests.Response] = {}

    def http_get_with_broken_body(*args, **kwargs):
        response = original_http_get(*args, **kwargs)
        responses_holder["response"] = response
        response.iter_content = broken_iter_content  # type: ignore[method-assign]
        return response

    with gl_managed:
        gl_managed.http_get = http_get_with_broken_body  # type: ignore[method-assign]
        try:
            with pytest.raises(ReadFailure):
                managed_job.artifacts(streamed=True, action=lambda chunk: None)
        finally:
            gl_managed.http_get = original_http_get  # type: ignore[method-assign]

        # The failed download closed the response and left nothing tracked.
        assert responses_holder["response"].raw.closed
        assert gl_managed._artifact_stream_manager._responses == set()


def test_exit_during_blocking_iterator_read(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    """A ``next()`` blocked on a read fails with RuntimeError after exit."""
    read_started = threading.Event()
    release_read = threading.Event()

    def gated_iter_content(*args, **kwargs):
        yield b"first"
        read_started.set()
        release_read.wait(timeout=5)
        yield b"second"

    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        response = iterator._tracked.response
        iterator._chunks = gated_iter_content()

        assert next(iterator) == b"first"

        result: dict[str, object] = {}

        def blocked_next() -> None:
            try:
                next(iterator)
            except RuntimeError as exc:
                result["error"] = exc
            except BaseException as exc:  # pragma: no cover - debugging aid
                result["other"] = exc

        worker = threading.Thread(target=blocked_next)
        worker.start()
        assert read_started.wait(timeout=5)

        # Exit does not wait for the blocked read to return and the manager
        # does not close an in-use response itself.
        tracked = iterator._tracked
        gl_managed.__exit__(None, None, None)
        assert tracked.closed is False
        assert tracked.in_use is True

        release_read.set()
        worker.join(timeout=5)
        assert "error" in result
        # Once the read returns, the manager closes the response.
        assert tracked.closed is True
        assert response.raw.closed


def test_exit_with_undelivered_response_closes_it(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    """A response already obtained but never read is closed at exit."""
    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        response = iterator._tracked.response
        assert not response.raw.closed

    assert response.raw.closed
    with pytest.raises(RuntimeError):
        next(iterator)


def test_exit_during_blocking_callback_read(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    read_started = threading.Event()
    release_read = threading.Event()
    delivered: list[bytes] = []

    original_http_get = gl_managed.http_get

    def gated_http_get(*args, **kwargs):
        response = original_http_get(*args, **kwargs)

        def gated_iter_content(*a, **kw):
            yield b"first"
            read_started.set()
            release_read.wait(timeout=5)
            yield b"second"

        response.iter_content = gated_iter_content  # type: ignore[method-assign]
        return response

    gl_managed.http_get = gated_http_get  # type: ignore[method-assign]

    result: dict[str, object] = {}

    def download() -> None:
        try:
            with gl_managed:
                managed_job.artifacts(
                    streamed=True, action=delivered.append, chunk_size=4
                )
        except RuntimeError as exc:
            result["error"] = exc

    worker = threading.Thread(target=download)
    worker.start()
    assert read_started.wait(timeout=5)

    gl_managed.__exit__(None, None, None)
    release_read.set()
    worker.join(timeout=5)

    assert "error" in result
    # The already-delivered chunk stays with the callback, the second one is
    # never delivered.
    assert delivered == [b"first"]


def test_reentrant_exit_from_callback(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    """Exiting the context from inside ``action`` stops the download."""
    delivered: list[bytes] = []

    def action(chunk: bytes) -> None:
        delivered.append(chunk)
        if len(delivered) == 1:
            # Re-entrant exit while the callback is running.
            gl_managed.__exit__(None, None, None)

    with pytest.raises(RuntimeError):
        with gl_managed:
            managed_job.artifacts(streamed=True, action=action, chunk_size=4)

    # Only the chunk handed to the running callback was delivered.
    assert delivered == [binary_content[:4]]

    # A new context can be opened afterwards and works again.
    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        assert b"".join(iterator) == binary_content


def test_only_responses_owned_by_context_are_closed(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    with gl_managed:
        iterator = managed_job.artifacts(iterator=True, chunk_size=4)
        managed_response = iterator._tracked.response

    assert managed_response.raw.closed
    # The manager never keeps references once the context is gone.
    assert gl_managed._artifact_stream_manager._responses == set()


def test_response_arriving_after_exit_is_closed(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    """A response whose request is in flight at exit is closed on arrival."""
    response_ready = threading.Event()
    release_response = threading.Event()
    attached: dict[str, requests.Response] = {}

    original_http_get = gl_managed.http_get

    def blocking_http_get(*args, **kwargs):
        response_ready.set()
        assert release_response.wait(timeout=5)
        response = original_http_get(*args, **kwargs)
        attached["response"] = response
        return response

    gl_managed.http_get = blocking_http_get  # type: ignore[method-assign]

    result: dict[str, object] = {}

    def start_download() -> None:
        try:
            with gl_managed:
                managed_job.artifacts(iterator=True)
        except RuntimeError as exc:
            result["error"] = exc

    worker = threading.Thread(target=start_download)
    worker.start()
    assert response_ready.wait(timeout=5)

    # The request has been sent but no response exists yet when we exit.
    gl_managed.__exit__(None, None, None)
    release_response.set()
    worker.join(timeout=5)

    assert "error" in result
    assert attached["response"].raw.closed


def test_failed_request_does_not_leak_a_pending_slot(
    gl_managed, managed_job, resp_artifacts
):
    original_http_get = gl_managed.http_get

    def failing_http_get(*args, **kwargs):
        raise requests.ConnectionError("boom")

    gl_managed.http_get = failing_http_get  # type: ignore[method-assign]
    try:
        with gl_managed:
            with pytest.raises(requests.ConnectionError):
                managed_job.artifacts(iterator=True)
            # The reserved slot is removed even though no response arrived.
            assert gl_managed._artifact_stream_manager._responses == set()
    finally:
        gl_managed.http_get = original_http_get  # type: ignore[method-assign]


def test_pickling_resets_stream_state(
    gl_managed, managed_job, binary_content, resp_artifacts
):
    import pickle

    restored = pickle.loads(pickle.dumps(gl_managed))
    assert restored.managed_artifact_streams is True
    assert restored._artifact_stream_manager.is_active() is False
    with restored:
        assert restored._artifact_stream_manager.is_active() is True


def test_lazy_job_is_project_job(managed_job):
    assert isinstance(managed_job, ProjectJob)


def test_flag_attribute_defaults_to_false(gl):
    assert gl.managed_artifact_streams is False
    assert isinstance(
        gl._artifact_stream_manager, gitlab._artifact_streams._ArtifactStreamManager
    )
