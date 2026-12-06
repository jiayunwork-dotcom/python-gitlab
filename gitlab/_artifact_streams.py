"""Lifecycle management for streamed job-artifact downloads.

When a :class:`~gitlab.Gitlab` client is created with
``managed_artifact_streams=True`` streamed job-artifact downloads are bound to
the client's ``with`` block: they can only be started while the client is in a
context and the underlying HTTP responses are guaranteed to be released when
the stream finishes, is closed or the context is exited.

This module is intentionally self-contained and does not import
:mod:`gitlab.client` to avoid circular imports.
"""

from __future__ import annotations

import dataclasses
import threading
from typing import Any, Callable, Iterator, Optional, TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from gitlab.client import Gitlab

#: Error message used when a managed stream is used outside of a ``with`` block.
STREAM_CONTEXT_ERROR = (
    "Streamed job-artifact downloads require the Gitlab client to be used as a "
    "context manager when managed_artifact_streams=True. Wrap your code in a "
    "`with gl:` block or disable managed_artifact_streams."
)


@dataclasses.dataclass(eq=False)
class _TrackedResponse:
    """A streamed response owned by a context.

    The response may be ``None`` while the request is still in flight; it is
    attached with :meth:`_ArtifactStreamManager.attach` as soon as it arrives.
    """

    #: Context (generation) this response belongs to.
    generation: int
    #: True while a user-visible read (``next()`` or ``action``) is in flight.
    in_use: bool = False
    #: Set once the response has been handed to ``Response.close()``.
    closed: bool = False
    response: Optional[requests.Response] = None

    def close(self) -> None:
        """Close the response if one has been attached and it is still open."""
        if self.response is not None and not self.closed:
            self.closed = True
            self.response.close()


class _ManagedArtifactIterator:
    """Iterator returned for ``iterator=True`` managed artifact downloads.

    The iterator reads chunks lazily from the underlying requests response.
    The response is closed as soon as the stream is exhausted, the iterator is
    closed or the owning context is exited. Iterating or closing a finished
    iterator is harmless, while using an iterator whose context has ended
    raises :class:`RuntimeError`.
    """

    def __init__(
        self,
        manager: _ArtifactStreamManager,
        tracked: _TrackedResponse,
        chunk_size: int,
    ) -> None:
        self._manager = manager
        self._tracked = tracked
        # Pin the iterator to the context that created it. A context exited
        # and re-entered gets a new generation, so a stale iterator keeps
        # raising RuntimeError even when the client is in a context again.
        self._context_generation = tracked.generation
        if TYPE_CHECKING:
            assert tracked.response is not None
        self._chunks: Iterator[bytes] = tracked.response.iter_content(
            chunk_size=chunk_size
        )
        self._finished = False

    def __iter__(self) -> _ManagedArtifactIterator:
        return self

    def __next__(self) -> bytes:
        # A stream that was exhausted or explicitly closed simply ends.
        if self._finished:
            raise StopIteration

        manager = self._manager
        # The owning context has ended (and not been replaced by a context
        # this stream belongs to): any further use fails instead of touching
        # the (now closed) response.
        if not manager.owns_generation(self._context_generation):
            raise RuntimeError(STREAM_CONTEXT_ERROR)

        tracked = self._tracked
        manager.begin_read(tracked)
        try:
            chunk = next(self._chunks)
        except StopIteration:
            # End of the body: release the response right away.
            manager.end_read(tracked)
            self._finish()
            raise
        except BaseException:
            # Any read error (including one raised while the context was being
            # exited) must release and close the response.
            manager.end_read(tracked)
            self._finish()
            raise

        manager.end_read(tracked)
        if not manager.owns_generation(self._context_generation):
            # The context was exited (or replaced) while ``next()`` was blocked
            # on the read. The response is closed once the read returns; this
            # operation now fails instead of delivering the chunk, even if a
            # chunk was read.
            self._finish()
            raise RuntimeError(STREAM_CONTEXT_ERROR)
        return chunk

    def close(self) -> None:
        """Close the iterator and its underlying response.

        Safe to call more than once or after the stream was exhausted.
        """
        self._finish()

    def _finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self._manager.release(self._tracked)


class _ArtifactStreamManager:
    """Tracks streamed artifact responses for one ``Gitlab`` client.

    At most one context (``with gl:`` block) can be active at a time. Only
    responses created by the active context are tracked, which makes nested
    re-entries (for example exiting from inside a streaming callback) behave
    predictably.
    """

    def __init__(self) -> None:
        # A re-entrant lock allows ``__exit__`` to run from a callback while
        # another thread holds the lock for a short state mutation.
        self._lock = threading.RLock()
        self._active = False
        # Bumped on every successful ``enter()``. Streams pin the generation
        # of their owning context so they stay invalid after an exit/re-enter.
        self._generation = 0
        self._responses: set[_TrackedResponse] = set()

    def __getstate__(self) -> dict[str, Any]:
        # Locks cannot be pickled; a deserialized client starts outside of any
        # context with no tracked streams.
        return {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._lock = threading.RLock()
        self._active = False
        self._generation = 0
        self._responses = set()

    def enter(self) -> None:
        with self._lock:
            if self._active:
                raise RuntimeError(
                    "This Gitlab client is already used as a context manager. "
                    "Exit the existing `with gl:` block before entering it again."
                )
            self._active = True
            self._generation += 1
            self._responses = set()

    def exit(self) -> None:
        with self._lock:
            if not self._active:
                return
            self._active = False
            responses = self._responses
            self._responses = set()

        # Close everything this context owned. Responses currently being read
        # are skipped here and closed when the in-flight read returns (see
        # ``end_read``); a request still in flight simply has no response to
        # close yet (it is closed when it arrives, see ``attach``). This never
        # blocks on the network.
        for tracked in responses:
            if not tracked.in_use:
                tracked.close()

    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def owns_generation(self, generation: int) -> bool:
        """True when ``generation`` is the currently active context."""
        with self._lock:
            return self._active and self._generation == generation

    def require_active(self) -> None:
        if not self.is_active():
            raise RuntimeError(STREAM_CONTEXT_ERROR)

    def register_pending(self) -> _TrackedResponse:
        """Reserve a slot for a streamed response before the request is sent.

        Registering before the request ensures a response that arrives after
        the context was exited can still be closed.
        """
        with self._lock:
            self.require_active()
            tracked = _TrackedResponse(generation=self._generation)
            self._responses.add(tracked)
            return tracked

    def attach(self, tracked: _TrackedResponse, response: requests.Response) -> None:
        """Attach the response of a previously registered request."""
        with self._lock:
            tracked.response = response
            if not self.owns_generation(tracked.generation):
                # The context ended while the request was in flight, so the
                # response arrived after the exit. Close it immediately.
                response.close()
                tracked.closed = True

    def begin_read(self, tracked: _TrackedResponse) -> None:
        with self._lock:
            tracked.in_use = True

    def end_read(self, tracked: _TrackedResponse) -> None:
        with self._lock:
            tracked.in_use = False
            # The context owning this response was exited while the read was
            # in flight. Now that the read has returned, it can be closed.
            if not self.owns_generation(tracked.generation):
                tracked.close()

    def release(self, tracked: _TrackedResponse) -> None:
        with self._lock:
            self._responses.discard(tracked)
        tracked.close()


def open_managed_artifact_stream(
    gl: Gitlab,
    path: str,
    action: Callable[[bytes], Any] | None,
    chunk_size: int,
    *,
    iterator: bool,
    **kwargs: Any,
) -> Iterator[Any] | None:
    """Send and process a context-managed streamed artifact download.

    The request slot is reserved before the HTTP call so a response arriving
    after the context was exited is still closed instead of leaking the
    connection.

    Raises:
        RuntimeError: If the client is not currently used as a context
            manager. No request is sent in that case.
    """
    manager = gl._artifact_stream_manager
    manager.require_active()
    tracked = manager.register_pending()
    try:
        response = gl.http_get(path, streamed=True, raw=True, **kwargs)
        if TYPE_CHECKING:
            assert isinstance(response, requests.Response)
    except BaseException:
        # The request failed (or never produced a response): just drop the
        # reserved slot, there is nothing to close.
        manager.release(tracked)
        raise

    manager.attach(tracked, response)
    if not manager.owns_generation(tracked.generation):
        # The context was exited while the request was in flight. The late
        # response was already closed in ``attach``; unregister the slot and
        # fail without delivering anything.
        manager.release(tracked)
        raise RuntimeError(STREAM_CONTEXT_ERROR)

    return _consume_managed_response(
        manager, tracked, action, chunk_size, iterator=iterator
    )


def _consume_managed_response(
    manager: _ArtifactStreamManager,
    tracked: _TrackedResponse,
    action: Callable[[bytes], Any] | None,
    chunk_size: int,
    *,
    iterator: bool,
) -> Iterator[Any] | None:
    """Process an already attached tracked streamed response."""
    if iterator:
        return _ManagedArtifactIterator(manager, tracked, chunk_size)

    if action is None:
        action = _StdoutStream()

    generation = tracked.generation
    if TYPE_CHECKING:
        assert tracked.response is not None
    chunks = tracked.response.iter_content(chunk_size=chunk_size)
    try:
        while True:
            manager.begin_read(tracked)
            try:
                chunk = next(chunks)
            except StopIteration:
                manager.end_read(tracked)
                break
            except BaseException:
                manager.end_read(tracked)
                raise

            manager.end_read(tracked)
            if not manager.owns_generation(generation):
                # The owning context was exited while we were waiting for the
                # chunk (for example from another thread) or was replaced by a
                # re-entry. No further chunks are delivered and this download
                # fails.
                raise RuntimeError(STREAM_CONTEXT_ERROR)
            if chunk:
                action(chunk)
                if not manager.owns_generation(generation):
                    # Re-entrant exit from within the callback: the callback is
                    # allowed to finish, but the download stops here.
                    raise RuntimeError(STREAM_CONTEXT_ERROR)
    finally:
        manager.release(tracked)

    return None


class _StdoutStream:
    def __call__(self, chunk: Any) -> None:
        print(chunk)
