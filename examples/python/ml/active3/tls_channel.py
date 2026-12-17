# Copyright 2026 The SPU Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
"""Rank-pinned TLS 1.3 channels for this sequential three-party benchmark.

Two directed streams per pair avoid concurrent access to the same SSL object.
Each stream is bound to a peer certificate, a session and YACL message keys.
The single receiver per peer expects the public send order of the suite.
"""

import contextlib
import queue
import socket
import ssl
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from spu import libspu

HEADER = struct.Struct("!II")
MAX_BYTES = 64 << 20


def _configure(folder, rank, server):
    kind = ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT
    ctx = ssl.SSLContext(kind)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(folder / f"{rank}.crt", folder / f"{rank}.key")
    pins = {}
    for i in range(3):
        pem = (folder / f"{i}.crt").read_text()
        pins[ssl.PEM_cert_to_DER_cert(pem)] = i
        if i != rank:
            ctx.load_verify_locations(cadata=pem)
    if len(pins) != 3:
        raise ValueError("three distinct pinned certificates required")
    return ctx, pins


def _sockets(desc, rank, folder, stack):
    client, pins = _configure(folder, rank, False)
    server, _ = _configure(folder, rank, True)
    addresses = []
    for p in desc.parties:
        host, port = p.host.rsplit(":", 1)
        addresses.append((host, int(port)))
    timeout = desc.recv_timeout_ms / 1000
    peers = [r for r in range(3) if r != rank]

    def connect(peer):
        until = time.monotonic() + 60
        while True:
            try:
                raw = socket.create_connection(addresses[peer], timeout=5)
                break
            except (ConnectionRefusedError, TimeoutError):
                if time.monotonic() >= until:
                    raise
                time.sleep(0.2)
        with raw:
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            raw.settimeout(timeout)
            sock = client.wrap_socket(raw, server_hostname=f"p{peer}.active3.test")
        if pins.get(sock.getpeercert(binary_form=True)) != peer:
            sock.close()
            raise ssl.SSLError("unexpected server certificate")
        return sock

    incoming = {}
    with socket.socket() as listener, ThreadPoolExecutor(2) as pool:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.settimeout(60)
        listener.bind(addresses[rank])
        listener.listen(4)
        senders = {i: pool.submit(connect, i) for i in peers}
        for _ in peers:
            raw, _addr = listener.accept()
            with raw:
                raw.settimeout(timeout)
                sock = stack.enter_context(server.wrap_socket(raw, server_side=True))
            peer = pins.get(sock.getpeercert(binary_form=True))
            if peer not in peers or peer in incoming:
                raise ssl.SSLError("unexpected or duplicate peer")
            incoming[peer] = sock
        outgoing = {i: stack.enter_context(senders[i].result()) for i in peers}
    return incoming, outgoing


class Channel(libspu.link.IChannel):
    def __init__(self, session, src, dst, incoming, outgoing, timeout):
        super().__init__()
        self.hello = f"active3-tls-v1/{session}"
        self.src, self.dst = src, dst
        self.incoming, self.outgoing = incoming, outgoing
        self.reader = incoming.makefile("rb")
        self.timeout = timeout
        self.outbox = queue.Queue(maxsize=64)
        self.error = None
        self.closed = False
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def _write(self):
        try:
            while True:
                item = self.outbox.get()
                if item is None:
                    return
                self.outgoing.sendall(item)
        except OSError as exc:
            self.error = exc
            with contextlib.suppress(OSError):
                self.incoming.shutdown(socket.SHUT_RDWR)

    def _check(self):
        if self.error:
            raise self.error
        if self.closed:
            raise RuntimeError("closed TLS channel")

    def SendAsync(self, key, buf):
        self._check()
        k = key.encode()
        if len(k) > 4096 or len(buf) > MAX_BYTES:
            raise ValueError("oversize message")
        frame = HEADER.pack(len(k), len(buf)) + k + buf
        self.outbox.put(frame, timeout=self.timeout / 1000)

    SendAsyncThrottled = SendAsync
    Send = SendAsync

    def Recv(self, key):
        self._check()
        header = self.reader.read(HEADER.size)
        if len(header) != HEADER.size:
            raise EOFError("missing TLS message")
        n, size = HEADER.unpack(header)
        expected = key.encode()
        if n != len(expected) or size > MAX_BYTES or self.reader.read(n) != expected:
            raise ValueError("unexpected YACL key or message size")
        data = self.reader.read(size)
        if len(data) != size:
            raise EOFError("short TLS message")
        return data

    def TestSend(self, _timeout):
        self.SendAsync(self.hello, bytes([self.src, self.dst]))

    def TestRecv(self):
        if self.Recv(self.hello) != bytes([self.dst, self.src]):
            raise ValueError("invalid rank binding")

    def SetRecvTimeout(self, ms):
        self.timeout = ms
        self.incoming.settimeout(ms / 1000)

    def GetRecvTimeout(self):
        return self.timeout

    def SetThrottleWindowSize(self, _size):
        pass

    def SetChunkParallelSendSize(self, _size):
        pass

    def WaitLinkTaskFinish(self):
        if self.closed:
            return
        try:
            self._check()
            self.outbox.put(None, timeout=self.timeout / 1000)
            self.thread.join(self.timeout / 1000)
            if self.thread.is_alive():
                raise TimeoutError("TLS send did not complete")
            self._check()
        finally:
            self.Abort()

    def Abort(self):
        if not self.closed:
            self.closed = True
            with contextlib.suppress(queue.Full):
                self.outbox.put_nowait(None)
            for sock in (self.incoming, self.outgoing):
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                sock.close()
            self.reader.close()


def create(desc, rank, folder):
    if len(desc.parties) != 3 or rank not in range(3) or not desc.id:
        raise ValueError("expected a fresh session ID and three parties")
    with contextlib.ExitStack() as stack:
        incoming, outgoing = _sockets(desc, rank, folder, stack)
        channels = [None] * 3
        for i in incoming:
            ch = Channel(
                desc.id, rank, i, incoming[i], outgoing[i], desc.recv_timeout_ms
            )
            stack.callback(ch.Abort)
            channels[i] = ch
        link = libspu.link.create_with_channels(desc, rank, channels)
        stack.pop_all()
        return link
