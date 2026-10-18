"""Pytest plugin (-p offline_guard): fail if anything tries to reach the internet.

Blocks DNS lookups of names and connections to non-local IPs (loopback,
private LAN and link-local stay allowed, since the phone path uses them).
"""

import ipaddress
import socket

blocked: list[tuple[str, object]] = []
_orig = {}


def _local(host: object) -> bool:
    if host in (None, "localhost", ""):
        return True
    try:
        ip = ipaddress.ip_address(str(host).split("%")[0])
    except ValueError:
        return False  # a DNS name: resolving it could leave the machine
    return ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_unspecified


def _getaddrinfo(host, *args, **kwargs):
    if not _local(host):
        blocked.append(("dns", host))
        raise socket.gaierror(f"offline guard blocked DNS lookup of {host}")
    return _orig["getaddrinfo"](host, *args, **kwargs)


def _check(addr) -> None:
    if isinstance(addr, tuple) and not _local(addr[0]):
        blocked.append(("connect", addr))
        raise OSError(f"offline guard blocked connection to {addr}")


def _connect(self, addr):
    _check(addr)
    return _orig["connect"](self, addr)


def _connect_ex(self, addr):
    _check(addr)
    return _orig["connect_ex"](self, addr)


def _sendto(self, data, *args):
    _check(args[-1])
    return _orig["sendto"](self, data, *args)


def install() -> None:
    _orig.update(getaddrinfo=socket.getaddrinfo, connect=socket.socket.connect,
                 connect_ex=socket.socket.connect_ex, sendto=socket.socket.sendto)
    socket.getaddrinfo = _getaddrinfo
    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect_ex
    socket.socket.sendto = _sendto


def uninstall() -> None:
    socket.getaddrinfo = _orig["getaddrinfo"]
    socket.socket.connect = _orig["connect"]
    socket.socket.connect_ex = _orig["connect_ex"]
    socket.socket.sendto = _orig["sendto"]


def pytest_configure(config):
    install()


def pytest_sessionfinish(session, exitstatus):
    if blocked:
        print(f"\nOFFLINE GUARD: blocked network attempts: {blocked}")
        session.exitstatus = 1
