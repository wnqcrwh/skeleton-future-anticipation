from __future__ import annotations

import ipaddress
import os
import socket

R2_HOST_SUFFIX = ".r2.cloudflarestorage.com"
ROUTE_ENV = "LAB22_R2_ROUTE_IP"
_DEFAULT_GETADDRINFO = socket.getaddrinfo
_ACTIVE_ROUTE: str | None = None


def configure_r2_route(route_ip: str | None = None) -> bool:
    """Route only Lab22 R2 hosts through an explicitly configured edge IP."""

    global _ACTIVE_ROUTE
    value = (route_ip if route_ip is not None else os.environ.get(ROUTE_ENV, "")).strip()
    if not value:
        return False
    address = ipaddress.ip_address(value)
    if address.version != 4:
        raise ValueError(f"{ROUTE_ENV} must be an IPv4 address")
    if _ACTIVE_ROUTE == value and socket.getaddrinfo is routed_getaddrinfo:
        return True
    _ACTIVE_ROUTE = value
    socket.getaddrinfo = routed_getaddrinfo
    return True


def routed_getaddrinfo(
    host: str | bytes | None,
    port: str | int | None,
    family: int = 0,
    type: int = 0,
    proto: int = 0,
    flags: int = 0,
) -> list[tuple[int, int, int, str, tuple[object, ...]]]:
    routed_host = (
        _ACTIVE_ROUTE
        if _ACTIVE_ROUTE is not None and isinstance(host, str) and host.endswith(R2_HOST_SUFFIX)
        else host
    )
    return _DEFAULT_GETADDRINFO(routed_host, port, family, type, proto, flags)


def main() -> int | None:
    configure_r2_route()
    try:
        from lab22.cli import main as lab22_main
    except ImportError as error:
        raise SystemExit(
            "lab22==0.1.4 is required; run: python -m pip install lab22==0.1.4"
        ) from error
    return lab22_main()


if __name__ == "__main__":
    raise SystemExit(main())
