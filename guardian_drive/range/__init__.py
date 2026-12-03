"""Guardian Range: a teaching lab that attacks the original (2017) design and Guardian Drive side by side.

Everything binds to 127.0.0.1 and refuses any other target: it is a lab for
your own machine, not a tool for other people's devices.
"""
import ipaddress


def require_loopback(host: str) -> None:
    try:
        ok = ipaddress.ip_address(host).is_loopback
    except ValueError:
        ok = host == "localhost"
    if not ok:
        raise SystemExit(f"Guardian Range only targets this machine (127.0.0.1); refusing {host!r}")
