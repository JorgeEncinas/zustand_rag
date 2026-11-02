"""
net_patch.py
Forces the Python runtime to resolve IPv4 addresses only.
Prevents RFC 6724 dual-stack connection timeouts on networks with broken IPv6 routes.
"""
import socket

def force_ipv4():
    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_first_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(
            host, port,
            socket.AF_INET, type,
            proto, flags
        )

    socket.getaddrinfo = _ipv4_first_getaddrinfo