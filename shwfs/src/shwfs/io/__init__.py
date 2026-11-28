"""Frame I/O: BMP series loading, bit-depth checks, dark/background handling.

Implemented in stage 2/7 of the build plan.  The production path must never
raise on a single unreadable frame; failures are logged and the frame skipped.
"""
