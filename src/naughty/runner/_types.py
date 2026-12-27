"""Lightweight execution-independent enum types shared by runner and validation."""

from enum import StrEnum


class AssetClass(StrEnum):
    """Instrument asset class used when synthesizing venue instruments."""

    CRYPTO_PERP = "crypto_perp"
    CRYPTO_SPOT = "crypto_spot"
    EQUITY = "equity"


__all__ = ["AssetClass"]
