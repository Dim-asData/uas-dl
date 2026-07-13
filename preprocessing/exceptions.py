"""Exception khusus untuk layer preprocessing."""


class ParserError(Exception):
    """Gagal mengekstrak artikel dari HTML (struktur tidak dikenali/kosong)."""
