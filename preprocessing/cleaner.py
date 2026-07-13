"""Pembersihan dan normalisasi teks artikel.

PENTING: pembersihan harus deterministik — ``answer_start`` pada ``qa.csv``
dihitung terhadap content HASIL cleaning, jadi fungsi di sini tidak boleh
mengubah teks secara acak/bergantung waktu.
"""

import re
import unicodedata

# Pola paragraf noise/promo khas Kompas yang dibuang utuh satu paragraf.
_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^baca juga\s*:", re.IGNORECASE),
    re.compile(r"^simak breaking news", re.IGNORECASE),
    re.compile(r"^dapatkan update berita", re.IGNORECASE),
    re.compile(r"^dapatkan informasi", re.IGNORECASE),
    re.compile(r"^pilihan editor", re.IGNORECASE),
    re.compile(r"https?://t\.me/", re.IGNORECASE),
    re.compile(r"^ikuti (kami|whatsapp channel)", re.IGNORECASE),
    re.compile(r"^copyright", re.IGNORECASE),
)

# "Baca juga: ..." yang menempel di tengah paragraf (satu kalimat penuh).
_INLINE_BACA_JUGA = re.compile(r"Baca juga\s*:\s*[^.\n]*\.?", re.IGNORECASE)


class TextCleaner:
    """Normalisasi teks dan pembuangan noise khas portal berita.

    Responsibility (ARCHITECTURE.md §10): ``normalize()`` dan ``remove_noise()``.
    """

    def normalize(self, text: str) -> str:
        """Normalisasi unicode dan whitespace tanpa mengubah isi kalimat.

        - Unicode NFKC (menyatukan varian spasi/tanda kutip lebar).
        - Spasi/tab beruntun menjadi satu spasi di dalam paragraf.
        - Paragraf dipisahkan tepat satu baris kosong (``\\n\\n``).

        Args:
            text: Teks mentah (boleh multi-paragraf).

        Returns:
            Teks ternormalisasi.
        """
        text = unicodedata.normalize("NFKC", text)
        paragraphs = [
            re.sub(r"[ \t]+", " ", paragraph).strip()
            for paragraph in re.split(r"\n\s*\n|\r\n\s*\r\n", text)
        ]
        return "\n\n".join(p for p in paragraphs if p)

    def remove_noise(self, text: str) -> str:
        """Buang paragraf promo/noise dan kalimat "Baca juga:" sisipan.

        Args:
            text: Teks artikel multi-paragraf (dipisah ``\\n\\n``).

        Returns:
            Teks tanpa paragraf noise.
        """
        kept: list[str] = []
        for paragraph in text.split("\n\n"):
            stripped = paragraph.strip()
            if not stripped:
                continue
            if any(pattern.search(stripped) for pattern in _NOISE_PATTERNS):
                continue
            stripped = _INLINE_BACA_JUGA.sub("", stripped).strip()
            if stripped:
                kept.append(stripped)
        return "\n\n".join(kept)

    def clean(self, text: str) -> str:
        """Pipeline lengkap: normalisasi lalu pembuangan noise, lalu normalisasi ulang.

        Args:
            text: Teks artikel mentah hasil parsing.

        Returns:
            Teks bersih siap disimpan ke ``articles.csv``.
        """
        return self.normalize(self.remove_noise(self.normalize(text)))
