from __future__ import annotations

import base64
import io
import time
import wave
from typing import Any

from PIL import Image

from .schemas import Attachment, ModalityType


class MultimodalPreprocessor:
    """Extracts structured visual/audio context from attachments for downstream models."""

    def process(self, attachments: list[Attachment]) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        extracted: dict[str, Any] = {"images": [], "audio": [], "summary_text": ""}
        summary_parts: list[str] = []

        for att in attachments:
            if att.modality == ModalityType.IMAGE:
                info: dict[str, Any] = {"filename": att.filename, "mime_type": att.mime_type}
                if att.content_base64:
                    try:
                        raw = self._decode_b64(att.content_base64)
                        with Image.open(io.BytesIO(raw)) as img:
                            info["width"] = img.width
                            info["height"] = img.height
                            info["format"] = img.format
                            info["mode"] = img.mode
                    except Exception as exc:
                        info["decode_note"] = str(exc)
                if att.text_hint:
                    info["visual_context"] = att.text_hint
                extracted["images"].append(info)
                summary_parts.append(
                    f"[Image {att.filename}: {info.get('width', '?')}x{info.get('height', '?')} {info.get('format', '')}. "
                    f"Context: {att.text_hint or 'Visual diagram/screenshot attached'}]"
                )

            elif att.modality == ModalityType.AUDIO:
                info = {"filename": att.filename, "mime_type": att.mime_type}
                if att.content_base64:
                    try:
                        raw = self._decode_b64(att.content_base64)
                        with wave.open(io.BytesIO(raw), "rb") as wav:
                            frames = wav.getnframes()
                            rate = wav.getframerate()
                            info["duration_sec"] = round(frames / max(1, rate), 2)
                            info["channels"] = wav.getnchannels()
                    except Exception:
                        info["size_bytes"] = len(att.content_base64)
                if att.text_hint:
                    info["transcript"] = att.text_hint
                extracted["audio"].append(info)
                summary_parts.append(
                    f"[Audio {att.filename}: duration={info.get('duration_sec', '?')}s. "
                    f"Transcript: {att.text_hint or 'Audio clip attached'}]"
                )

        extracted["summary_text"] = "\n".join(summary_parts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return extracted, round(elapsed_ms, 2)

    @staticmethod
    def _decode_b64(data: str) -> bytes:
        if "," in data and data.startswith("data:"):
            data = data.split(",", 1)[1]
        return base64.b64decode(data)
