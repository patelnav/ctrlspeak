"""Cohere Transcribe 2.0 Nano through Cohere's Transformers implementation, on the Apple GPU (MPS)."""
import logging
from typing import List

import numpy as np
import soundfile as sf
import torch

from models.base_model import BaseSTTModel

logger = logging.getLogger("cohere_nano_model")

SAMPLE_RATE = 16000


class CohereNanoModel(BaseSTTModel):
    accepts_keywords = False

    def __init__(self, model_name="CohereLabs/cohere-transcribe-2.0-nano", device=None, verbose=False, **kwargs):
        if device is None:
            device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        super().__init__(device=device, verbose=verbose)
        self.model_name = model_name
        self.processor = None
        self.backend_model = None

    def load_model(self):
        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "Cohere Nano requires transformers>=5.27.1. "
                "Install with: uv pip install -r requirements-cohere-nano.txt"
            ) from exc

        logger.info(f"Loading {self.model_name} on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.backend_model = AutoModelForSpeechSeq2Seq.from_pretrained(self.model_name).to(self.device).eval()

        # The first generate call on MPS compiles kernels. Run it now so the first dictation is fast.
        self._transcribe_samples(np.zeros(SAMPLE_RATE, dtype=np.float32), "en")
        logger.info("Cohere Nano loaded.")

    def _transcribe_samples(self, samples: np.ndarray, language: str, keywords=None) -> str:
        inputs = self.processor.apply_transcription_request(samples, language=language, transcript_mode="clean")
        chunk_index = inputs.get("audio_chunk_index")
        inputs = inputs.to(self.device, dtype=self.backend_model.dtype)
        with torch.inference_mode():
            output = self.backend_model.generate(**inputs)
        decode_kwargs = {} if chunk_index is None else {"audio_chunk_index": chunk_index}
        return self.processor.decode(output, skip_special_tokens=True, **decode_kwargs)[0]

    def transcribe_batch(self, audio_paths: List[str], source_lang: str = "en", target_lang: str = "en", keywords=None, **kwargs) -> List[str]:
        if source_lang.lower() != target_lang.lower():
            raise ValueError("Cohere Nano does not support translation. target_lang must match source_lang.")
        if self.processor is None or self.backend_model is None:
            raise RuntimeError("Model must be loaded before transcribing.")

        results = []
        for path in audio_paths:
            samples, rate = sf.read(path, dtype="float32")
            if rate != SAMPLE_RATE or samples.ndim != 1:
                raise ValueError(f"Cohere Nano expects 16 kHz mono audio, got {rate} Hz with shape {samples.shape}")
            results.append(self._clean_text(self._transcribe_samples(samples, source_lang.lower(), keywords)))
        return results
