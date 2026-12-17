"""Cohere Transcribe 2.0 (2B) with Diarize's context LoRA: spells listed keywords the way they are written.

The LoRA only changes the decoder. Its deltas are merged into a second copy of the decoder weights, and each
transcription runs on either the merged copy (keywords given) or the original one (no keywords). The base model
must never see keywords: without the LoRA a filled context slot breaks decoding.
"""
import logging
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from models.cohere_nano import SAMPLE_RATE, CohereNanoModel

logger = logging.getLogger("cohere_context_model")

ADAPTER_REPO = "diarize-io/cohere-transcribe-2.0-context-lora"
ADAPTER_REVISION = "d19ad51d31ee203d60a3b48ab0520d282fd700dc"  # the merge below assumes this exact adapter
LORA_SCALE = 64 / 32  # alpha / rank, from the adapter's model card
CONTEXT_TOKEN = "<|startofcontext|>"
CONTEXT_ROW = "model.decoder.embed_tokens.parametrizations.weight.0.row"
ADAPTED_LAYERS = 8 * 11  # decoder layers x (4 self-attention + 4 cross-attention + 3 MLP)
MAX_CONTEXT_TOKENS = 160


def is_repetition_loop(text: str, seconds: float) -> bool:
    """True when greedy decoding got stuck: too many words for the audio, or one phrase repeated 8 times."""
    words = text.lower().split()
    if seconds >= 5.0 and len(words) / seconds > 6.0:
        return True
    for size in (1, 2, 3):
        for start in range(len(words) - 8 * size + 1):
            phrase = words[start : start + size]
            if all(words[start + i * size : start + (i + 1) * size] == phrase for i in range(8)):
                return True
    return False


class CohereContextModel(CohereNanoModel):
    accepts_keywords = True

    def __init__(self, model_name="CohereLabs/cohere-transcribe-2.0", device=None, verbose=False, **kwargs):
        super().__init__(model_name=model_name, device=device, verbose=verbose, **kwargs)
        self._weights = []  # (parameter, base tensor, merged tensor)
        self._context_row = None  # (embedding weight, token id, base row, trained row)
        self._using_lora: Optional[bool] = False

    def load_model(self):
        try:
            import utils.screen_context  # noqa: F401  needs pyobjc-framework-NaturalLanguage
        except ImportError as exc:
            raise ImportError("Screen context needs more packages. Install with: uv pip install -r requirements-cohere-nano.txt") from exc
        super().load_model()
        from huggingface_hub import snapshot_download

        adapter = Path(snapshot_download(ADAPTER_REPO, revision=ADAPTER_REVISION, allow_patterns=["weights.pt", "checkpoint.json"]))
        self._merge_adapter(torch.load(adapter / "weights.pt", map_location="cpu", weights_only=True)["weights"])
        self._transcribe_samples(np.zeros(SAMPLE_RATE, dtype=np.float32), "en", ["warm up"])
        logger.info("Cohere context LoRA loaded.")

    def _merge_adapter(self, adapter: dict):
        params = dict(self.backend_model.named_parameters())
        used = {CONTEXT_ROW}
        with torch.inference_mode(False), torch.no_grad():
            for a_key in [k for k in adapter if k.endswith(".lora_A.default.weight")]:
                b_key = a_key.replace(".lora_A.", ".lora_B.")
                param = params[a_key.replace(".lora_A.default.weight", ".weight")]
                delta = (adapter[b_key].float() @ adapter[a_key].float()) * LORA_SCALE
                merged = (param.data.float().cpu() + delta).to(device=param.device, dtype=param.dtype)
                self._weights.append((param, param.data, merged))
                used |= {a_key, b_key}
            if used != set(adapter) or len(self._weights) != ADAPTED_LAYERS:
                raise ValueError(f"Unexpected tensors in {ADAPTER_REPO}.")

            embedding = self.backend_model.get_input_embeddings().weight
            if self.backend_model.get_output_embeddings().weight is not embedding:
                raise ValueError("Expected tied input and output embeddings.")
            token = self.processor.tokenizer.convert_tokens_to_ids(CONTEXT_TOKEN)
            trained = adapter[CONTEXT_ROW].to(device=embedding.device, dtype=embedding.dtype)
            self._context_row = (embedding, token, embedding.data[token].clone(), trained)

    def _use_lora(self, on: bool):
        if on == self._using_lora:
            return
        self._using_lora = None  # unknown until every weight is switched
        with torch.inference_mode(False), torch.no_grad():
            for param, base, merged in self._weights:
                param.data = merged if on else base
            embedding, token, base_row, trained_row = self._context_row
            embedding.data[token] = trained_row if on else base_row
        self._using_lora = on

    def _keyword_ids(self, keywords: Sequence[str]) -> List[int]:
        """Encode the keywords (strongest first) that fit in the token budget.

        The strongest goes last, next to the transcript: that spelled 5 to 11 points more names right in tests.
        """
        ids: List[int] = []
        kept: List[str] = []
        for word in keywords:
            candidate = self.processor.tokenizer.encode("; ".join([word] + kept), add_special_tokens=False)
            if len(candidate) <= MAX_CONTEXT_TOKENS:
                kept.insert(0, word)
                ids = candidate
        return ids

    def _transcribe_samples(self, samples: np.ndarray, language: str, keywords: Optional[Sequence[str]] = None) -> str:
        context = self._keyword_ids(keywords) if keywords else []
        if not context:
            if self._context_row is not None:
                self._use_lora(False)
            return super()._transcribe_samples(samples, language)

        inputs = self.processor.apply_transcription_request(samples, language=language, transcript_mode="clean")
        chunk_index = inputs.get("audio_chunk_index")
        inputs = inputs.to(self.device, dtype=self.backend_model.dtype)
        prompt = inputs["decoder_input_ids"]
        token = self._context_row[1]
        slots = (prompt[0] == token).nonzero().flatten().tolist()
        if len(slots) != 1 or not bool((prompt == prompt[0]).all()):
            raise ValueError("Unexpected decoder prompt layout.")
        split = slots[0] + 1
        # Long audio becomes several rows. Each row gets the same keywords.
        extra = torch.tensor(context, device=prompt.device, dtype=prompt.dtype).expand(prompt.shape[0], -1)
        inputs["decoder_input_ids"] = torch.cat([prompt[:, :split], extra, prompt[:, split:]], dim=1)

        self._use_lora(True)
        with torch.inference_mode():
            # max_length counts the prompt, so add the keywords to keep the full room for the transcript.
            room = self.backend_model.generation_config.max_length + len(context)
            output = self.backend_model.generate(**inputs, do_sample=False, num_beams=1, max_length=room)
        # Remove the keywords again, so they can never reach the transcript.
        output = torch.cat([output[:, :split], output[:, split + len(context) :]], dim=1)
        decode_kwargs = {} if chunk_index is None else {"audio_chunk_index": chunk_index}
        text = self.processor.decode(output, skip_special_tokens=True, **decode_kwargs)[0]

        if is_repetition_loop(text, len(samples) / SAMPLE_RATE):
            logger.warning("Keyword decode repeated itself. Transcribing again without keywords.")
            return self._transcribe_samples(samples, language)
        return text
