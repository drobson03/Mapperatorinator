from __future__ import annotations

from typing import Optional, Dict

import torch
import torch.nn as nn
from transformers import PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import Seq2SeqLMOutput, BaseModelOutput

from mapperatorinator.model.configuration_mapperatorinator import MapperatorinatorConfig
from mapperatorinator.model.custom_transformers import VarWhisperConfig, VarWhisperForConditionalGeneration
from mapperatorinator.model.spectrogram import MelSpectrogram
from mapperatorinator.event import LABEL_IGNORE_ID


# Layout switches older (pre-V32) checkpoints stored in config.json, with the only value V32 supports.
_V32_LAYOUT = {
    "input_features": True,
    "input_raw_wave": False,
    "project_encoder_input": False,
    "embed_decoder_input": True,
    "do_style_embed": False,
    "do_difficulty_embed": False,
    "do_mapper_embed": False,
    "do_song_position_embed": False,
    "cond_size": 0,
    "spectrogram_implementation": "torchaudio",
    "spectrogram_log_scale": True,
}


def _check_v32_layout(config: MapperatorinatorConfig) -> None:
    bad = {k: getattr(config, k) for k, v in _V32_LAYOUT.items() if getattr(config, k, v) != v}
    if bad:
        raise NotImplementedError(f"Checkpoint uses a pre-V32 model layout {bad}; only V32 checkpoints are supported")


def get_backbone_model(config: MapperatorinatorConfig) -> VarWhisperForConditionalGeneration:
    if not config.backbone_model_name.startswith("OliBomby/varwhisper"):
        raise NotImplementedError(f"Unsupported backbone {config.backbone_model_name!r}; only VarWhisper (V32) is supported")
    b_config = config.backbone_config
    if isinstance(b_config, dict):
        b_config = VarWhisperConfig(**b_config)
    b_config._attn_implementation = config._attn_implementation
    b_config.dtype = config.dtype
    return VarWhisperForConditionalGeneration(b_config)


class Mapperatorinator(PreTrainedModel, GenerationMixin):
    """Audio-to-beatmap seq2seq model: log-mel spectrogram -> VarWhisper encoder, token embeddings -> VarWhisper decoder.

    Optional fork extensions are attached after construction: ``audio_fusion``/``audio_features``
    (conditioning.auxiliary) and ``diff_cond`` (conditioning.difficulty) both post-process the encoder output.
    """
    config_class = MapperatorinatorConfig
    base_model_prefix = "model"
    main_input_name = "frames"
    supports_gradient_checkpointing = True
    _supports_flex_attn = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_static_cache = True

    def __init__(self, config: MapperatorinatorConfig):
        super().__init__(config)
        _check_v32_layout(config)

        self.spectrogram = MelSpectrogram(
            config.sample_rate,
            config.n_fft,
            config.n_mels,
            config.hop_length,
            config.f_min,
            config.f_max,
            config.pad_mode,
        )
        self.transformer: VarWhisperForConditionalGeneration = get_backbone_model(config)
        self.decoder_embedder = nn.Embedding(config.vocab_size_in, config.hidden_size)
        self.decoder_embedder.weight.data.normal_(mean=0.0, std=config.init_std)

        class_weights = torch.ones(config.vocab_size)
        class_weights[config.rhythm_token_start:config.rhythm_token_end] = config.rhythm_weight
        self.loss_fn = nn.CrossEntropyLoss(
            weight=class_weights,
            reduction="none",
            ignore_index=LABEL_IGNORE_ID,
            label_smoothing=config.label_smoothing
        )

    def forward(
            self,
            frames: Optional[torch.FloatTensor] = None,
            decoder_input_ids: Optional[torch.Tensor] = None,
            decoder_attention_mask: Optional[torch.Tensor] = None,
            diff_params: Optional[torch.Tensor] = None,
            encoder_outputs: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            sample_weights: Optional[torch.FloatTensor] = None,
            difficulty: Optional[torch.Tensor] = None,  # dataset metadata (RL reward target), not a model input
            **kwargs
    ) -> Seq2SeqLMOutput:
        """
        frames: B x L_samples, float32 raw audio
        decoder_input_ids: B x L_decoder, int64
        encoder_outputs: B x L_encoder x D, float32
        """
        if encoder_outputs is None and frames is not None:
            encoder_outputs = self.get_encoder()(frames, diff_params=diff_params, return_dict=True)

        output = self.transformer.forward(
            decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=encoder_outputs,
            decoder_inputs_embeds=self.decoder_embedder(decoder_input_ids),
            **kwargs,
        )

        loss = None
        if labels is not None:
            unreduced_loss = self.loss_fn(torch.swapaxes(output.logits, 1, -1), labels)
            if sample_weights is not None:
                unreduced_loss *= sample_weights.unsqueeze(1)
            loss = unreduced_loss.sum() / (labels != LABEL_IGNORE_ID).sum()

        return Seq2SeqLMOutput(
            loss=loss,
            logits=output.logits,
            past_key_values=output.past_key_values,
            decoder_hidden_states=output.decoder_hidden_states,
            decoder_attentions=output.decoder_attentions,
            cross_attentions=output.cross_attentions,
            encoder_last_hidden_state=output.encoder_last_hidden_state,
            encoder_hidden_states=output.encoder_hidden_states,
            encoder_attentions=output.encoder_attentions,
        )

    def prepare_inputs_for_generation(
        self,
        decoder_input_ids,
        past_key_values=None,
        use_cache=None,
        encoder_outputs=None,
        decoder_attention_mask=None,
        cache_position=None,
        negative_prompt=None,
        negative_prompt_attention_mask=None,
        **kwargs,
    ):
        # CFG expects conditional inputs first and negative inputs second.
        if negative_prompt is not None:
            decoder_input_ids = decoder_input_ids.repeat((2, 1))
            decoder_input_ids[decoder_input_ids.shape[0] // 2:, :negative_prompt.shape[1]] = negative_prompt

            if decoder_attention_mask is not None:
                decoder_attention_mask = decoder_attention_mask.repeat((2, 1))
                if negative_prompt_attention_mask is not None:
                    decoder_attention_mask[decoder_attention_mask.shape[0] // 2:, :negative_prompt_attention_mask.shape[1]] = negative_prompt_attention_mask

            if encoder_outputs is not None:
                encoder_outputs = BaseModelOutput(last_hidden_state=encoder_outputs.last_hidden_state.repeat((2, 1, 1)))

        model_inputs = self.transformer.prepare_inputs_for_generation(
            input_ids=decoder_input_ids,
            decoder_input_ids=decoder_input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            encoder_outputs=encoder_outputs,
            decoder_attention_mask=decoder_attention_mask,
            cache_position=cache_position,
            **kwargs,
        )

        # 7. Forward ALL kwargs that are uninitialized (e.g. `diff_params`).
        for key, value in kwargs.items():
            if key not in model_inputs:
                model_inputs[key] = value

        return model_inputs

    def _prepare_decoder_input_ids_for_generation(
        self,
        batch_size: int,
        model_input_name: str,
        model_kwargs: Dict[str, torch.Tensor],
        decoder_start_token_id: torch.Tensor,
        device: torch.device = None,
    ):
        """Prepares `decoder_input_ids` for generation with encoder-decoder models"""
        # 1. Check whether the user has defined `decoder_input_ids` manually. To facilitate in terms of input naming,
        # we also allow the user to pass it under `input_ids`, if the encoder does not use it as the main input.
        if model_kwargs is not None and "decoder_input_ids" in model_kwargs:
            decoder_input_ids = model_kwargs.pop("decoder_input_ids")
        elif "input_ids" in model_kwargs and model_input_name != "input_ids":
            decoder_input_ids = model_kwargs.pop("input_ids")
        else:
            decoder_input_ids = None

        if device is None:
            device = self.device
        if decoder_start_token_id.ndim == 1:
            if decoder_start_token_id.shape[0] != batch_size:
                raise ValueError(
                    f"`decoder_start_token_id` expected to have length {batch_size} but got {decoder_start_token_id.shape[0]}"
                )
            decoder_start_token_id = decoder_start_token_id.view(-1, 1)
        else:
            decoder_start_token_id = (
                torch.ones((batch_size, 1), dtype=torch.long, device=device) * decoder_start_token_id
            )

        # Mapperatorinator handles the task-specific decoder input externally
        if decoder_input_ids is None:
            decoder_input_ids = decoder_start_token_id

        return decoder_input_ids, model_kwargs

    def can_generate(self) -> bool:
        return True

    def tie_weights(self):
        self.transformer.tie_weights()

    def get_input_embeddings(self):
        return self.decoder_embedder

    def set_input_embeddings(self, value):
        self.decoder_embedder = value

    def get_output_embeddings(self):
        return self.transformer.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.transformer.set_output_embeddings(new_embeddings)

    def get_encoder(self):
        return MapperatorinatorEncoder(
            self.transformer.get_encoder(),
            self.spectrogram,
            getattr(self, "audio_fusion", None),
            getattr(self, "audio_features", None),
            getattr(self, "diff_cond", None),
        )

    def get_decoder(self):
        return self.transformer.get_decoder()


class MapperatorinatorEncoder(nn.Module):
    """Raw audio -> spectrogram -> VarWhisper encoder, then the optional fusion/difficulty post-processing."""

    def __init__(self, base_encoder: nn.Module, spectrogram: MelSpectrogram, audio_fusion=None, audio_features=None, diff_cond=None):
        super().__init__()
        self.base = base_encoder
        self.spectrogram = spectrogram
        self.audio_fusion = audio_fusion
        self.audio_features = audio_features
        self.diff_cond = diff_cond

    def forward(
            self,
            frames: torch.FloatTensor,
            diff_params: Optional[torch.Tensor] = None,
            audio_paths: Optional[list[str]] = None,
            window_starts_ms: Optional[torch.Tensor] = None,
            audio_speeds: Optional[torch.Tensor] = None,
            output_attentions: bool = False,
            output_hidden_states: bool = False,
            return_dict: bool = False,
    ):
        features = self.spectrogram(frames).to(dtype=self.base.dtype)  # (N, L, M)
        output = self.base.forward(
            torch.swapaxes(features, 1, 2),
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )
        if self.audio_fusion is None and self.diff_cond is None:
            return output
        hidden = output[0]
        if self.audio_fusion is not None:
            if audio_paths is not None and window_starts_ms is not None:
                aux = self.audio_features(
                    frames,
                    audio_paths=audio_paths,
                    window_starts_ms=window_starts_ms,
                    audio_speeds=audio_speeds,
                )
            else:
                aux = self.audio_features(frames)
            hidden = self.audio_fusion(hidden, aux)
        if self.diff_cond is not None and diff_params is not None:
            hidden = self.diff_cond(hidden, diff_params)
        if not return_dict:
            return (hidden, *output[1:])
        output.last_hidden_state = hidden
        return output
