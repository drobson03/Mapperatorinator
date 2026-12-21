from transformers import PretrainedConfig

from mapperatorinator.model.custom_transformers.configuration_varwhisper import VarWhisperConfig


class MapperatorinatorConfig(PretrainedConfig):
    """Mapperatorinator V32 config: VarWhisper backbone, torchaudio log-mel input features, embedded decoder tokens.

    Older checkpoints' config.json files carry extra layout keys (do_style_embed, input_raw_wave, ...); they
    end up as plain attributes via **kwargs and Mapperatorinator rejects any that don't match the V32 layout.
    """
    model_type = "mapperatorinator"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        backbone_model_name: str = "OliBomby/varwhisper-small",
        backbone_overwrite: dict = None,
        backbone_add_config: dict = None,
        vocab_size_in=9920,
        vocab_size_out=3988,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        n_mels: int = 128,
        hop_length: int = 128,
        f_min: int = 20,
        f_max: int = 8000,
        pad_mode: str = "reflect",
        rhythm_weight: float = 3.0,
        rhythm_token_start: int = 17,
        rhythm_token_end: int = 836,
        label_smoothing: float = 0.0,
        init_std=0.02,
        src_seq_len=1024,
        tgt_seq_len=2048,
        rope_scaling=None,
        deterministic_flash_attn=False,
        attention_bias=True,
        global_attn_every_n_layers=1,
        local_attention=128,
        local_rope_theta=10000,
        global_rope_theta=10000,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        is_encoder_decoder=True,
        decoder_start_token_id=1,
        do_sample=True,
        top_k=0,
        max_length=2048,
        **kwargs,
    ):
        # Get backbone model config
        if not backbone_model_name.startswith("OliBomby/varwhisper"):
            raise NotImplementedError(f"Unsupported backbone {backbone_model_name!r}; only VarWhisper (V32) is supported")
        config = VarWhisperConfig.from_pretrained("openai/whisper" + backbone_model_name[19:])

        config.vocab_size = vocab_size_out
        config.use_cache = False

        if backbone_overwrite is not None:
            for k, v in backbone_overwrite.items():
                assert hasattr(config, k), f"config does not have attribute {k}"
                setattr(config, k, v)

        if backbone_add_config is not None:
            for k, v in backbone_add_config.items():
                assert not hasattr(config, k), f"config already has attribute {k}"
                setattr(config, k, v)

        config.num_mel_bins = n_mels
        config.pad_token_id = pad_token_id
        config.bos_token_id = bos_token_id
        config.eos_token_id = eos_token_id
        config.max_source_positions = src_seq_len // 2
        config.max_target_positions = tgt_seq_len
        config.begin_suppress_tokens = None
        config.decoder_start_token_id = bos_token_id
        config.forced_decoder_ids = None
        config.suppress_tokens = None
        config.rope_scaling = rope_scaling or {"factor": 1.0, "rope_type": "default"}
        config.deterministic_flash_attn = deterministic_flash_attn
        config.attention_bias = attention_bias
        config.global_attn_every_n_layers = global_attn_every_n_layers
        config.local_attention = local_attention
        config.local_rope_theta = local_rope_theta
        config.global_rope_theta = global_rope_theta

        self.backbone_model_name = backbone_model_name
        self.backbone_config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_hidden_layers = config.num_hidden_layers
        self.max_source_positions = config.max_source_positions
        self.max_target_positions = config.max_target_positions
        self.vocab_size_in = vocab_size_in
        self.vocab_size = vocab_size_out
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.f_min = f_min
        self.f_max = f_max
        self.pad_mode = pad_mode
        self.rhythm_weight = rhythm_weight
        self.rhythm_token_start = rhythm_token_start
        self.rhythm_token_end = rhythm_token_end
        self.label_smoothing = 0.0
        self.init_std = init_std
        self.disable_compile = True

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            is_encoder_decoder=is_encoder_decoder,
            decoder_start_token_id=decoder_start_token_id,
            do_sample=do_sample,
            top_k=top_k,
            max_length=max_length,
            **kwargs,
        )
