"""Text denoising decoder using the trimmed mBART token vocabulary."""
import random
import types
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from transformers import MBartForConditionalGeneration
from transformers.models.mbart.modeling_mbart import MBartDecoder


DECODER_ADAPTOR_PARAMS = {
    # mBART-large has 12 decoder layers (the reference XGLM configuration has 24).
    "adapt_layers": list(range(12)),
    "lora_layers": list(range(12)),
    "w_lora_ff": False,
    "lora_rank": 4,
    "lora_drop": 0.1,
    "gate_type": "clamp",
    "lora_a": 4.0,
    "adapt_tokens": False,
}


def _gated_mbart_decoder_layer_forward(
        self, hidden_states, attention_mask=None, encoder_hidden_states=None,
        encoder_attention_mask=None, past_key_values=None, use_cache=True, **kwargs):
    """mBART decoder layer with a clamp-gated visual cross-attention residual."""
    residual = hidden_states
    hidden_states = self.self_attn_layer_norm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states, past_key_values=past_key_values,
        attention_mask=attention_mask, **kwargs)
    hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
    hidden_states = residual + hidden_states

    if encoder_hidden_states is not None:
        residual = hidden_states
        hidden_states = self.encoder_attn_layer_norm(hidden_states)
        hidden_states, _ = self.encoder_attn(
            hidden_states=hidden_states, key_value_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask, past_key_values=past_key_values,
            **kwargs)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        # gate_type='clamp': one trainable gate per decoder layer, constrained to [0, 1].
        gate = self.cross_attn_gate.clamp(0.0, 1.0).to(hidden_states.dtype)
        hidden_states = residual + gate * hidden_states

    residual = hidden_states
    hidden_states = self.final_layer_norm(hidden_states)
    hidden_states = self.activation_fn(self.fc1(hidden_states))
    hidden_states = F.dropout(hidden_states, p=self.activation_dropout, training=self.training)
    hidden_states = self.fc2(hidden_states)
    hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
    return residual + hidden_states


def corrupt_text(texts, mask_token, noise_rate):
    """Mask characters before tokenization; retain Chinese text without spaces."""
    if not 0 <= noise_rate <= 1:
        raise ValueError("noise_rate must be in [0, 1]")
    if mask_token is None:
        raise ValueError("Tokenizer must define a mask token")
    return ["".join(mask_token if not c.isspace() and random.random() < noise_rate
                    else c for c in text) for text in texts]


class TextDecoder(nn.Module):
    """Decoder and LM head; memory comes from the CLIP text encoder."""

    def __init__(self, model_path, init_mode="pretrained", decoder_layers=None,
                 use_adaptor=True):
        super().__init__()
        model = MBartForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True)
        self.config = deepcopy(model.config)
        if init_mode == "pretrained":
            if decoder_layers is not None and decoder_layers != self.config.decoder_layers:
                raise ValueError(
                    "A pretrained decoder must keep its original layer count; "
                    "use init_mode='embeddings' or 'random' for a new depth")
            self.text_decoder = model.get_decoder()
            self.lm_head = model.get_output_embeddings()
        elif init_mode == "embeddings":
            if decoder_layers is not None:
                self.config.decoder_layers = decoder_layers
            self.text_decoder = MBartDecoder(self.config)
            with torch.no_grad():
                self.text_decoder.embed_tokens.weight.copy_(
                    model.get_decoder().embed_tokens.weight)
            self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size,
                                     bias=False)
            self.lm_head.weight = self.text_decoder.embed_tokens.weight
        elif init_mode == "random":
            if decoder_layers is not None:
                self.config.decoder_layers = decoder_layers
            self.text_decoder = MBartDecoder(self.config)
            self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size,
                                     bias=False)
            self.lm_head.weight = self.text_decoder.embed_tokens.weight
        else:
            raise ValueError("init_mode must be pretrained, embeddings, or random")
        bias = getattr(model, "final_logits_bias", None)
        if bias is None:
            bias = torch.zeros(1, self.config.vocab_size)
        self.register_buffer("final_logits_bias", bias.detach().clone())
        self.adaptor_params = None
        if use_adaptor:
            self._add_decoder_adaptors()

    def _add_decoder_adaptors(self):
        """Freeze mBART and train attention LoRA plus clamp gates, like the reference adaptor setup."""
        from peft import LoraConfig, get_peft_model

        layers = self.text_decoder.layers
        total_layers = len(layers)
        params = dict(DECODER_ADAPTOR_PARAMS)
        params["adapt_layers"] = list(range(total_layers))
        params["lora_layers"] = list(range(total_layers))
        if params["w_lora_ff"] or params["adapt_tokens"]:
            raise ValueError("this implementation intentionally supports attention-only LoRA without adaptor tokens")

        # Freeze every pretrained decoder and lexical-table weight first.
        for parameter in self.text_decoder.parameters():
            parameter.requires_grad_(False)
        for parameter in self.lm_head.parameters():
            parameter.requires_grad_(False)

        # The original 24-layer configuration applies adaptation to every layer.
        # mBART-large has 12 decoder layers, so apply the same rule to all 12.
        for layer in layers:
            layer.register_parameter("cross_attn_gate", nn.Parameter(torch.tensor(0.1)))
            layer.forward = types.MethodType(_gated_mbart_decoder_layer_forward, layer)

        attention_projections = (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
            "encoder_attn.q_proj", "encoder_attn.k_proj", "encoder_attn.v_proj", "encoder_attn.out_proj",
        )
        targets = [f"layers.{index}.{projection}"
                   for index in params["lora_layers"]
                   for projection in attention_projections]
        config = LoraConfig(
            r=params["lora_rank"], lora_alpha=params["lora_a"],
            lora_dropout=params["lora_drop"], target_modules=targets,
            bias="none",
        )
        self.text_decoder = get_peft_model(self.text_decoder, config)
        # PEFT freezes non-LoRA parameters during wrapping; gates are deliberate
        # adaptor parameters and must remain trainable.
        for layer in self.text_decoder.base_model.model.layers:
            layer.cross_attn_gate.requires_grad_(True)
        self.adaptor_params = params

    def trainable_adaptor_parameters(self):
        """Only LoRA matrices and one cross-attention gate per decoder layer."""
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def forward(self, input_ids, attention_mask, memory, memory_mask, labels,
                detach_memory=True, label_smoothing=0.2):
        last = attention_mask.long().sum(1) - 1
        decoder_ids = input_ids.new_full(input_ids.shape, self.config.pad_token_id)
        decoder_ids[:, 1:] = input_ids[:, :-1]
        decoder_ids[:, 0] = input_ids.gather(1, last[:, None]).squeeze(1)
        out = self.text_decoder(
            input_ids=decoder_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=memory.detach() if detach_memory else memory,
            encoder_attention_mask=memory_mask,
            use_cache=False,
            return_dict=True,
        )
        logits = self.lm_head(out.last_hidden_state) + self.final_logits_bias
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
            ignore_index=-100, reduction="sum", label_smoothing=label_smoothing,
        ) / labels.ne(-100).sum().clamp_min(1)
        return loss, logits
