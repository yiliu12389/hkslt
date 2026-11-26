from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from text_encoder import make_head


LORA_TARGETS = (
    "attention.attention.query", "attention.attention.key",
    "attention.attention.value", "attention.output.dense",
    "mlp.fc1", "mlp.fc2",
)


def build_dinov2_lora(
    name="facebook/dinov2-base", top_layers=3, r=8, alpha=16, dropout=0.05
):
   
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(name)
    n_layers = backbone.config.num_hidden_layers
    targets = [
        f"encoder.layer.{i}.{target}"
        for i in range(n_layers - top_layers, n_layers)
        for target in LORA_TARGETS
    ]
    config = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=targets, bias="none",
    )
    model = get_peft_model(backbone, config)
    return model, backbone.config.hidden_size





class ConvTemporalEncoder(nn.Module):

    def __init__(self, input_size=768, hidden_size=1024, conv_type=2):
        super().__init__()
        self.conv_type = int(conv_type)
        if self.conv_type == 0:
            kernels = [3]
        elif self.conv_type == 1:
            kernels = [5, 2]
        elif self.conv_type == 2:
            kernels = [5, 2, 5, 2]
        else:
            raise ValueError("conv_type must be 0, 1, or 2")
        layers = []
        in_channels = input_size
        for kernel in kernels:
            if kernel == 2:
                # Keep an unpaired final temporal token instead of silently
                # dropping it when the sequence length is odd.
                layers.append(nn.MaxPool1d(kernel_size=2, stride=2,
                                           ceil_mode=True))
            else:
                layers.extend([nn.Conv1d(in_channels, hidden_size, kernel_size=kernel,
                                         stride=1, padding=0),
                               nn.BatchNorm1d(hidden_size), nn.ReLU()])
                in_channels = hidden_size
        self.temporal_conv = nn.Sequential(*layers)

    @staticmethod
    def _lengths(lengths):
        return lengths

    def forward(self, x, lengths=None):
        x = self.temporal_conv(x.transpose(1, 2)).transpose(1, 2)
        if lengths is not None:
            for layer in self.temporal_conv:
                if isinstance(layer, nn.Conv1d):
                    lengths = (lengths - layer.kernel_size[0] + 1).clamp_min(0)
                elif isinstance(layer, nn.MaxPool1d):
                    if layer.ceil_mode:
                        lengths = ((lengths + layer.stride - 1) // layer.stride).clamp_min(1)
                    else:
                        lengths = ((lengths - layer.kernel_size) // layer.stride + 1).clamp_min(1)
            valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
            x = x.masked_fill(~valid.unsqueeze(-1), 0.0)
        return x, lengths




class VideoEncoder(nn.Module):

    def __init__(self, dino="facebook/dinov2-base", lora_top=3, lora_r=8,
                 lora_alpha=16, emb_size=1024,
                 out_dim=1024, global_layers=3, global_heads=8,
                 grad_checkpoint=True, frame_chunk=64,
                 head_type="identity", temporal_module="conv",
                 conv_type=2, visual_encoder="facebook/mbart-large-cc25"):
        super().__init__()
        self.dino, dino_dim = build_dinov2_lora(dino, lora_top, lora_r, lora_alpha)
        if grad_checkpoint:
            self.dino.base_model.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.frame_chunk = frame_chunk
        self.checkpoint_frame_chunks = False
        if temporal_module != "conv":
            raise ValueError("VideoEncoder only supports temporal_module='conv'")
        from transformers import MBartConfig
        from transformers.models.mbart.modeling_mbart import MBartEncoder

        trans_config = MBartConfig.from_pretrained(visual_encoder)
        trans_config.d_model = 1024
        trans_config.encoder_layers = int(global_layers)
        trans_config.encoder_attention_heads = 8
        trans_config.encoder_ffn_dim = 4096
        trans_config.encoder_layerdrop = 0.0
        trans_config.dropout = 0.1
        trans_config.attention_dropout = 0.0
        trans_config.activation_dropout = 0.0
        trans_config.activation_function = "relu"
        trans_config.add_final_layer_norm = True
        self.trans_encoder = MBartEncoder(trans_config)
        self.trans_encoder.embed_tokens = None
        model_dim = trans_config.d_model
        if emb_size != model_dim:
            raise ValueError(
                f"emb_size ({emb_size}) must match mBART d_model ({model_dim})"
            )
        self.temporal = ConvTemporalEncoder(
            input_size=dino_dim, hidden_size=model_dim, conv_type=conv_type
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, model_dim))
        self.temporal_module = temporal_module
        self.head = make_head(model_dim, out_dim, head_type)

    def frame_features(self, frames, lengths=None):
        batch, time = frames.shape[:2]
        flat = frames.reshape(batch * time, *frames.shape[2:])
        chunk = self.frame_chunk or len(flat)
        def encode_chunk(pixels):
            return self.dino(pixel_values=pixels).last_hidden_state[:, 0]

        encoded_chunks = []
        for i in range(0, len(flat), chunk):
            pixels = flat[i:i + chunk]
            if self.checkpoint_frame_chunks and self.training and torch.is_grad_enabled():
                encoded_chunks.append(checkpoint(encode_chunk, pixels,
                                                 use_reentrant=False))
            else:
                encoded_chunks.append(encode_chunk(pixels))
        cls = torch.cat(encoded_chunks)
        frame_tokens = cls.reshape(batch, time, -1)
        if lengths is not None:
            valid = torch.arange(time, device=frame_tokens.device)[None, :] < lengths[:, None]
            frame_tokens = frame_tokens.masked_fill(~valid.unsqueeze(-1), 0.0)
        return frame_tokens

    def _global_encode(self, conv_tokens, sign_lengths,
                       shuffle_global_tokens=False):
        if shuffle_global_tokens:
            shuffled = conv_tokens.clone()
            if sign_lengths is None:
                lengths = [conv_tokens.shape[1]] * conv_tokens.shape[0]
            else:
                lengths = sign_lengths.detach().cpu().tolist()
            for batch_index, length in enumerate(lengths):
                length = int(length)
                if length > 1:
                    order = torch.randperm(length, device=conv_tokens.device)
                    shuffled[batch_index, :length] = conv_tokens[batch_index, order]
            conv_tokens = shuffled
        batch = conv_tokens.shape[0]
        cls = self.cls_token.expand(batch, -1, -1).to(conv_tokens.dtype)
        inputs = torch.cat([cls, conv_tokens], dim=1)
        if sign_lengths is None:
            valid = torch.ones(inputs.shape[:2], dtype=torch.long,
                               device=inputs.device)
            output_lengths = None
        else:
            positions = torch.arange(inputs.shape[1] - 1,
                                     device=inputs.device)[None, :]
            valid_frames = positions < sign_lengths[:, None]
            valid = torch.cat([
                torch.ones((batch, 1), dtype=torch.bool, device=inputs.device),
                valid_frames,
            ], dim=1).long()
            output_lengths = sign_lengths + 1
        encoded = self.trans_encoder(
            inputs_embeds=inputs,
            attention_mask=valid,
            return_dict=True,
        ).last_hidden_state
        encoded = encoded * valid.unsqueeze(-1).to(encoded.dtype)
        return encoded, output_lengths

    def encode_tokens(self, frames, lengths=None, return_conv_tokens=False,
                      shuffle_global_tokens=False):
        frame_tokens = self.frame_features(frames, lengths)
        conv_tokens, sign_lengths = self.temporal(frame_tokens, lengths)
        encoded, output_lengths = self._global_encode(
            conv_tokens, sign_lengths,
            shuffle_global_tokens=shuffle_global_tokens,
        )
        if return_conv_tokens:
            return encoded, output_lengths, conv_tokens
        return encoded, output_lengths

    def forward(self, frames, lengths=None, return_tokens=False,
                head_on_tokens=True, return_conv_tokens=False,
                shuffle_global_tokens=False):
        if return_conv_tokens and return_tokens:
            raise ValueError("Conv token outputs and return_tokens are mutually exclusive")
        encoded = self.encode_tokens(
            frames, lengths, return_conv_tokens=return_conv_tokens,
            shuffle_global_tokens=shuffle_global_tokens,
        )
        source, sign_lengths = encoded[:2]
        conv_tokens = encoded[2] if return_conv_tokens else None
        if return_tokens:
            tokens = self.head(source) if head_on_tokens else source
            return tokens, source, sign_lengths, tokens
        pooled = source[:, 0]
        video_embedding = self.head(pooled) if head_on_tokens else pooled
        if return_conv_tokens:
            return video_embedding, source, sign_lengths, conv_tokens
        return video_embedding, source, sign_lengths

    def word_tokens(self, frames, lengths=None):
        _, _, lengths, tokens = self.forward(frames, lengths, return_tokens=True)
        return tokens, lengths
