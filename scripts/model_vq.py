import torch
from torch import nn
import torch.nn.functional as F

from transformer_modules import TransformerEncoder, TransformerDecoder


class VQEmbedding(nn.Module):
    def __init__(
        self,
        num_embeddings=500,
        embedding_dim=2048,
        discard_threshold=0.001,
        mode="encoder",
        commitment_beta=1.0,
        device=None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.discarding_threshold = discard_threshold
        self.mode = mode
        self.eps = 1e-12
        self.commitment_beta = commitment_beta
        codebooks = torch.empty(
            num_embeddings,
            embedding_dim,
            device=device,
        )
        nn.init.xavier_uniform_(codebooks, gain=1.0)
        self.codebooks = nn.Parameter(codebooks)
        self.register_buffer(
            "codebooks_used",
            torch.zeros(num_embeddings),
        )
        self.register_buffer("perplexity", torch.tensor(0.0))

    def forward(self, z):
        distances = (
            z.pow(2).sum(dim=1, keepdim=True)
            - 2 * z @ self.codebooks.t()
            + self.codebooks.pow(2).sum(dim=1).unsqueeze(0)
        )

        indices = distances.argmin(dim=1)
        hard_code = self.codebooks[indices]
        with torch.no_grad():
            counts = torch.bincount(
                indices,
                minlength=self.num_embeddings,
            ).to(self.codebooks_used.dtype)
            self.codebooks_used += counts

            probs = counts / max(indices.numel(), 1)
            self.perplexity.copy_(
                torch.exp(
                    -(probs * torch.log(probs + 1e-12)).sum()
                )
            )
        quantized = z + (hard_code - z).detach()
        codebook_loss = F.mse_loss(hard_code, z.detach())
        commitment_loss = F.mse_loss(z, hard_code.detach())

        return (
            quantized,
            hard_code.detach(),
            indices,
            codebook_loss,
            commitment_loss,
        )

    @torch.no_grad()
    def replace_unused_codebooks(
        self,
        num_batches,
        encoder_predictions=None,
    ):
        usage = self.codebooks_used / max(num_batches, 1)
        unused = torch.where(
            usage < self.discarding_threshold
        )[0]
        used = torch.where(
            usage >= self.discarding_threshold
        )[0]

        if unused.numel() == 0:
            self.codebooks_used.zero_()
            return 0

        if self.mode == "encoder":
            if encoder_predictions is None or encoder_predictions.numel() == 0:
                self.codebooks_used.zero_()
                return 0

            random_indices = torch.randint(
                0,
                encoder_predictions.shape[0],
                (unused.numel(),),
                device=encoder_predictions.device,
            )
            replacement = encoder_predictions[random_indices].to(
                self.codebooks.device
            )
            self.codebooks[unused] = replacement

        elif self.mode == "codebook" and used.numel() == 0:
            replacement = self.codebooks.mean(dim=0, keepdim=True)
            replacement = replacement.repeat(unused.numel(), 1)
            self.codebooks[unused] = replacement

        elif self.mode == "codebook":
            source = used[
                torch.randint(
                    0,
                    used.numel(),
                    (unused.numel(),),
                    device=used.device,
                )
            ]
            replacement = self.codebooks[source].clone()
            noise = 1e-3 * torch.randn_like(replacement)
            self.codebooks[unused] = replacement + noise

        else:
            raise ValueError(f"Unknown replacement mode: {self.mode}")

        self.codebooks_used.zero_()

        return int(unused.numel())



class VQTokenizer(nn.Module):
    """Three-branch tokenizer: one body codebook and one shared hand codebook."""

    def __init__(self, window_size=4):
        super().__init__()
        self.window_size = window_size
        self.hidden_size = 512
        self.body_joints = 7
        self.hand_joints = 21

        encoder_kwargs = dict(
            hidden_size=self.hidden_size,
            ff_size=1024,
            num_layers=2,
            num_heads=8,
            dropout=0.1,
            layer_norm="pre",
            activation="relu",
        )
        decoder_kwargs = dict(encoder_kwargs)

        self.body_input = nn.Linear(self.body_joints * 2, self.hidden_size)
        self.hand_input = nn.Linear(self.hand_joints * 2, self.hidden_size)
        self.body_encoder = TransformerEncoder(**encoder_kwargs)
        self.hand_encoder = TransformerEncoder(**encoder_kwargs)

        embedding_dim = window_size * self.hidden_size
        self.body_codebook = VQEmbedding(
            500, embedding_dim, discard_threshold=0.001,
            mode="encoder", commitment_beta=1.0,
        )
        self.hand_codebook = VQEmbedding(
            1000, embedding_dim, discard_threshold=0.001,
            mode="encoder", commitment_beta=1.0,
        )

        self.counter_input = nn.Linear(1, self.hidden_size)
        self.body_decoder = TransformerDecoder(**decoder_kwargs)
        self.hand_decoder = TransformerDecoder(**decoder_kwargs)
        self.body_output = nn.Linear(self.hidden_size, self.body_joints * 2)
        self.hand_output = nn.Linear(self.hidden_size, self.hand_joints * 2)

    def _decode(self, decoder, output_layer, quantized, trg_embed, mask):
        decoded, _ = decoder(
            trg_embed=trg_embed,
            encoder_output=quantized.view(
                quantized.shape[0], self.window_size, self.hidden_size
            ),
            src_mask=mask,
            trg_mask=mask,
        )
        return output_layer(decoded).view(
            quantized.shape[0], self.window_size, -1, 2
        )

    def forward(self, x):
        batch_size, time_size = x.shape[:2]
        if time_size != self.window_size:
            raise ValueError(f"Expected {self.window_size} frames, got {time_size}")

        mask = torch.ones(
            batch_size, 1, time_size,
            dtype=torch.bool,
            device=x.device,
        )
        body = x[:, :, : self.body_joints, :]
        left_hand = x[:, :, self.body_joints:self.body_joints + self.hand_joints, :]
        right_hand = x[:, :, self.body_joints + self.hand_joints:, :]

        body_encoded = self.body_encoder(
            self.body_input(body.flatten(start_dim=2)), mask=mask
        )
        left_encoded = self.hand_encoder(
            self.hand_input(left_hand.flatten(start_dim=2)), mask=mask
        )
        right_encoded = self.hand_encoder(
            self.hand_input(right_hand.flatten(start_dim=2)), mask=mask
        )

        body_z = body_encoded.flatten(start_dim=1)
        left_z = left_encoded.flatten(start_dim=1)
        right_z = right_encoded.flatten(start_dim=1)

        body_q, body_hard, body_id, body_cb, body_commit = self.body_codebook(body_z)
        left_q, left_hard, left_id, left_cb, left_commit = self.hand_codebook(left_z)
        right_q, right_hard, right_id, right_cb, right_commit = self.hand_codebook(right_z)

        counter = torch.linspace(
            0.0, 1.0, time_size, device=x.device
        ).view(1, time_size, 1).expand(batch_size, -1, -1)
        trg_embed = self.counter_input(counter)

        body_pred = self._decode(
            self.body_decoder, self.body_output, body_q, trg_embed, mask
        )
        left_pred = self._decode(
            self.hand_decoder, self.hand_output, left_q, trg_embed, mask
        )
        right_pred = self._decode(
            self.hand_decoder, self.hand_output, right_q, trg_embed, mask
        )

        reconstruction = torch.cat([body_pred, left_pred, right_pred], dim=2)
        return {
            "encoder_z": torch.cat([body_z, left_z, right_z], dim=0),
            "body_encoder_z": body_z,
            "left_hand_encoder_z": left_z,
            "right_hand_encoder_z": right_z,
            "body_hard_code": body_hard,
            "left_hand_hard_code": left_hard,
            "right_hand_hard_code": right_hard,
            "body_code_id": body_id,
            "left_hand_code_id": left_id,
            "right_hand_code_id": right_id,
            "body_codebook_loss": body_cb,
            "left_hand_codebook_loss": left_cb,
            "right_hand_codebook_loss": right_cb,
            "body_commitment_loss": body_commit,
            "left_hand_commitment_loss": left_commit,
            "right_hand_commitment_loss": right_commit,
            "body_pred": body_pred,
            "left_pred": left_pred,
            "right_pred": right_pred,
            "reconstruction": reconstruction,
        }


class SingleCodebookTokenizer(nn.Module):
    """Single-codebook baseline for the complete 49-joint skeleton.

    One window produces one discrete code.  The same codebook vector is
    decoded into body, left-hand, and right-hand coordinates.
    """

    def __init__(self, window_size=4, num_embeddings=1000):
        super().__init__()
        self.window_size = window_size
        self.hidden_size = 512
        self.num_joints = 49

        encoder_kwargs = dict(
            hidden_size=self.hidden_size,
            ff_size=1024,
            num_layers=2,
            num_heads=8,
            dropout=0.1,
            layer_norm="pre",
            activation="relu",
        )

        self.input_layer = nn.Linear(self.num_joints * 2, self.hidden_size)
        self.encoder = TransformerEncoder(**encoder_kwargs)
        self.codebook = VQEmbedding(
            num_embeddings=num_embeddings,
            embedding_dim=window_size * self.hidden_size,
            discard_threshold=0.001,
            mode="encoder",
            commitment_beta=1.0,
        )

        self.counter_input = nn.Linear(1, self.hidden_size)
        self.decoder = TransformerDecoder(**encoder_kwargs)
        self.output_layer = nn.Linear(self.hidden_size, self.num_joints * 2)

    def forward(self, x):
        batch_size, time_size = x.shape[:2]
        if time_size != self.window_size:
            raise ValueError(f"Expected {self.window_size} frames, got {time_size}")

        mask = torch.ones(
            batch_size,
            1,
            time_size,
            dtype=torch.bool,
            device=x.device,
        )
        encoded = self.encoder(
            self.input_layer(x.flatten(start_dim=2)),
            mask=mask,
        )
        z = encoded.flatten(start_dim=1)
        quantized, hard_code, code_id, codebook_loss, commitment_loss = self.codebook(z)

        counter = torch.linspace(
            0.0,
            1.0,
            time_size,
            device=x.device,
        ).view(1, time_size, 1).expand(batch_size, -1, -1)
        trg_embed = self.counter_input(counter)
        decoded, _ = self.decoder(
            trg_embed=trg_embed,
            encoder_output=quantized.view(batch_size, time_size, self.hidden_size),
            src_mask=mask,
            trg_mask=mask,
        )
        reconstruction = self.output_layer(decoded).view(
            batch_size,
            time_size,
            self.num_joints,
            2,
        )

        return {
            "encoder_z": z,
            "temporal_features": encoded,
            "hard_code": hard_code,
            "code_id": code_id,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss,
            "body_pred": reconstruction[:, :, :7, :],
            "left_hand_pred": reconstruction[:, :, 7:28, :],
            "right_hand_pred": reconstruction[:, :, 28:49, :],
            "reconstruction": reconstruction,
        }
