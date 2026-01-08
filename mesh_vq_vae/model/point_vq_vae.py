"""
Implements the Point-VQ-VAE model (adapted for subset of vertices).
"""

import torch
import torch.nn as nn
from .Encoder_Decoder import Encoder, Decoder
from .Vector_Quantizer_EMA import VectorQuantizerEMA, RecursiveVectorQuantizerEMA


class PointVQVAE(nn.Module):
    def __init__(
        self,
        fully_conv_ae,
        num_embeddings=512,
        embedding_dim=9,
        commitment_cost=0.25,
        decay=0,
        num_quantizer=1,
        shared_codebook=False,
        num_points=400, # 新增参数：明确顶点数量
    ):
        """Initialize a Point-VQ-VAE

        Args:
            fully_conv_ae (FullyConvAE): A mesh autoencoder adapted for 400 points.
            num_embeddings (int): Number of embeddings in the dictionary.
            embedding_dim (int): Dimension of each embedding.
            num_quantizer (int): 1 for VQ-VAE, >1 for RQ-VAE.
            num_points (int): The number of input vertices (e.g., 400).
        """
        super(PointVQVAE, self).__init__()

        self.num_points = num_points
        self.encoder = Encoder(fully_conv_ae)
        self.num_quantizer = num_quantizer
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings

        if num_quantizer == 0:
            self.quantize = False
        elif num_quantizer == 1:
            self.vq_vae = VectorQuantizerEMA(
                num_embeddings, embedding_dim, commitment_cost, decay
            )
            self.quantize = True
        else:
            self.vq_vae = RecursiveVectorQuantizerEMA(
                num_quantizer,
                num_embeddings,
                embedding_dim,
                commitment_cost,
                decay,
                shared_codebook=shared_codebook,
            )
            self.quantize = True

        self.decoder = Decoder(fully_conv_ae)

    def forward(self, x, detailed=False):
        """Encoding and decoding the input point subset x.

        Args:
            x (torch.Tensor): Batch of input points, shape (B, 400, 3)
            detailed (bool): If True, output intermediate meshes (for RQ-VAE).

        Returns:
            loss, x_recon, perplexity
        """
        # x shape: (B, 400, 3)
        z = self.encoder(x)
        
        if self.quantize:
            # vq_vae logic handles the latent space quantization
            loss, quantized, perplexity, _ = self.vq_vae(z, detailed=detailed)
            if not detailed:
                x_recon = self.decoder(quantized)
            else:
                x_recon = []
                for quantized_int in quantized:
                    x_recon.append(self.decoder(quantized_int))
        else:
            loss = torch.zeros(1).to(z)
            perplexity = torch.zeros(1).to(z)
            x_recon = self.decoder(z)
            
        return loss, x_recon, perplexity

    def encode(self, x):
        """Encode point subset into latent representation or indices."""
        z = self.encoder(x)
        if self.quantize:
            z = self.vq_vae.get_codebook_indices(z)
        return z

    def get_codebook_indices(self, x):
        """Get discrete indices from the input point subset.
        Args:
            x (torch.Tensor): Shape (B, 400, 3)
        """
        z = self.encoder(x)
        indices = self.vq_vae.get_codebook_indices(z)
        return indices

    def decode(self, z):
        """Decode latent representation back to 400 points.
        Returns:
            torch.Tensor: Shape (B, 400, 3)
        """
        if self.quantize:
            all_mesh_embeds = self.vq_vae.quantify(z)
            if self.num_quantizer != 1:
                all_mesh_embeds = torch.sum(all_mesh_embeds, dim=-2)
        else:
            all_mesh_embeds = z
            
        points_recon = self.decoder(all_mesh_embeds)
        return points_recon

    def load(self, path_model: str):
        checkpoint = torch.load(path_model)
        self.load_state_dict(checkpoint["model"], strict=False)
        print(f"\t [Point-VQ-VAE loaded successfully]")