"""MS2BiCPS: bidirectional conditional peak scoring for spectral retrieval."""
import math

import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("global", "ms2bicps")
EVIDENCE_MODES = ("direction_only", "direction_query_only", "direction_candidate_only")


def mlp(*dimensions):
    layers = []
    for index, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
        layers.append(nn.Linear(left, right))
        if index < len(dimensions) - 2:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class SpectrumEncoder(nn.Module):
    def __init__(self, local_features=True):
        super().__init__()
        self.register_buffer("wavelengths", torch.logspace(math.log10(.01), math.log10(2000), 32,
                                                         dtype=torch.float64))
        self.input_mlp = mlp(130, 128, 128)
        layer = nn.TransformerEncoderLayer(128, 4, 512, .1, activation="gelu",
                                          batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, 3, norm=nn.LayerNorm(128), enable_nested_tensor=False)
        self.global_projection = nn.Linear(128, 128, bias=False)
        self.local_projection = nn.Linear(128, 64, bias=False)
        if not local_features:
            del self.local_projection

    def fourier(self, mass):
        phase = 2 * math.pi * mass[..., None] / self.wavelengths
        return torch.cat((phase.sin(), phase.cos()), -1).float()

    def forward(self, spectrum):
        intensity, mask = spectrum["intensity"], spectrum["mask"]
        features = torch.cat((self.fourier(spectrum["mz"]), self.fourier(spectrum["ell"]),
                              intensity.sqrt()[..., None], intensity.log1p()[..., None]), -1)
        h = self.input_mlp(features)
        h = self.layers(h, src_key_padding_mask=~mask)
        h = h * mask[..., None]
        weight = (intensity + 1e-8).sqrt() * mask
        weight = weight / weight.sum(-1, keepdim=True)
        pooled = (h.float() * weight[..., None]).sum(1)
        z = F.normalize(self.global_projection(pooled).float(), dim=-1)
        output = dict(h=h, z=z, weight=weight, mask=mask,
                    mz=spectrum["mz"], ell=spectrum["ell"],
                    energy=spectrum["energy"], spectrum_role=spectrum["spectrum_role"])
        return output


class DirectionCondition(nn.Module):
    def __init__(self, mode="compositional"):
        super().__init__()
        self.mode = mode
        self.energy = nn.Embedding(3, 16)
        self.output = mlp(52, 64, 32)

    def forward(self, source, target):
        a, b = source["energy"], target["energy"]
        roles = torch.stack((source["spectrum_role"], target["spectrum_role"]), -1).float()
        ea, eb = self.energy(a), self.energy(b)
        difference = (b-a).float()
        energy = torch.cat((ea, eb, eb-ea, difference.sign()[:, None], difference.abs()[:, None]), -1)
        if self.mode == "no_energy":
            energy = energy*0
        return self.output(torch.cat((energy, roles), -1))



def mass_compatibility(source, target):
    valid = source["mask"][:, :, None] & target["mask"][:, None, :]
    difference = source["mz"][:, :, None] - target["mz"][:, None, :]
    return (difference.abs() <= .01005) & valid


class CrossEnergyModel(nn.Module):
    def __init__(self, variant="ms2bicps", condition="compositional", evidence_mode="direction_only"):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        self.evidence_mode = evidence_mode
        self.encoder = SpectrumEncoder(local_features=variant == "global")
        if variant == "ms2bicps":
            assert evidence_mode in EVIDENCE_MODES
            self.condition = DirectionCondition(condition)
            self.event_head = mlp(160, 64, 2)
            self.coefficients = nn.Parameter(torch.tensor([math.log(math.expm1(x)) for x in (1., .1, .1)]))

    def events(self, source, target):
        condition = self.condition(source, target)
        h = source["h"]
        condition = condition[:, None, :].expand(-1, h.shape[1], -1)
        return self.event_head(torch.cat((h, condition), -1)).float()

    def score_pairs(self, source, target):
        global_score = (source["z"]*target["z"]).sum(-1)
        zero = torch.zeros_like(global_score)
        if self.variant == "global":
            return global_score
        _, gamma_q, gamma_c = F.softplus(self.coefficients)
        compatible = mass_compatibility(source, target)
        q_logits, c_logits = self.events(source, target), self.events(target, source)
        q_match, c_match = compatible.any(-1).float(), compatible.any(-2).float()
        q = q_match*q_logits[..., 0] + (1-q_match)*q_logits[..., 1]
        c = c_match*c_logits[..., 0] + (1-c_match)*c_logits[..., 1]
        if self.evidence_mode == "direction_query_only":
            c = c*0
        elif self.evidence_mode == "direction_candidate_only":
            q = q*0
        return zero + gamma_q*(q*source["weight"]).sum(-1) + gamma_c*(c*target["weight"]).sum(-1)
