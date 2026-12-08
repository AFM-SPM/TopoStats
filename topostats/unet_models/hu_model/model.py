"""The network definition that goes into a TopoStats model bundle (copied there as model.py).

This file must stay self-contained: TopoStats imports it on its own and only needs torch and
dynamic-network-architectures (pip install dynamic-network-architectures), not nnU-Net.

TopoStats' model_predict_pytorch() resizes each grain crop to model_input_size, clamps heights to
[lower_norm_bound, upper_norm_bound], scales them to 0-1, calls the model, applies sigmoid and thresholds at
`confidence`. It expects one output channel per foreground class and adds the background channel itself.
TopoStatsNNUNet adapts nnU-Net to that:
  * input: per-image z-score, which is what nnU-Net was trained on (the 0-1 scaling cancels out)
  * output: log-odds of nnU-Net's softmax probabilities for DNA and protein, so TopoStats' sigmoid gives the
    real probabilities back and `confidence` is a probability threshold
"""

import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet


def build_plain_unet(config: dict, cls: type = PlainConvUNet) -> PlainConvUNet:
    """
    Build nnU-Net's 2D U-Net from the ``arch_kwargs`` in plans.json (copied into config.yaml).

    Parameters
    ----------
    config : dict
        Bundle configuration, with ``arch_kwargs`` and ``num_classes``.
    cls : type
        Class to build: ``PlainConvUNet`` or a subclass of it.

    Returns
    -------
    PlainConvUNet
        The network, without trained weights.
    """
    a = config["arch_kwargs"]
    return cls(
        input_channels=1,
        num_classes=config["num_classes"],
        n_stages=a["n_stages"],
        features_per_stage=a["features_per_stage"],
        conv_op=torch.nn.Conv2d,
        kernel_sizes=a["kernel_sizes"],
        strides=a["strides"],
        n_conv_per_stage=a["n_conv_per_stage"],
        n_conv_per_stage_decoder=a["n_conv_per_stage_decoder"],
        conv_bias=a["conv_bias"],
        norm_op=torch.nn.InstanceNorm2d,
        norm_op_kwargs=a["norm_op_kwargs"],
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs=a["nonlin_kwargs"],
        deep_supervision=False,
    )


class TopoStatsNNUNet(PlainConvUNet):
    """U-Net from nnU-Net with TopoStats-style input and output. Same weights and weight names as PlainConvUNet."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict DNA and protein log-odds for a batch of images.

        Parameters
        ----------
        x : torch.Tensor
            Batch of images, shape (B, 1, H, W).

        Returns
        -------
        torch.Tensor
            Log-odds of the DNA and protein probabilities, shape (B, 2, H, W). TopoStats' sigmoid turns these back
            into nnU-Net's softmax probabilities.
        """
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True, correction=0).clamp_min(1e-8)
        logits = super().forward((x - mean) / std)  # (B, 3, H, W): background, DNA, protein
        probs = torch.softmax(logits, dim=1)[:, 1:]  # drop background -> (B, 2, H, W)
        probs = probs.clamp(1e-6, 1 - 1e-6)
        return torch.log(probs / (1 - probs))


def create_model(config: dict) -> TopoStatsNNUNet:
    """
    Create the model for TopoStats' load_torch_model_bundle().

    Parameters
    ----------
    config : dict
        The bundle's config.yaml and training_metadata.yaml, merged.

    Returns
    -------
    TopoStatsNNUNet
        The network, ready for load_torch_model_bundle() to load the weights into.
    """
    return build_plain_unet(config, cls=TopoStatsNNUNet)
