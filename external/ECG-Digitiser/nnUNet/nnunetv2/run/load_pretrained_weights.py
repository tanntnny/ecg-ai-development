import torch
from torch._dynamo import OptimizedModule
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist


def _load_checkpoint(path, *, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # Older torch releases do not support the weights_only keyword.
        return torch.load(path, map_location=map_location)


def load_pretrained_weights(network, fname, verbose=False):
    """
    Transfers all weights between matching keys in state_dicts. matching is done by name and we only transfer if the
    shape is also the same. Segmentation layers (the 1x1(x1) layers that produce the segmentation maps)
    identified by keys ending with '.seg_layers') are not transferred!

    If the pretrained weights were obtained with a training outside nnU-Net and DDP or torch.optimize was used,
    you need to change the keys of the pretrained state_dict. DDP adds a 'module.' prefix and torch.optim adds
    '_orig_mod'. You DO NOT need to worry about this if pretraining was done with nnU-Net as
    nnUNetTrainer.save_checkpoint takes care of that!

    """
    if dist.is_initialized():
        saved_model = _load_checkpoint(fname, map_location=torch.device('cuda', dist.get_rank()))
    else:
        saved_model = _load_checkpoint(fname)
    pretrained_dict = saved_model['network_weights']

    skip_strings_in_pretrained = [
        '.seg_layers.',
    ]

    if isinstance(network, DDP):
        mod = network.module
    else:
        mod = network
    if isinstance(mod, OptimizedModule):
        mod = mod._orig_mod

    model_dict = mod.state_dict()
    compatible_pretrained_dict = {}
    skipped_missing = []
    skipped_mismatched_shape = []

    for key, value in pretrained_dict.items():
        if any(skip in key for skip in skip_strings_in_pretrained):
            continue
        if key not in model_dict:
            skipped_missing.append(key)
            continue
        if model_dict[key].shape != value.shape:
            skipped_mismatched_shape.append((key, tuple(value.shape), tuple(model_dict[key].shape)))
            continue
        compatible_pretrained_dict[key] = value

    if not compatible_pretrained_dict:
        raise RuntimeError(
            "No compatible pretrained weights could be loaded for the current nnU-Net architecture. "
            "The checkpoint and planned network do not share any non-segmentation parameters with matching shapes."
        )

    model_dict.update(compatible_pretrained_dict)

    print("################### Loading pretrained weights from file ", fname, '###################')
    if verbose:
        print("Below is the list of compatible overlapping blocks in pretrained model and nnUNet architecture:")
        for key, value in compatible_pretrained_dict.items():
            print(key, 'shape', value.shape)
        if skipped_mismatched_shape:
            print(f"Skipped {len(skipped_mismatched_shape)} parameter(s) due to shape mismatch.")
            for key, pretrained_shape, model_shape in skipped_mismatched_shape[:20]:
                print(
                    f"  shape mismatch: {key} pretrained={pretrained_shape} current={model_shape}"
                )
            if len(skipped_mismatched_shape) > 20:
                print(f"  ... {len(skipped_mismatched_shape) - 20} more mismatched parameter(s)")
        if skipped_missing:
            print(f"Skipped {len(skipped_missing)} parameter(s) missing from the current model.")
            for key in skipped_missing[:20]:
                print(f"  missing key: {key}")
            if len(skipped_missing) > 20:
                print(f"  ... {len(skipped_missing) - 20} more missing parameter(s)")
        print("################### Done ###################")
    mod.load_state_dict(model_dict)
