def _shim_transformers_compat() -> None:
    """Re-add helpers that newer transformers (5.x) removed.

    InstantMesh's vendored DiNo encoder
    (``src/models/encoder/dino.py``) does:

        from transformers.pytorch_utils import (
            find_pruneable_heads_and_indices,
            prune_linear_layer,
        )

    and at runtime calls ``self.get_head_mask(...)`` via the
    ``PreTrainedModel`` base class. All three were public-but-internal
    helpers in transformers <=4.x and were removed/relocated in 5.x as
    part of an internal cleanup. Modern Colab installs transformers
    5.x by default, so:

      * the ``pytorch_utils`` imports break at module-load time
        (caught at ``instantiate_from_config(config.model_config)``)
      * the ``get_head_mask`` call breaks at inference time inside
        ``ViTModel.forward`` (caught at ``model.forward_planes``)

    Reimplementing them locally and injecting them into
    ``transformers.pytorch_utils`` / ``PreTrainedModel`` avoids forcing
    a transformers downgrade (which is slow and risks knock-on
    dependency conflicts with diffusers / accelerate / huggingface-hub).
    The implementations here are lifted verbatim from transformers
    v4.46.0 -- they're tiny, pure-PyTorch helpers with no
    transformers-version-specific behavior.
    """
    try:
        import transformers.pytorch_utils as tpu  # type: ignore
        from transformers import PreTrainedModel  # type: ignore
    except Exception:
        # transformers itself isn't installed yet; nothing to shim. Whoever
        # called us is about to fail at the next import anyway.
        return

    from torch import nn

    if not hasattr(tpu, "find_pruneable_heads_and_indices"):
        def find_pruneable_heads_and_indices(  # type: ignore[misc]
            heads, n_heads, head_size, already_pruned_heads
        ):
            mask = torch.ones(n_heads, head_size)
            heads = set(heads) - already_pruned_heads
            for head in heads:
                head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                mask[head] = 0
            mask = mask.view(-1).contiguous().eq(1)
            index = torch.arange(len(mask))[mask].long()
            return heads, index

        tpu.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices

    if not hasattr(tpu, "prune_linear_layer"):
        def prune_linear_layer(layer: "nn.Linear", index, dim: int = 0) -> "nn.Linear":  # type: ignore[misc]
            index = index.to(layer.weight.device)
            W = layer.weight.index_select(dim, index).clone().detach()
            if layer.bias is not None:
                if dim == 1:
                    b = layer.bias.clone().detach()
                else:
                    b = layer.bias[index].clone().detach()
            new_size = list(layer.weight.size())
            new_size[dim] = len(index)
            new_layer = nn.Linear(
                new_size[1], new_size[0], bias=layer.bias is not None
            ).to(layer.weight.device)
            new_layer.weight.requires_grad = False
            new_layer.weight.copy_(W.contiguous())
            new_layer.weight.requires_grad = True
            if layer.bias is not None:
                new_layer.bias.requires_grad = False
                new_layer.bias.copy_(b.contiguous())
                new_layer.bias.requires_grad = True
            return new_layer

        tpu.prune_linear_layer = prune_linear_layer

    if not hasattr(PreTrainedModel, "get_head_mask"):
        def _convert_head_mask_to_5d(self, head_mask, num_hidden_layers):
            if head_mask.dim() == 1:
                head_mask = (
                    head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                )
                head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.to(dtype=self.dtype)
            return head_mask

        def get_head_mask(
            self, head_mask, num_hidden_layers, is_attention_chunked=False
        ):
            if head_mask is not None:
                head_mask = self._convert_head_mask_to_5d(head_mask, num_hidden_layers)
                if is_attention_chunked is True:
                    head_mask = head_mask.unsqueeze(-1)
            else:
                head_mask = [None] * num_hidden_layers
            return head_mask

        PreTrainedModel._convert_head_mask_to_5d = _convert_head_mask_to_5d  # type: ignore[attr-defined]
        PreTrainedModel.get_head_mask = get_head_mask  # type: ignore[attr-defined]