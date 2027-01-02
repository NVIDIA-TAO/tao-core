---
name: segmentation
metadata: {khai-guide: true}
description: >-
  Choose a segmentation model based on whether the output labels every pixel
  or locates objects described by an expression.
---

# Choose the mask contract

| User needs | Inputs | Model guide |
| --- | --- | --- |
| Semantic class map with a MiT encoder | Image and class vocabulary | `segmentation/segformer/SKILL.md` |
| Semantic class map with a Swin backbone and OneFormer checkpoint | Image, class vocabulary and local tokenizer | `segmentation/oneformer/SKILL.md` |
| Mask for a phrase such as “the van on the left” | Image and referring expression | `segmentation/mask-grounding-dino/SKILL.md` |

For semantic segmentation, confirm `segmentation.semantic.v1` and
`semantic.class-mask`. A labelled row needs `file_name` and a `target`
class-ID raster at the original image resolution. Check `task_options.class_ids`
in output-channel order and the dataset's `ignore_index` before scoring.
Compare `miou` and `pixel_accuracy` on the same classes and split.

For referring expressions, use `segmentation.referring.v1`. A phrase can match
multiple objects or none. If the request needs separate instance IDs or panoptic
output, check `catalog` for that exact task before proposing a model.
