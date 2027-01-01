# InstantMesh, step by step: image → multi-view → 3D mesh / voxels

Six self-contained Jupyter notebooks that take the [InstantMesh](https://github.com/TencentARC/InstantMesh)
pipeline (TencentARC, 2024) apart. Each stage is re-implemented inline, with explanations and
visualizations of the intermediate tensors.

```
photo ─01─► clean RGBA object ─02─► 6 views (Zero123++) ─03─► triplane ─► FlexiCubes mesh (.glb)
                                                              │
                                                              ├─04─► voxels / marching cubes
                                                              └─05─► NeRF variant: volume rendering + density voxels
                                                                     06: interactive 3D viewer
```

| notebook | what you learn |
|---|---|
| [`01_remove_background.ipynb`](01_remove_background.ipynb) | U²-Net segmentation (rembg), alpha mattes, re-framing the object the way the models expect |
| [`02_multiview_diffusion.ipynb`](02_multiview_diffusion.ipynb) | Zero123++ without the custom pipeline: VAE condition latent, CLIP-image "ramping", reference attention, a hand-written Euler-ancestral / v-prediction / CFG sampling loop, the 6 fixed camera poses |
| [`03_reconstruct_mesh_instantmesh.ipynb`](03_reconstruct_mesh_instantmesh.ipynb) | the LRM: OpenGL cameras, DINO ViT with adaLN camera modulation, triplane transformer, triplane sampling, SDF / deformation / weight decoders, a full FlexiCubes implementation, nvdiffrast rendering, vertex colors and UV texture baking |
| [`04_triplane_to_voxels.ipynb`](04_triplane_to_voxels.ipynb) | sampling the triplane SDF on a regular grid: occupancy, surface voxels, voxel export (.glb / .npz), marching cubes, comparison with FlexiCubes |
| [`05_reconstruct_nerf_instantnerf.ipynb`](05_reconstruct_nerf_instantnerf.ipynb) | the stage-1 NeRF model: ray generation, ray-box intersection, coarse + importance sampling, alpha compositing, a density voxel grid, and marching cubes at σ = 10 |
| [`06_view_3d_model.ipynb`](06_view_3d_model.ipynb) | mesh statistics and an embedded three.js viewer; writes a standalone HTML viewer for every model |
| [`A1_inspect_models_and_checkpoints.ipynb`](A1_inspect_models_and_checkpoints.ipynb) | appendix (CPU only): the HF cache layout, Zero123++ `model_index.json` and component configs, the CLIP tokenizer on an empty prompt, how much the InstantMesh UNet fine-tune changed each block, checkpoint structure (base vs. large, mesh vs. NeRF), the official configs |

## Design rules

* **No hidden code.** Every class and function a notebook uses is defined in that notebook.
  Only third-party libraries are imported (torch, diffusers, transformers, rembg, nvdiffrast,
  xatlas, trimesh, …). Shared pieces (cameras, encoder, transformer) are deliberately repeated in
  03 and 05 so each notebook reads top to bottom on its own.
* **Nothing is downloaded.** Pretrained models are read from `weights/` and the local Hugging
  Face cache; notebook 02 sets `HF_HUB_OFFLINE=1`.
* **Same weights as the official code.** Parameter names match the official implementation,
  so the released checkpoints load with `strict=True`.
* Notebooks only communicate through files in `outputs/<EXAMPLE>/`.

## Setup

Use the existing conda environment:

```bash
conda activate tencentarc
jupyter lab        # or open the folder in VS Code and pick the "tencentarc" kernel
```

Main packages in that environment: torch 2.15 (CUDA), diffusers 0.43, transformers 5.27,
rembg 2.0, nvdiffrast 0.4, xatlas, PyMCubes, scikit-image, trimesh, plotly, opencv, einops.

### Weights (not in git)

`weights/` (git-ignored) must contain the files from the Hugging Face repo `TencentARC/InstantMesh`:

| file | size | used by |
|---|---|---|
| `diffusion_pytorch_model.bin` | 1.7 GB | 02: InstantMesh fine-tuned Zero123++ UNet |
| `instant_mesh_base.ckpt` | 1.3 GB | 03, 04 |
| `instant_nerf_base.ckpt` | 1.3 GB | 05 |
| `instant_mesh_large.ckpt`, `instant_nerf_large.ckpt` | 1.5 GB each | optional (16 layers, 80 triplane channels) |

Other pretrained models, expected in the local caches:

* `~/.cache/huggingface/hub/models--sudo-ai--zero123plus-v1.2`: Zero123++ v1.2 (UNet, VAE, CLIP text and vision encoders, scheduler)
* `~/.u2net/u2net.onnx`: U²-Net for rembg

DINO ViT-B/16 does not need to be downloaded: its architecture is defined in notebook 03 and all
of its weights are inside the InstantMesh checkpoints.

## Running

Run the notebooks in order (01 → 06); the appendix A1 can run any time. To process another image, put it in `inputs/` and change
`EXAMPLE` / `INPUT_PATH` in notebook 01 and `EXAMPLE` in the others. Timings on an RTX 3060
Laptop GPU (6 GB):

| notebook | time | peak VRAM (PyTorch) |
|---|---|---|
| 01 | ~15 s | CPU |
| 02 | 2–5 min (75 steps at 0.5–2.3 s/step, slower when other programs use the GPU) | 4.3 GB (fp16) |
| 03 | ~1.5 min (most of it loading + xatlas UV unwrapping) | 4.7 GB |
| 04 | ~30 s | < 2 GB |
| 05 | ~1 min | 3.0 GB |
| 06 | ~5 s | — |
| A1 | ~1 min | CPU |

Outputs for `EXAMPLE = "monas"`:

```
outputs/monas/
├── 01_foreground.png              RGBA, centered
├── 02_multiview.png               960×640 grid of 6 views
├── 03_mesh_vertex_colors.glb/.obj FlexiCubes mesh
├── 03_mesh_textured.glb           + 03_texture.png (xatlas UVs, baked from the triplane)
├── 03_triplane.pt                 [1, 3, 40, 64, 64] (input of notebook 04)
├── 04_voxels_96.glb/.npz          surface voxels (cubes) / occupancy grid
├── 04_marching_cubes_192.glb
├── 05_nerf_marching_cubes.glb
└── *.html                         standalone viewers (notebook 06)
```

## Folder layout

```
.
├── 01_…06_*.ipynb   the pipeline notebooks (committed with their outputs, so they can be read without running)
├── A1_*.ipynb       appendix: inspecting the pretrained models and checkpoints
├── inputs/          example photos (monas.jpeg, car.png)
├── weights/         checkpoints (git-ignored)
└── outputs/         everything the notebooks generate (git-ignored)
```

## References

* Xu et al., *InstantMesh: Efficient 3D Mesh Generation from a Single Image with Sparse-view Large Reconstruction Models*, 2024
* Shi et al., *Zero123++: a Single Image to Consistent Multi-view Diffusion Base Model*, 2023
* Hong et al., *LRM: Large Reconstruction Model for Single Image to 3D*, 2023
* Shen et al., *Flexible Isosurface Extraction for Gradient-Based Mesh Optimization* (FlexiCubes), SIGGRAPH 2023
* Chan et al., *Efficient Geometry-aware 3D GANs* (EG3D, triplanes), 2022
* Qin et al., *U²-Net: Going Deeper with Nested U-Structure for Salient Object Detection*, 2020
