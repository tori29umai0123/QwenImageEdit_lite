# Third Party Notices

This repository bundles code copied from the local ComfyUI installation at:

- `C:\ComfyUI`

Bundled destination:

- `vendor/comfyui`

Primary bundled components:

- `comfy/`
- `comfy_api/`
- `comfy_execution/`
- `comfy_extras/`
- `comfy_aimdo/`
- `comfy_kitchen/`
- `nodes.py`
- `folder_paths.py`
- `node_helpers.py`
- `latent_preview.py`
- `cuda_malloc.py`
- `protocol.py`
- `LICENSE`

License treatment:

- This project is distributed under GPLv3 because it includes copied ComfyUI runtime code.
- See [LICENSE](E:\QwenImageEdit_lite\LICENSE).

Operational note:

- Runtime execution is fixed to the bundled `vendor/comfyui`.
- The local `C:\ComfyUI` installation is not used at inference time.
