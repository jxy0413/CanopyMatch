# VMamba-Small and the CUDA scan

The full model uses the SCD architecture from [ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba/tree/9ce9cec13f9ea14bc0ad91f071577ec9b3a97983), with its VMamba-Small encoder, three decoders and dual-date endpoint predictions. The repository keeps this dependency external. The matching modules, losses and mask decoding can be imported with just PyTorch.

## Set up the external dependency

Start from the CanopyMatch repository root in an activated Linux environment with CUDA-enabled PyTorch, a matching CUDA toolkit including `nvcc`, and this project's Python dependencies. The reference training environment used PyTorch 2.7.1 with CUDA 12.8. Keep the checkout alongside the project and set `PYTHONPATH` in every new shell.

```bash
git clone https://github.com/ChenHongruixuan/ChangeMamba.git ../ChangeMamba
git -C ../ChangeMamba checkout --detach 9ce9cec13f9ea14bc0ad91f071577ec9b3a97983
export CHANGEMAMBA_ROOT="$(cd ../ChangeMamba && pwd)"
export PYTHONPATH="$CHANGEMAMBA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -r requirements.txt
python -c 'import torch, triton; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())'
nvcc --version
```

The pinned upstream build script hard-codes GPU architectures. The following command builds only the required `oflex` extension for the current GPU (e.g. SM89 or SM120). It adjusts the compiler flags in a temporary copy and leaves the upstream checkout intact. The compiler must support your target architecture.

```bash
MAX_JOBS=2 python tools/build_scan.py
python -c 'import torch, selective_scan_cuda_oflex, changedetection; print(changedetection.__file__)'
CANOPYMATCH_TEST_CUDA=1 python -m unittest discover -s tests -p 'test_model.py' -v
```

Rebuild the extension after switching GPU architecture or changing PyTorch or its CUDA ABI. The CPU unit tests can be run without the environment flag or the external checkout.

## Weights and model interface

For training, use the **VMamba-Small** encoder file `vssm_small_0229_ckpt_epoch_222.pth` from the [upstream pretrained weights](https://zenodo.org/records/14037769). Verify the file before loading it. The reference SHA-256 is `c540366e366d81acf69251810e7ea7268e0ca8bcb6843f3b773c1f0105bd30cb`. The encoder load checks tensor shapes and leaves the four output normalization layers at their initial values.

For full-model inference, construct the corresponding configuration with `pretrained=None` and load the trained state dictionary. Use the same variant, radii and iteration count as in training. Several variants have identical parameter names and shapes.

```python
import torch
from models import CanopyMatch, predict

model = CanopyMatch(num_classes=5, variant="abc", radii=(2, 1), iterations=5)
checkpoint = torch.load("best.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
model.cuda().eval()
# a and b are ImageNet-normalized B x 3 x H x W tensors in chronological order.
with torch.inference_mode():
    logits, unmatched = model(a.cuda(), b.cuda(), return_maps=True)
    prediction = predict(logits, num_classes=5)
```

Use `num_classes=3` for SECOND and LsSCD-Ex. The returned logits are ordered as change, first-date semantics and second-date semantics. The optional `unmatched` dictionary uses keys 2 and 3 for strides 4 and 8. Each value is an ordered pair of unmatched mass maps.

| Variant | Active components or intervention |
|---|---|
| `base` or `baseline` | Unmodified fusion, no SADM, LCMM or MRRM |
| `a` | SADM at both fine scales |
| `ab` | SADM and LCMM with matched mass as the mixing weight |
| `abc` | Full CanopyMatch |
| `no_energy`, `no_gradients` | Remove local energy normalization or the gradient channels |
| `independent`, `no_smoothing` | Independent matching or unsmoothed affinities |
| `aligned_only`, `no_agreement` | Unit mixing weight or reliability without neighborhood agreement |
| `stride4_only`, `stride8_only` | Match only at the specified stride and retain both SADM blocks |

## Attribution

[ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba) is distributed under its [Apache 2.0 license](https://github.com/ChenHongruixuan/ChangeMamba/blob/9ce9cec13f9ea14bc0ad91f071577ec9b3a97983/LICENSE). The change path in `models/canopymatch.py` adapts the order of operations in its hierarchical change decoder to insert local matching residuals before top-down smoothing. The external VMamba code, CUDA extension and encoder weights remain under their respective upstream terms.
