# Original TransMorph integration

`transmorph_original3d` adapts the [original TransMorph repository](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration)
to USRegistrator's `(moving, fixed) -> (warped, ddf)` interface.
The separate registry name allows other implementations to coexist.

## Install and run

Use Python 3.12 and a compatible torch/torchvision pair. The local CPU target is
torch 2.8.0 / torchvision 0.23.0; install a CUDA-compatible pair for GPU runs.
Install core dependencies and the two optional dependencies before constructing Tiny:

```bash
python -m pip install -r requirements.txt -r requirements-transmorph.txt
git clone https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration.git .third_party/TransMorph
git -C .third_party/TransMorph checkout --detach 6357a1d7fc44c36db9b1d1ccaa372409253142cf
python scripts/check_transmorph_source.py
```
