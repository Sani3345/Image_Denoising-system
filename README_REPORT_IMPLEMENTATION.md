# Residual Block-Based U-Net — Report-aligned implementation

This branch adds a new implementation aligned with the Stage-II report, while leaving the original DnCNN/DIV2K scripts untouched for reference.

## Report-aligned configuration

- Residual Block-Based U-Net with encoder, bottleneck and decoder residual blocks
- Noise-residual prediction: restored image = clamp(noisy image - predicted noise, 0, 1)
- DND paired noisy/clean RGB images
- 192 × 192 random training patches
- Horizontal/vertical flips and random rotations
- Combined Charbonnier + SSIM loss (alpha = 0.8; epsilon = 0.001)
- AdamW optimizer, Cosine Annealing scheduler and gradient clipping
- 80 training epochs by default
- Best checkpoint selected by highest validation PSNR
- CSV training history with loss, MSE, PSNR and SSIM

The report does not specify the exact channel widths or a downloadable checkpoint in the repository. This implementation therefore makes the channel width configurable (default base width 48); it is a concrete reproducible implementation of the described architecture, not a claim that an unseen historical checkpoint was recovered.

## Dataset layout

Prepare paired images locally (the dataset is not committed to GitHub):

```
DND/
  noisy/
    image_001.png
    image_002.png
  clean/
    image_001.png
    image_002.png
```

The loader also accepts `noisy_images/clean_images` and `input/target`. Pairing is by filename stem.

## Install and train

```bash
pip install -r requirements.txt
python train_residual_unet.py --data /path/to/DND
```

Defaults are 80 epochs, 192-pixel patches, AdamW and Cosine Annealing. The best checkpoint and `training_history.csv` are saved under `checkpoints/`.

## Run the demonstration app

```bash
streamlit run app.py
```

Set the checkpoint path in the sidebar if it is stored elsewhere. Upload a noisy image to restore it. Upload its clean reference too if you want MSE, PSNR and SSIM calculated for that image. Without a clean reference, the app deliberately does not invent quality metrics.

## Important

The existing main-branch code is a DnCNN-inspired model trained on DIV2K with Gaussian noise and MSE/Adam. It is not the Residual U-Net described in the report. The files added here provide the report-aligned path; a compatible checkpoint must be trained from the paired dataset before the app can run inference. The report's aggregate results are presented in the report itself and are not fabricated as per-image demo results.
