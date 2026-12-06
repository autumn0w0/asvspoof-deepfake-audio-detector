# asvspoof-deepfake-audio-detector

Detects fake (**spoof**) speech versus real (**bonafide**) speech. Each clip becomes a log-mel spectrogram, and an
ImageNet-pretrained EfficientNet-B0 with a new 2-class head classifies it. The data is ASVspoof 2019 Logical Access (LA).

## Files

| File | What it does |
|---|---|
| `ad_utils.py` | Shared code: reads the official protocol files, turns audio into log-mel spectrograms, defines the model, computes EER. **Both notebooks import it, so training and testing use identical preprocessing.** |
| `Custom_EfficientNet_B0.ipynb` | Trains on the `train` partition, picks the best epoch and decision threshold on `dev`, saves `Custom_EfficientNet_B0.pth`. |
| `Testing_Custom_EfficientNet_B0_On_Unknown_data.ipynb` | Scores the saved model on the `eval` partition (unseen speakers and attacks). Reports EER, accuracy, balanced accuracy, a confusion matrix and EER for each attack type, saves `eval_predictions.csv`, and can check any single audio file. |

## Dataset

ASVspoof 2019 LA, from the official page: https://datashare.ed.ac.uk/handle/10283/3336. Download `LA.zip` (7.12 GB) and unzip it.
Set `LA_ROOT` in both notebooks to the unzipped `LA` folder. It's licensed under ODC-BY, so cite the ASVspoof 2019 papers if you publish results.

| Partition | Files | Bonafide / spoof | Used for |
|---|---|---|---|
| train (`LA_T_*`) | 25,380 | 2,580 / 22,800 | training |
| dev (`LA_D_*`) | 24,844 | 2,548 / 22,296 | choosing the epoch and threshold |
| eval (`LA_E_*`) | 71,237 | 7,355 / 63,882 | final test only |

## How to run

1. Put `ad_utils.py` next to the notebooks. On Colab or Kaggle, upload it alongside them.
2. Open the training notebook, set `LA_ROOT`, and run all cells. A GPU is strongly recommended. For a quick trial, set
   `MAX_TRAIN_FILES` / `MAX_DEV_FILES` (for example 2000).
3. Open the testing notebook, set `LA_ROOT`, and run all cells.

Requirements: `torch torchvision torchaudio soundfile scikit-learn pandas matplotlib`.

## Improvements over the first version

- **Fixed a train/test preprocessing mismatch.** The old test notebook converted images to grayscale and normalised them in a
  way training never did. Both notebooks now share one preprocessing function.
- **Added the missing audio-to-spectrogram step.** The original started from PNG spectrograms whose generation code wasn't included.
- **Uses the official splits instead of a random split.** The old version randomly split the train partition, so
  the same speakers and attacks appeared in training and testing. That's why it reported ~99.9% accuracy, but only 80.55% on
  new data.
- **Reports EER, the standard ASVspoof metric,** plus balanced accuracy and a confusion matrix. Plain accuracy is misleading
  here because about 90% of files are spoof.
- **Handles the class imbalance** with a class-weighted loss, and picks the decision threshold on dev rather than using argmax.
- **Other fixes:** seeded runs, early stopping, `weights=` instead of the deprecated `pretrained=True`, safe checkpoint loading
  (`weights_only=True`), and no hardcoded Google Drive paths.
- **Corrected the description.** The model is stock EfficientNet-B0 with a new head; there are no added residual connections.
  The old figure of 80.85% was also a typo for the notebook's 80.55%.

There are no results yet for the new version. Run the notebooks to produce them.
