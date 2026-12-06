"""Shared code for the ASVspoof 2019 LA deepfake-audio detector.

Both the training notebook and the testing notebook import from here, so the
audio -> spectrogram preprocessing is defined in exactly one place and can't
drift between training and testing (the bug in the original project).

Expected dataset layout (what you get after unzipping LA.zip):

    LA/
      ASVspoof2019_LA_train/flac/LA_T_*.flac
      ASVspoof2019_LA_dev/flac/LA_D_*.flac
      ASVspoof2019_LA_eval/flac/LA_E_*.flac
      ASVspoof2019_LA_cm_protocols/
        ASVspoof2019.LA.cm.train.trn.txt
        ASVspoof2019.LA.cm.dev.trl.txt
        ASVspoof2019.LA.cm.eval.trl.txt

Labels: 0 = bonafide (real), 1 = spoof (fake).
Scores: the model's probability of *bonafide*; higher means "more likely real".
This is the convention ASVspoof uses when computing EER.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
import torchvision.models as models
from sklearn.metrics import roc_curve
from torch.utils.data import Dataset

LABEL_TO_ID = {"bonafide": 0, "spoof": 1}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

_PARTITIONS = {
    # partition: (audio folder, protocol file)
    "train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
    "dev": ("ASVspoof2019_LA_dev", "ASVspoof2019.LA.cm.dev.trl.txt"),
    "eval": ("ASVspoof2019_LA_eval", "ASVspoof2019.LA.cm.eval.trl.txt"),
}


# --------------------------------------------------------------------------
# Feature settings
# --------------------------------------------------------------------------
@dataclass
class FeatureConfig:
    sample_rate: int = 16000      # ASVspoof 2019 LA audio is 16 kHz
    clip_seconds: float = 4.0     # every clip is cropped / repeat-padded to this length
    n_fft: int = 512
    win_length: int = 400         # 25 ms
    hop_length: int = 160         # 10 ms
    n_mels: int = 80

    @property
    def num_samples(self) -> int:
        return int(self.sample_rate * self.clip_seconds)

    def to_dict(self) -> dict:
        return asdict(self)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Protocol files -> table of files and labels
# --------------------------------------------------------------------------
def read_protocol(la_root: str, partition: str) -> pd.DataFrame:
    """Read an official ASVspoof 2019 LA protocol file.

    Each line looks like:  LA_0079 LA_T_1138215 - - bonafide
                           LA_0039 LA_E_2834763 - A11 spoof
    Returns columns: speaker, file, attack, label_name, label, path
    """
    if partition not in _PARTITIONS:
        raise ValueError(f"partition must be one of {list(_PARTITIONS)}")
    audio_dir, proto_name = _PARTITIONS[partition]
    proto_path = os.path.join(la_root, "ASVspoof2019_LA_cm_protocols", proto_name)
    if not os.path.exists(proto_path):
        raise FileNotFoundError(
            f"Protocol file not found: {proto_path}\n"
            "Check LA_ROOT points at the unzipped 'LA' folder."
        )
    df = pd.read_csv(
        proto_path, sep=r"\s+", header=None,
        names=["speaker", "file", "system", "attack", "label_name"],
    )
    df["attack"] = df["attack"].replace("-", "bonafide")
    df["label"] = df["label_name"].map(LABEL_TO_ID).astype(int)
    df["path"] = df["file"].map(
        lambda f: os.path.join(la_root, audio_dir, "flac", f + ".flac")
    )
    missing = (~df["path"].map(os.path.exists)).sum()
    if missing:
        print(f"[warn] {missing} of {len(df)} audio files listed in {proto_name} are missing "
              "and were dropped.")
        df = df[df["path"].map(os.path.exists)]
    return df[["speaker", "file", "attack", "label_name", "label", "path"]].reset_index(drop=True)


def stratified_subset(df: pd.DataFrame, n: int | None, seed: int = 42) -> pd.DataFrame:
    """Take up to n rows while keeping the bonafide/spoof ratio. n=None keeps everything."""
    if n is None or n >= len(df):
        return df
    frac = n / len(df)
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=seed)
             for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


# --------------------------------------------------------------------------
# Audio -> log-mel spectrogram
# --------------------------------------------------------------------------
def load_audio(path: str, cfg: FeatureConfig, random_crop: bool) -> torch.Tensor:
    """Load a file as a mono float tensor of exactly cfg.num_samples samples."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))
    if sr != cfg.sample_rate:
        wav = torchaudio.functional.resample(wav, sr, cfg.sample_rate)

    n = cfg.num_samples
    if wav.numel() == 0:
        return torch.zeros(n)
    if wav.numel() < n:                       # short clip: repeat it until long enough
        reps = int(np.ceil(n / wav.numel()))
        wav = wav.repeat(reps)
    if wav.numel() > n:                       # long clip: crop
        start = random.randint(0, wav.numel() - n) if random_crop else 0
        wav = wav[start:start + n]
    return wav[:n]


class LogMel(nn.Module):
    """Waveform -> per-utterance standardised log-mel image with 3 channels.

    Standardising each spectrogram to mean 0 / std 1 puts it on roughly the same
    scale as an ImageNet-normalised image, which suits the pretrained backbone.
    The same function is used for training and testing.
    """

    def __init__(self, cfg: FeatureConfig):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate, n_fft=cfg.n_fft, win_length=cfg.win_length,
            hop_length=cfg.hop_length, n_mels=cfg.n_mels,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(top_db=80)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        spec = self.to_db(self.mel(wav))                       # (n_mels, frames)
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)
        return spec.unsqueeze(0).repeat(3, 1, 1)               # (3, n_mels, frames)


class ASVspoofDataset(Dataset):
    """Returns (features, label, file_id). Augmentation only when train=True."""

    def __init__(self, df: pd.DataFrame, cfg: FeatureConfig, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.frontend = LogMel(cfg)
        # Light SpecAugment: helps the model generalise to attacks it hasn't seen.
        self.augment = nn.Sequential(
            torchaudio.transforms.FrequencyMasking(freq_mask_param=10),
            torchaudio.transforms.TimeMasking(time_mask_param=30),
        ) if train else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wav = load_audio(row["path"], self.cfg, random_crop=self.train)
        x = self.frontend(wav)
        if self.augment is not None:
            x = self.augment(x)
        return x, int(row["label"]), row["file"]


def features_for_file(path: str, cfg: FeatureConfig) -> torch.Tensor:
    """Features for one audio file, exactly as the test set sees them (batch of 1)."""
    return LogMel(cfg)(load_audio(path, cfg, random_crop=False)).unsqueeze(0)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class CustomEfficientNetB0(nn.Module):
    """ImageNet-pretrained EfficientNet-B0 with a new 2-class head.

    (The original README said this model adds residual connections. It doesn't:
    the only change from stock EfficientNet-B0 is the classification head.)
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.base_model = models.efficientnet_b0(weights=weights)
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_features, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x)


def save_checkpoint(path: str, model: nn.Module, cfg: FeatureConfig, **extra) -> None:
    torch.save({"state_dict": model.state_dict(), "feature_config": cfg.to_dict(), **extra}, path)


def load_checkpoint(path: str, device: str | torch.device = "cpu"):
    """Returns (model, FeatureConfig, checkpoint dict). Uses weights_only=True (safe loading)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = CustomEfficientNetB0(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, FeatureConfig(**ckpt["feature_config"]), ckpt


# --------------------------------------------------------------------------
# Scoring and metrics
# --------------------------------------------------------------------------
@torch.no_grad()
def score_loader(model: nn.Module, loader, device) -> pd.DataFrame:
    """Run the model over a DataLoader. Returns file, label, bonafide_score."""
    model.eval()
    rows = []
    for x, y, files in loader:
        probs = torch.softmax(model(x.to(device)), dim=1)[:, LABEL_TO_ID["bonafide"]]
        rows += list(zip(files, y.tolist(), probs.cpu().tolist()))
    return pd.DataFrame(rows, columns=["file", "label", "bonafide_score"])


def compute_eer(labels, bonafide_scores) -> tuple[float, float]:
    """Equal Error Rate and the score threshold where it happens.

    labels: 0 = bonafide, 1 = spoof. bonafide_scores: higher = more likely real.
    Returns (eer, threshold). EER is a fraction (0.05 = 5%).
    """
    labels = np.asarray(labels)
    scores = np.asarray(bonafide_scores, dtype=float)
    if len(np.unique(labels)) < 2:
        return float("nan"), 0.5
    is_bonafide = (labels == LABEL_TO_ID["bonafide"]).astype(int)
    fpr, tpr, thresholds = roc_curve(is_bonafide, scores)   # positive class = bonafide
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[i] + fnr[i]) / 2)
    thr = float(np.clip(thresholds[i], 0.0, 1.0))
    return eer, thr


def predict_labels(bonafide_scores, threshold: float) -> np.ndarray:
    """Score >= threshold -> bonafide (0), otherwise spoof (1)."""
    return np.where(np.asarray(bonafide_scores) >= threshold,
                    LABEL_TO_ID["bonafide"], LABEL_TO_ID["spoof"])
