"""PyTorch Dataset / DataLoader construction."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .data_utils import class_counts
from .preprocessing import load_fundus_from_cfg


def build_transform(cfg: dict, train: bool):
    from torchvision import transforms as T

    p, a = cfg["preprocessing"], cfg["augmentation"]
    ops = []
    if train:
        ops.append(T.ToPILImage())
        if a["hflip"]:
            ops.append(T.RandomHorizontalFlip())
        if a["vflip"]:
            ops.append(T.RandomVerticalFlip())
        ops.append(T.RandomAffine(degrees=a["rotation_deg"], translate=(a["translate"], a["translate"]),
                                  scale=(0.9, 1.1)))
        ops.append(T.ColorJitter(brightness=a["brightness"], contrast=a["contrast"], saturation=a["saturation"]))
    ops += [T.ToTensor(), T.Normalize(p["mean"], p["std"])]
    return T.Compose(ops)


def array_to_tensor(rgb_uint8: np.ndarray, cfg_or_ckpt_pre: dict) -> torch.Tensor:
    """Preprocessed uint8 HxWx3 -> normalised 1x3xHxW tensor (same normalisation as evaluation)."""
    mean = torch.tensor(cfg_or_ckpt_pre["mean"]).view(3, 1, 1)
    std = torch.tensor(cfg_or_ckpt_pre["std"]).view(3, 1, 1)
    t = torch.from_numpy(rgb_uint8).permute(2, 0, 1).float() / 255.0
    return ((t - mean) / std).unsqueeze(0)


class FundusDataset(Dataset):
    def __init__(self, df, cfg: dict, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.transform = build_transform(cfg, train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = load_fundus_from_cfg(row["path"], self.cfg)
        return self.transform(img), int(row["label"])


def make_loader(df, cfg: dict, train: bool, sampler_mode: bool = False) -> DataLoader:
    t = cfg["train"]
    ds = FundusDataset(df, cfg, train=train)
    kw = dict(batch_size=t["batch_size"], num_workers=t["num_workers"], pin_memory=torch.cuda.is_available())
    if train:
        sampler = None
        if sampler_mode:
            counts = class_counts(df["label"], len(cfg["classes"]["names"])).astype(float)
            cw = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
            sw = cw[df["label"].to_numpy()]
            sampler = WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), num_samples=len(df), replacement=True)
        return DataLoader(ds, shuffle=sampler is None, sampler=sampler, drop_last=True, **kw)
    return DataLoader(ds, shuffle=False, drop_last=False, **kw)
