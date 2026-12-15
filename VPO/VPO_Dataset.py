import os
import csv
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, Optional, Union, List, Any

import torch
import torchaudio
from torch.utils.data import Dataset
from torchvision import transforms as vt
from PIL import Image

################ VPO-MS (CVAP랑 동일 - 멀티소스만 남김) ################ 
class VPODataset(Dataset):
    """
    CAVP-style VPO dataset wrapper with a drop-in ACL-SSL-like interface.

    What is matched to CAVP:
    - Multi-source samples are grouped by img_Id.
    - Audio is created source-by-source, then mixed with waveform addition.
    - Stereo position information (audio_pos) is injected before mixing.
    - Audio is center-cropped/padded to `audio_len` seconds per source, as in CAVP.
    - GT for VPO-MS/VPO-MSMI is taken as a *sample-level mask* (one mask per image),
      instead of runtime union over instance masks.

    What is kept for compatibility:
    - __getitem__ returns a dict with keys:
      images, audios, gts, labels, ids, gtid, aud_name, source_count
    - You can choose how the CAVP-style stereo audio is returned:
      * "stereo"   -> Tensor [2, T]   (closest to CAVP)
      * "concat"   -> Tensor [2*T]    (keeps 1-D style while preserving stereo creation)
      * "mono_mean"-> Tensor [T]      (downmix after CAVP-style construction)

    Notes:
    - If your evaluation code expects binary GT, keep `binary_gt=True`.
      The *file selection* is still CAVP-style (sample-level mask), but the
      returned tensor is binarized for compatibility.
    - If your metadata does not contain audio_pos, a default of 0.5 is used.
    """

    def __init__(
        self,
        data_path: str,
        split: str,
        is_train: bool = True,
        input_resolution: int = 224,
        audio_root: Optional[str] = None,
        audio_len: float = 0.96,
        audio_output_mode: str = "stereo",   # "stereo" | "concat" | "mono_mean"
        binary_gt: bool = True,
        use_sample_level_mask: bool = True,
        min_sources: int = 2,
        require_all_audio_present: bool = True,
    ) -> None:
        super().__init__()

        self.SAMPLE_RATE = 16000
        self.split = split
        self.csv_dir = Path("VPO/metadata") / f"{split}.csv"
        self.setting = "VPO-" + split.split("_")[1].upper()  # e.g. VPO-SS, VPO-MS, VPO-MSMI
        self.data_path = data_path
        self.audio_root = audio_root or "/data3/local_datasets/ACL_Datasets/VGGSound/audios"
        self.audio_len = float(audio_len)
        self.audio_output_mode = audio_output_mode
        self.binary_gt = binary_gt
        self.use_sample_level_mask = use_sample_level_mask
        self.min_sources = int(min_sources)
        self.require_all_audio_present = bool(require_all_audio_present)

        self.samples: List[Dict[str, Any]] = []

        self._build_samples()
        self._build_transforms(is_train=is_train, input_resolution=input_resolution)

    # ---------------------------
    # Utilities
    # ---------------------------
    @staticmethod
    def _digits_only(value: Union[str, int]) -> str:
        return re.sub(r"\D", "", str(value))

    def _build_transforms(self, is_train: bool, input_resolution: int) -> None:
        if is_train:
            self.image_transform = vt.Compose([
                vt.Resize((int(input_resolution * 1.1), int(input_resolution * 1.1)), vt.InterpolationMode.BICUBIC),
                vt.ToTensor(),
                vt.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711)),
                vt.RandomCrop((input_resolution, input_resolution)),
                vt.RandomHorizontalFlip(),
            ])
        else:
            self.image_transform = vt.Compose([
                vt.Resize((input_resolution, input_resolution), vt.InterpolationMode.BICUBIC),
                vt.ToTensor(),
                vt.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711)),
            ])

        self.gt_transform = vt.Compose([
            vt.Resize((224, 224), vt.InterpolationMode.NEAREST),
            vt.PILToTensor(),  # preserves class IDs
        ])

    def _resolve_image_path(self, cate: str, img_name: str) -> Optional[str]:
        candidates = []
        if self.setting == "VPO-SS":
            candidates.extend([
                os.path.join(self.data_path, self.setting, "data", cate, f"{img_name}.jpg"),
                os.path.join(self.data_path, self.setting, "data", f"{img_name}.jpg"),
            ])
        else:
            candidates.extend([
                os.path.join(self.data_path, self.setting, "data", f"{img_name}.jpg"),
                os.path.join(self.data_path, self.setting, "data", cate, f"{img_name}.jpg"),
            ])
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    def _resolve_audio_path(self, aud_name: str) -> Optional[str]:
        # CAVP uses args.vgg_data_path / "audios" / f"{x}.wav"
        candidates = [
            os.path.join(self.audio_root, f"{aud_name}.wav"),
            os.path.join(self.audio_root, "audios", f"{aud_name}.wav"),
        ]
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    def _dedup_existing_paths(self, candidates: List[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for p in candidates:
            if p not in seen and os.path.isfile(p):
                out.append(p)
                seen.add(p)
        return out

    def _resolve_sample_level_mask_candidates(self, cate: str, img_name: str) -> List[str]:
        """
        CAVP VPO-MS uses one sample-level mask per image, typically:
            VPO/VPO-MS/mask/{img_id}.png
        We also allow a category-subdir variant for local layouts.
        """
        candidates = [
            os.path.join(self.data_path, self.setting, "mask", f"{img_name}.png"),
            os.path.join(self.data_path, self.setting, "mask", cate, f"{img_name}.png"),
        ]

        # VPO-MSMI sometimes falls back to VPO-MS assets for single-instance samples.
        if self.setting == "VPO-MSMI":
            candidates.extend([
                os.path.join(self.data_path, "VPO-MS", "mask", f"{img_name}.png"),
                os.path.join(self.data_path, "VPO-MS", "mask", cate, f"{img_name}.png"),
            ])

        return self._dedup_existing_paths(candidates)

    def _resolve_instance_mask_candidates(self, cate: str, img_name: str, ann_digits: str) -> List[str]:
        ann_name_with_img = f"{img_name}_{ann_digits}"

        if self.setting == "VPO-SS":
            candidates = [
                os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_name_with_img}.png"),
                os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_digits}.png"),
            ]
        else:
            # Prefer the current setup first. Only fall back to VPO-SS layout if needed.
            candidates = [
                os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_name_with_img}.png"),
                os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_digits}.png"),
                os.path.join(self.data_path, "VPO-SS", "mask", cate, f"{ann_name_with_img}.png"),
            ]

        return self._dedup_existing_paths(candidates)

    # ---------------------------
    # CAVP-style sample building
    # ---------------------------
    def _build_samples(self) -> None:
        rows: List[Dict[str, str]] = []
        with self.csv_dir.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("split", "").strip() == "train":
                    continue
                rows.append(row)

        # Single-source: row-wise, similar to current code
        if self.setting == "VPO-SS":
            for row in rows:
                cate = row.get("cateName", "").strip()
                img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
                aud_name = row.get("vgg_file", "").strip()
                ann_digits = f"{int(self._digits_only(row.get('ann_Ids', '0'))):012d}"
                audio_pos = float(row.get("audio_pos", 0.5))

                img_path = self._resolve_image_path(cate, img_name)
                aud_path = self._resolve_audio_path(aud_name)
                mask_candidates = self._resolve_instance_mask_candidates(cate, img_name, ann_digits)

                if img_path and aud_path and len(mask_candidates) > 0:
                    self.samples.append({
                        "img_path": img_path,
                        "audio_paths": [aud_path],
                        "audio_pos": [audio_pos],
                        "gt_paths": [mask_candidates[0]],
                        "labels": [cate],
                        "img_id": img_name,
                        "gt_ids": [ann_digits],
                        "aud_names": [aud_name],
                    })
            return

        # Multi-source: CAVP-style grouping by img_Id
        grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)

        ##### ---------- Test 수정본 ---------- #####
        # for row in rows:
        #     #if row['cateName'] == "male" or row['cateName'] == "female":
        #     if row['cateName'] == "keyboard":
        #         img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
        #         grouped[img_name].append(row)

        # for row in rows:
        #     img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
        #     #if grouped[img_name] and (row['cateName'] != "male" and row['cateName'] != "female"):
        #     if grouped[img_name] and (row['cateName'] != "keyboard"):
        #         grouped[img_name].append(row)
        ##### ---------- Test 수정본 ---------- #####

        ##### ---------- 원본 ---------- #####
        for row in rows:
            img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
            grouped[img_name].append(row)
        ##### ---------- 원본 ---------- #####

        for img_name, group_rows in grouped.items():
            labels: List[str] = []
            audio_paths: List[str] = []
            audio_pos: List[float] = []
            gt_ids: List[str] = []
            aud_names: List[str] = []
            img_path: Optional[str] = None
            gt_paths: List[str] = []
            expected_source_count = len(group_rows)

            #if "female" not in group_rows[0]['cateName'] or "male" not in group_rows[0]['cateName']:
            #if "bus" not in group_rows[0]['cateName']:
            #    continue


            for row in group_rows:
                cate = row.get("cateName", "").strip()
                aud_name = row.get("vgg_file", "").strip()
                ann_digits = f"{int(self._digits_only(row.get('ann_Ids', '0'))):012d}"
                pos = float(row.get("audio_pos", 0.5))


                if img_path is None:
                    img_path = self._resolve_image_path(cate, img_name)

                aud_path = self._resolve_audio_path(aud_name)
                sample_mask_candidates = self._resolve_sample_level_mask_candidates(cate, img_name)
                instance_mask_candidates = self._resolve_instance_mask_candidates(cate, img_name, ann_digits)

                if aud_path is not None:
                    audio_paths.append(aud_path)
                    audio_pos.append(pos)
                    aud_names.append(aud_name)
                    labels.append(cate)
                    gt_ids.append(ann_digits)

                # Prefer the true sample-level mask used by CAVP.
                # If it does not exist in the local layout, fall back to collecting
                # all instance masks so binary GT can represent all sounding objects.
                if len(gt_paths) == 0 and len(sample_mask_candidates) > 0:
                    gt_paths = [sample_mask_candidates[0]]
                elif len(gt_paths) == 0 and len(instance_mask_candidates) > 0:
                    gt_paths.extend(instance_mask_candidates)
                elif len(gt_paths) > 1 and len(instance_mask_candidates) > 0:
                    for p in instance_mask_candidates:
                        if p not in gt_paths:
                            gt_paths.append(p)

            # Keep only strict multi-source samples.
            # 1) The CSV group itself must describe at least `min_sources` rows.
            # 2) Every row in the group must have a resolvable audio file.
            # 3) After validation, the kept audio list must still have at least `min_sources` entries.
            if expected_source_count < self.min_sources:
                continue
            if self.require_all_audio_present and len(audio_paths) != expected_source_count:
                continue
            if len(audio_paths) < self.min_sources:
                continue

            if img_path and len(gt_paths) > 0:
                self.samples.append({
                    "img_path": img_path,
                    "audio_paths": audio_paths,
                    "audio_pos": audio_pos,
                    "gt_paths": gt_paths,
                    "labels": labels,
                    "img_id": img_name,
                    "gt_ids": gt_ids,
                    "aud_names": aud_names,
                })

    # ---------------------------
    # Audio: CAVP-style construction
    # ---------------------------
    def __len__(self) -> int:
        return len(self.samples)

    def _crop_audio_center(self, audio_waveform: torch.Tensor, sr: int = 16000) -> torch.Tensor:
        # CAVP crop_audio: center crop/pad to audio_len seconds
        if audio_waveform.ndim == 1:
            audio_waveform = audio_waveform.unsqueeze(0)
        mid_ = audio_waveform.shape[1] // 2
        sample_len = int(self.audio_len * sr)
        st = mid_ - sample_len // 2
        et = st + sample_len
        audio_waveform = audio_waveform[:, st:et]
        if audio_waveform.shape[1] != sample_len:
            r_num = sample_len // max(audio_waveform.shape[1], 1) + 1
            audio_waveform = audio_waveform.repeat(1, r_num)[:, :sample_len]
        return audio_waveform

    def _add_position_info(self, wave_: torch.Tensor, pos: float) -> torch.Tensor:
        # CAVP: mono wave [1, T] -> stereo [2, T] using audio_pos
        if wave_.ndim == 1:
            wave_ = wave_.unsqueeze(0)
        if wave_.shape[0] > 1:
            # Use mean mono before adding stereo position, matching CAVP semantics
            wave_ = wave_.mean(dim=0, keepdim=True)
        L = wave_ * (1.0 - pos)
        R = wave_ * pos
        stereo_ = torch.cat([L, R], dim=0)
        return stereo_

    def get_audio(self, item: int) -> torch.Tensor:
        sample = self.samples[item]
        audio_paths: List[str] = sample["audio_paths"]
        pos_list: List[float] = sample["audio_pos"]

        wave_list = []
        for p, pos in zip(audio_paths, pos_list):
            wav, rate = torchaudio.load(p)
            wav = torchaudio.transforms.Resample(rate, self.SAMPLE_RATE)(wav)
            wav = self._crop_audio_center(wav, sr=self.SAMPLE_RATE)
            wav = self._add_position_info(wav, pos)
            wave_list.append(wav)

        mixed = torch.stack(wave_list, dim=0).sum(dim=0)  # [2, T]

        if self.audio_output_mode == "stereo":
            return mixed
        if self.audio_output_mode == "concat":
            return torch.cat([mixed[0], mixed[1]], dim=0)
        if self.audio_output_mode == "mono_mean":
            return mixed.mean(dim=0)

        raise ValueError(f"Unknown audio_output_mode: {self.audio_output_mode}")

    # ---------------------------
    # Image / GT
    # ---------------------------
    def get_image(self, item: int) -> Image.Image:
        img_path: str = self.samples[item]["img_path"]
        return Image.open(img_path).convert("RGB")

    def get_gt(self, item: int) -> Optional[torch.Tensor]:
        gt_paths: List[str] = self.samples[item]["gt_paths"]
        gt_paths = [p for p in gt_paths if os.path.isfile(p)]
        if len(gt_paths) == 0:
            return None

        # Preferred case: a true sample-level mask exists (CAVP VPO-MS behavior).
        if len(gt_paths) == 1:
            gt = self.gt_transform(Image.open(gt_paths[0])).squeeze(0)
            if self.binary_gt:
                return (gt > 0).float().unsqueeze(0)
            return gt.long()

        # Fallback for local layouts that only provide per-instance masks.
        # For binary GT, union all instance masks so every sounding object is kept.
        if not self.binary_gt:
            raise ValueError(
                "Multiple instance masks found but binary_gt=False. "
                "Need a sample-level multiclass mask to preserve class IDs."
            )

        union_mask: Optional[torch.Tensor] = None
        for p in gt_paths:
            curr = self.gt_transform(Image.open(p)).squeeze(0)
            curr = (curr > 0)
            union_mask = curr if union_mask is None else (union_mask | curr)

        return union_mask.float().unsqueeze(0)

    def __getitem__(self, item: int) -> Dict[str, Union[torch.Tensor, str, List[str], int]]:
        audio = self.get_audio(item)
        image = self.image_transform(self.get_image(item))
        gt = self.get_gt(item)
        sample = self.samples[item]

        out: Dict[str, Union[torch.Tensor, str, List[str], int]] = {
            "images": image,
            "audios": audio,
            "labels": "|".join(sample["labels"]),
            "ids": sample["img_id"],
            "gtid": "|".join(sample["gt_ids"]),
            "aud_name": "|".join(sample["aud_names"]),
            "source_count": len(sample["audio_paths"]),
        }
        if gt is not None:
            out["gts"] = gt
        return out



################ VPO-MS (CVAP랑 동일) ################
# class VPODataset(Dataset):
#     """
#     CAVP-style VPO dataset wrapper with a drop-in ACL-SSL-like interface.

#     What is matched to CAVP:
#     - Multi-source samples are grouped by img_Id.
#     - Audio is created source-by-source, then mixed with waveform addition.
#     - Stereo position information (audio_pos) is injected before mixing.
#     - Audio is center-cropped/padded to `audio_len` seconds per source, as in CAVP.
#     - GT for VPO-MS/VPO-MSMI is taken as a *sample-level mask* (one mask per image),
#       instead of runtime union over instance masks.

#     What is kept for compatibility:
#     - __getitem__ returns a dict with keys:
#       images, audios, gts, labels, ids, gtid, aud_name, source_count
#     - You can choose how the CAVP-style stereo audio is returned:
#       * "stereo"   -> Tensor [2, T]   (closest to CAVP)
#       * "concat"   -> Tensor [2*T]    (keeps 1-D style while preserving stereo creation)
#       * "mono_mean"-> Tensor [T]      (downmix after CAVP-style construction)

#     Notes:
#     - If your evaluation code expects binary GT, keep `binary_gt=True`.
#       The *file selection* is still CAVP-style (sample-level mask), but the
#       returned tensor is binarized for compatibility.
#     - If your metadata does not contain audio_pos, a default of 0.5 is used.
#     """

#     def __init__(
#         self,
#         data_path: str,
#         split: str,
#         is_train: bool = True,
#         input_resolution: int = 224,
#         audio_root: Optional[str] = None,
#         audio_len: float = 0.96,
#         audio_output_mode: str = "stereo",   # "stereo" | "concat" | "mono_mean"
#         binary_gt: bool = True,
#         use_sample_level_mask: bool = True,
#     ) -> None:
#         super().__init__()

#         self.SAMPLE_RATE = 16000
#         self.split = split
#         self.csv_dir = Path("VPO/metadata") / f"{split}.csv"
#         self.setting = "VPO-" + split.split("_")[1].upper()  # e.g. VPO-SS, VPO-MS, VPO-MSMI
#         self.data_path = data_path
#         self.audio_root = audio_root or "/data3/local_datasets/ACL_Datasets/VGGSound/audios"
#         self.audio_len = float(audio_len)
#         self.audio_output_mode = audio_output_mode
#         self.binary_gt = binary_gt
#         self.use_sample_level_mask = use_sample_level_mask

#         self.samples: List[Dict[str, Any]] = []

#         self._build_samples()
#         self._build_transforms(is_train=is_train, input_resolution=input_resolution)

#     # ---------------------------
#     # Utilities
#     # ---------------------------
#     @staticmethod
#     def _digits_only(value: Union[str, int]) -> str:
#         return re.sub(r"\D", "", str(value))

#     def _build_transforms(self, is_train: bool, input_resolution: int) -> None:
#         if is_train:
#             self.image_transform = vt.Compose([
#                 vt.Resize((int(input_resolution * 1.1), int(input_resolution * 1.1)), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#                 vt.Normalize((0.48145466, 0.4578275, 0.40821073),
#                              (0.26862954, 0.26130258, 0.27577711)),
#                 vt.RandomCrop((input_resolution, input_resolution)),
#                 vt.RandomHorizontalFlip(),
#             ])
#         else:
#             self.image_transform = vt.Compose([
#                 vt.Resize((input_resolution, input_resolution), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#                 vt.Normalize((0.48145466, 0.4578275, 0.40821073),
#                              (0.26862954, 0.26130258, 0.27577711)),
#             ])

#         self.gt_transform = vt.Compose([
#             vt.Resize((224, 224), vt.InterpolationMode.NEAREST),
#             vt.PILToTensor(),  # preserves class IDs
#         ])

#     def _resolve_image_path(self, cate: str, img_name: str) -> Optional[str]:
#         candidates = []
#         if self.setting == "VPO-SS":
#             candidates.extend([
#                 os.path.join(self.data_path, self.setting, "data", cate, f"{img_name}.jpg"),
#                 os.path.join(self.data_path, self.setting, "data", f"{img_name}.jpg"),
#             ])
#         else:
#             candidates.extend([
#                 os.path.join(self.data_path, self.setting, "data", f"{img_name}.jpg"),
#                 os.path.join(self.data_path, self.setting, "data", cate, f"{img_name}.jpg"),
#             ])
#         for p in candidates:
#             if os.path.isfile(p):
#                 return p
#         return None

#     def _resolve_audio_path(self, aud_name: str) -> Optional[str]:
#         # CAVP uses args.vgg_data_path / "audios" / f"{x}.wav"
#         candidates = [
#             os.path.join(self.audio_root, f"{aud_name}.wav"),
#             os.path.join(self.audio_root, "audios", f"{aud_name}.wav"),
#         ]
#         for p in candidates:
#             if os.path.isfile(p):
#                 return p
#         return None

#     def _dedup_existing_paths(self, candidates: List[str]) -> List[str]:
#         out: List[str] = []
#         seen = set()
#         for p in candidates:
#             if p not in seen and os.path.isfile(p):
#                 out.append(p)
#                 seen.add(p)
#         return out

#     def _resolve_sample_level_mask_candidates(self, cate: str, img_name: str) -> List[str]:
#         """
#         CAVP VPO-MS uses one sample-level mask per image, typically:
#             VPO/VPO-MS/mask/{img_id}.png
#         We also allow a category-subdir variant for local layouts.
#         """
#         candidates = [
#             os.path.join(self.data_path, self.setting, "mask", f"{img_name}.png"),
#             os.path.join(self.data_path, self.setting, "mask", cate, f"{img_name}.png"),
#         ]

#         # VPO-MSMI sometimes falls back to VPO-MS assets for single-instance samples.
#         if self.setting == "VPO-MSMI":
#             candidates.extend([
#                 os.path.join(self.data_path, "VPO-MS", "mask", f"{img_name}.png"),
#                 os.path.join(self.data_path, "VPO-MS", "mask", cate, f"{img_name}.png"),
#             ])

#         return self._dedup_existing_paths(candidates)

#     def _resolve_instance_mask_candidates(self, cate: str, img_name: str, ann_digits: str) -> List[str]:
#         ann_name_with_img = f"{img_name}_{ann_digits}"

#         if self.setting == "VPO-SS":
#             candidates = [
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_name_with_img}.png"),
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_digits}.png"),
#             ]
#         else:
#             # Prefer the current setup first. Only fall back to VPO-SS layout if needed.
#             candidates = [
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_name_with_img}.png"),
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_digits}.png"),
#                 os.path.join(self.data_path, "VPO-SS", "mask", cate, f"{ann_name_with_img}.png"),
#             ]

#         return self._dedup_existing_paths(candidates)

#     # ---------------------------
#     # CAVP-style sample building
#     # ---------------------------
#     def _build_samples(self) -> None:
#         rows: List[Dict[str, str]] = []
#         with self.csv_dir.open("r", newline="", encoding="utf-8") as f:
#             for row in csv.DictReader(f):
#                 if row.get("split", "").strip() == "train":
#                     continue
#                 rows.append(row)

#         # Single-source: row-wise, similar to current code
#         if self.setting == "VPO-SS":
#             for row in rows:
#                 cate = row.get("cateName", "").strip()
#                 img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
#                 aud_name = row.get("vgg_file", "").strip()
#                 ann_digits = f"{int(self._digits_only(row.get('ann_Ids', '0'))):012d}"
#                 audio_pos = float(row.get("audio_pos", 0.5))

#                 img_path = self._resolve_image_path(cate, img_name)
#                 aud_path = self._resolve_audio_path(aud_name)
#                 mask_candidates = self._resolve_instance_mask_candidates(cate, img_name, ann_digits)

#                 if img_path and aud_path and len(mask_candidates) > 0:
#                     self.samples.append({
#                         "img_path": img_path,
#                         "audio_paths": [aud_path],
#                         "audio_pos": [audio_pos],
#                         "gt_paths": [mask_candidates[0]],
#                         "labels": [cate],
#                         "img_id": img_name,
#                         "gt_ids": [ann_digits],
#                         "aud_names": [aud_name],
#                     })
#             return

#         # Multi-source: CAVP-style grouping by img_Id
#         grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
#         for row in rows:
#             img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
#             grouped[img_name].append(row)

#         for img_name, group_rows in grouped.items():
#             labels: List[str] = []
#             audio_paths: List[str] = []
#             audio_pos: List[float] = []
#             gt_ids: List[str] = []
#             aud_names: List[str] = []
#             img_path: Optional[str] = None
#             gt_paths: List[str] = []

#             for row in group_rows:
#                 cate = row.get("cateName", "").strip()
#                 aud_name = row.get("vgg_file", "").strip()
#                 ann_digits = f"{int(self._digits_only(row.get('ann_Ids', '0'))):012d}"
#                 pos = float(row.get("audio_pos", 0.5))

#                 if img_path is None:
#                     img_path = self._resolve_image_path(cate, img_name)

#                 aud_path = self._resolve_audio_path(aud_name)
#                 sample_mask_candidates = self._resolve_sample_level_mask_candidates(cate, img_name)
#                 instance_mask_candidates = self._resolve_instance_mask_candidates(cate, img_name, ann_digits)

#                 if aud_path is not None:
#                     audio_paths.append(aud_path)
#                     audio_pos.append(pos)
#                     aud_names.append(aud_name)
#                     labels.append(cate)
#                     gt_ids.append(ann_digits)

#                 # Prefer the true sample-level mask used by CAVP.
#                 # If it does not exist in the local layout, fall back to collecting
#                 # all instance masks so binary GT can represent all sounding objects.
#                 if len(gt_paths) == 0 and len(sample_mask_candidates) > 0:
#                     gt_paths = [sample_mask_candidates[0]]
#                 elif len(gt_paths) == 0 and len(instance_mask_candidates) > 0:
#                     gt_paths.extend(instance_mask_candidates)
#                 elif len(gt_paths) > 1 and len(instance_mask_candidates) > 0:
#                     for p in instance_mask_candidates:
#                         if p not in gt_paths:
#                             gt_paths.append(p)


#             # Deduplicate preserve order
#             audio_paths = list(dict.fromkeys(audio_paths))
#             aud_names = list(dict.fromkeys(aud_names))
#             labels = list(dict.fromkeys(labels))
#             gt_ids = list(dict.fromkeys(gt_ids))

#             # Keep audio_pos aligned with first occurrence of each unique audio path
#             unique_audio_pos = []
#             seen_audio = set()
#             for p, pos in zip(audio_paths if False else [None], []):
#                 pass
#             # recompute aligned positions from group rows
#             path_to_pos = {}
#             for row in group_rows:
#                 aud_name = row.get("vgg_file", "").strip()
#                 aud_path = self._resolve_audio_path(aud_name)
#                 if aud_path is not None and aud_path not in path_to_pos:
#                     path_to_pos[aud_path] = float(row.get("audio_pos", 0.5))
#             audio_pos = [path_to_pos[p] for p in audio_paths]

#             if img_path and len(gt_paths) > 0 and len(audio_paths) > 0:
#                 self.samples.append({
#                     "img_path": img_path,
#                     "audio_paths": audio_paths,
#                     "audio_pos": audio_pos,
#                     "gt_paths": gt_paths,
#                     "labels": labels,
#                     "img_id": img_name,
#                     "gt_ids": gt_ids,
#                     "aud_names": aud_names,
#                 })

#     # ---------------------------
#     # Audio: CAVP-style construction
#     # ---------------------------
#     def __len__(self) -> int:
#         return len(self.samples)

#     def _crop_audio_center(self, audio_waveform: torch.Tensor, sr: int = 16000) -> torch.Tensor:
#         # CAVP crop_audio: center crop/pad to audio_len seconds
#         if audio_waveform.ndim == 1:
#             audio_waveform = audio_waveform.unsqueeze(0)
#         mid_ = audio_waveform.shape[1] // 2
#         sample_len = int(self.audio_len * sr)
#         st = mid_ - sample_len // 2
#         et = st + sample_len
#         audio_waveform = audio_waveform[:, st:et]
#         if audio_waveform.shape[1] != sample_len:
#             r_num = sample_len // max(audio_waveform.shape[1], 1) + 1
#             audio_waveform = audio_waveform.repeat(1, r_num)[:, :sample_len]
#         return audio_waveform

#     def _add_position_info(self, wave_: torch.Tensor, pos: float) -> torch.Tensor:
#         # CAVP: mono wave [1, T] -> stereo [2, T] using audio_pos
#         if wave_.ndim == 1:
#             wave_ = wave_.unsqueeze(0)
#         if wave_.shape[0] > 1:
#             # Use mean mono before adding stereo position, matching CAVP semantics
#             wave_ = wave_.mean(dim=0, keepdim=True)
#         L = wave_ * (1.0 - pos)
#         R = wave_ * pos
#         stereo_ = torch.cat([L, R], dim=0)
#         return stereo_

#     def get_audio(self, item: int) -> torch.Tensor:
#         sample = self.samples[item]
#         audio_paths: List[str] = sample["audio_paths"]
#         pos_list: List[float] = sample["audio_pos"]

#         wave_list = []
#         for p, pos in zip(audio_paths, pos_list):
#             wav, rate = torchaudio.load(p)
#             wav = torchaudio.transforms.Resample(rate, self.SAMPLE_RATE)(wav)
#             wav = self._crop_audio_center(wav, sr=self.SAMPLE_RATE)
#             wav = self._add_position_info(wav, pos)
#             wave_list.append(wav)

#         mixed = torch.stack(wave_list, dim=0).sum(dim=0)  # [2, T]

#         if self.audio_output_mode == "stereo":
#             return mixed
#         if self.audio_output_mode == "concat":
#             return torch.cat([mixed[0], mixed[1]], dim=0)
#         if self.audio_output_mode == "mono_mean":
#             return mixed.mean(dim=0)

#         raise ValueError(f"Unknown audio_output_mode: {self.audio_output_mode}")

#     # ---------------------------
#     # Image / GT
#     # ---------------------------
#     def get_image(self, item: int) -> Image.Image:
#         img_path: str = self.samples[item]["img_path"]
#         return Image.open(img_path).convert("RGB")

#     def get_gt(self, item: int) -> Optional[torch.Tensor]:
#         gt_paths: List[str] = self.samples[item]["gt_paths"]
#         gt_paths = [p for p in gt_paths if os.path.isfile(p)]
#         if len(gt_paths) == 0:
#             return None

#         # Preferred case: a true sample-level mask exists (CAVP VPO-MS behavior).
#         if len(gt_paths) == 1:
#             gt = self.gt_transform(Image.open(gt_paths[0])).squeeze(0)
#             if self.binary_gt:
#                 return (gt > 0).float().unsqueeze(0)
#             return gt.long()

#         # Fallback for local layouts that only provide per-instance masks.
#         # For binary GT, union all instance masks so every sounding object is kept.
#         if not self.binary_gt:
#             raise ValueError(
#                 "Multiple instance masks found but binary_gt=False. "
#                 "Need a sample-level multiclass mask to preserve class IDs."
#             )

#         union_mask: Optional[torch.Tensor] = None
#         for p in gt_paths:
#             curr = self.gt_transform(Image.open(p)).squeeze(0)
#             curr = (curr > 0)
#             union_mask = curr if union_mask is None else (union_mask | curr)

#         return union_mask.float().unsqueeze(0)

#     def __getitem__(self, item: int) -> Dict[str, Union[torch.Tensor, str, List[str], int]]:
#         audio = self.get_audio(item)
#         image = self.image_transform(self.get_image(item))
#         gt = self.get_gt(item)
#         sample = self.samples[item]

#         #print(len(sample["audio_paths"]), "sources for sample", sample["img_id"])

#         out: Dict[str, Union[torch.Tensor, str, List[str], int]] = {
#             "images": image,
#             "audios": audio,
#             "labels": "|".join(sample["labels"]),
#             "ids": sample["img_id"],
#             "gtid": "|".join(sample["gt_ids"]),
#             "aud_name": "|".join(sample["aud_names"]),
#             "source_count": len(sample["audio_paths"]),
#         }
#         if gt is not None:
#             out["gts"] = gt
#         return out






################ VPO-MS (CVAP에서 불러오는 방식 차용) ################
# class VPODataset(Dataset):
#     """
#     CAVP-style VPO dataset wrapper with a drop-in ACL-SSL-like interface.

#     What is matched to CAVP:
#     - Multi-source samples are grouped by img_Id.
#     - Audio is created source-by-source, then mixed with waveform addition.
#     - Stereo position information (audio_pos) is injected before mixing.
#     - Audio is center-cropped/padded to `audio_len` seconds per source, as in CAVP.
#     - GT for VPO-MS/VPO-MSMI is taken as a *sample-level mask* (one mask per image),
#       instead of runtime union over instance masks.

#     What is kept for compatibility:
#     - __getitem__ returns a dict with keys:
#       images, audios, gts, labels, ids, gtid, aud_name, source_count
#     - You can choose how the CAVP-style stereo audio is returned:
#       * "stereo"   -> Tensor [2, T]   (closest to CAVP)
#       * "concat"   -> Tensor [2*T]    (keeps 1-D style while preserving stereo creation)
#       * "mono_mean"-> Tensor [T]      (downmix after CAVP-style construction)

#     Notes:
#     - If your evaluation code expects binary GT, keep `binary_gt=True`.
#       The *file selection* is still CAVP-style (sample-level mask), but the
#       returned tensor is binarized for compatibility.
#     - If your metadata does not contain audio_pos, a default of 0.5 is used.
#     """

#     def __init__(
#         self,
#         data_path: str,
#         split: str,
#         is_train: bool = True,
#         input_resolution: int = 224,
#         audio_root: Optional[str] = None,
#         audio_len: float = 0.96,
#         audio_output_mode: str = "stereo",   # "stereo" | "concat" | "mono_mean"
#         binary_gt: bool = True,
#         use_sample_level_mask: bool = True,
#     ) -> None:
#         super().__init__()

#         self.SAMPLE_RATE = 16000
#         self.split = split
#         self.csv_dir = Path("VPO/metadata") / f"{split}.csv"
#         self.setting = "VPO-" + split.split("_")[1].upper()  # e.g. VPO-SS, VPO-MS, VPO-MSMI
#         self.data_path = data_path
#         self.audio_root = audio_root or "/data3/local_datasets/ACL_Datasets/VGGSound/audios"
#         self.audio_len = float(audio_len)
#         self.audio_output_mode = audio_output_mode
#         self.binary_gt = binary_gt
#         self.use_sample_level_mask = use_sample_level_mask

#         self.samples: List[Dict[str, Any]] = []

#         self._build_samples()
#         self._build_transforms(is_train=is_train, input_resolution=input_resolution)

#     # ---------------------------
#     # Utilities
#     # ---------------------------
#     @staticmethod
#     def _digits_only(value: Union[str, int]) -> str:
#         return re.sub(r"\D", "", str(value))

#     def _build_transforms(self, is_train: bool, input_resolution: int) -> None:
#         if is_train:
#             self.image_transform = vt.Compose([
#                 vt.Resize((int(input_resolution * 1.1), int(input_resolution * 1.1)), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#                 vt.Normalize((0.48145466, 0.4578275, 0.40821073),
#                              (0.26862954, 0.26130258, 0.27577711)),
#                 vt.RandomCrop((input_resolution, input_resolution)),
#                 vt.RandomHorizontalFlip(),
#             ])
#         else:
#             self.image_transform = vt.Compose([
#                 vt.Resize((input_resolution, input_resolution), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#                 vt.Normalize((0.48145466, 0.4578275, 0.40821073),
#                              (0.26862954, 0.26130258, 0.27577711)),
#             ])

#         self.gt_transform = vt.Compose([
#             vt.Resize((224, 224), vt.InterpolationMode.NEAREST),
#             vt.PILToTensor(),  # preserves class IDs
#         ])

#     def _resolve_image_path(self, cate: str, img_name: str) -> Optional[str]:
#         candidates = []
#         if self.setting == "VPO-SS":
#             candidates.extend([
#                 os.path.join(self.data_path, self.setting, "data", cate, f"{img_name}.jpg"),
#                 os.path.join(self.data_path, self.setting, "data", f"{img_name}.jpg"),
#             ])
#         else:
#             candidates.extend([
#                 os.path.join(self.data_path, self.setting, "data", f"{img_name}.jpg"),
#                 os.path.join(self.data_path, self.setting, "data", cate, f"{img_name}.jpg"),
#             ])
#         for p in candidates:
#             if os.path.isfile(p):
#                 return p
#         return None

#     def _resolve_audio_path(self, aud_name: str) -> Optional[str]:
#         # CAVP uses args.vgg_data_path / "audios" / f"{x}.wav"
#         candidates = [
#             os.path.join(self.audio_root, f"{aud_name}.wav"),
#             os.path.join(self.audio_root, "audios", f"{aud_name}.wav"),
#         ]
#         for p in candidates:
#             if os.path.isfile(p):
#                 return p
#         return None

#     def _resolve_mask_candidates(self, cate: str, img_name: str, ann_digits: str) -> List[str]:
#         ann_name_with_img = f"{img_name}_{ann_digits}"
#         candidates = []

#         # Current code style / local structure
#         if self.setting == "VPO-SS":
#             candidates.extend([
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_name_with_img}.png"),
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_digits}.png"),
#             ])
#         else:
#             candidates.extend([
#                 os.path.join(self.data_path, "VPO-SS", "mask", cate, f"{ann_name_with_img}.png"),
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_name_with_img}.png"),
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_digits}.png"),
#             ])

#         # Dedup preserve order
#         out = []
#         seen = set()
#         for p in candidates:
#             if p not in seen and os.path.isfile(p):
#                 out.append(p)
#                 seen.add(p)
#         return out

#     # ---------------------------
#     # CAVP-style sample building
#     # ---------------------------
#     def _build_samples(self) -> None:
#         rows: List[Dict[str, str]] = []
#         with self.csv_dir.open("r", newline="", encoding="utf-8") as f:
#             for row in csv.DictReader(f):
#                 if row.get("split", "").strip() == "train":
#                     continue
#                 rows.append(row)

#         # Single-source: row-wise, similar to current code
#         if self.setting == "VPO-SS":
#             for row in rows:
#                 cate = row.get("cateName", "").strip()
#                 img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
#                 aud_name = row.get("vgg_file", "").strip()
#                 ann_digits = f"{int(self._digits_only(row.get('ann_Ids', '0'))):012d}"
#                 audio_pos = float(row.get("audio_pos", 0.5))

#                 img_path = self._resolve_image_path(cate, img_name)
#                 aud_path = self._resolve_audio_path(aud_name)
#                 mask_candidates = self._resolve_mask_candidates(cate, img_name, ann_digits)

#                 if img_path and aud_path and len(mask_candidates) > 0:
#                     self.samples.append({
#                         "img_path": img_path,
#                         "audio_paths": [aud_path],
#                         "audio_pos": [audio_pos],
#                         "gt_path": mask_candidates[0],
#                         "labels": [cate],
#                         "img_id": img_name,
#                         "gt_ids": [ann_digits],
#                         "aud_names": [aud_name],
#                     })
#             return

#         # Multi-source: CAVP-style grouping by img_Id
#         grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
#         for row in rows:
#             img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
#             grouped[img_name].append(row)

#         for img_name, group_rows in grouped.items():
#             labels: List[str] = []
#             audio_paths: List[str] = []
#             audio_pos: List[float] = []
#             gt_ids: List[str] = []
#             aud_names: List[str] = []
#             img_path: Optional[str] = None
#             mask_path: Optional[str] = None

#             for row in group_rows:
#                 cate = row.get("cateName", "").strip()
#                 aud_name = row.get("vgg_file", "").strip()
#                 ann_digits = f"{int(self._digits_only(row.get('ann_Ids', '0'))):012d}"
#                 pos = float(row.get("audio_pos", 0.5))

#                 if img_path is None:
#                     img_path = self._resolve_image_path(cate, img_name)

#                 aud_path = self._resolve_audio_path(aud_name)
#                 mask_candidates = self._resolve_mask_candidates(cate, img_name, ann_digits)

#                 if aud_path is not None:
#                     audio_paths.append(aud_path)
#                     audio_pos.append(pos)
#                     aud_names.append(aud_name)
#                     labels.append(cate)
#                     gt_ids.append(ann_digits)

#                 # CAVP visual side uses one sample-level mask per img_Id.
#                 # We emulate that by taking the first valid mask we can find
#                 # for the grouped image.
#                 if mask_path is None and len(mask_candidates) > 0:
#                     mask_path = mask_candidates[0]

#             # Deduplicate preserve order
#             audio_paths = list(dict.fromkeys(audio_paths))
#             aud_names = list(dict.fromkeys(aud_names))
#             labels = list(dict.fromkeys(labels))
#             gt_ids = list(dict.fromkeys(gt_ids))

#             # Keep audio_pos aligned with first occurrence of each unique audio path
#             unique_audio_pos = []
#             seen_audio = set()
#             for p, pos in zip(audio_paths if False else [None], []):
#                 pass
#             # recompute aligned positions from group rows
#             path_to_pos = {}
#             for row in group_rows:
#                 aud_name = row.get("vgg_file", "").strip()
#                 aud_path = self._resolve_audio_path(aud_name)
#                 if aud_path is not None and aud_path not in path_to_pos:
#                     path_to_pos[aud_path] = float(row.get("audio_pos", 0.5))
#             audio_pos = [path_to_pos[p] for p in audio_paths]

#             if img_path and mask_path and len(audio_paths) > 0:
#                 self.samples.append({
#                     "img_path": img_path,
#                     "audio_paths": audio_paths,
#                     "audio_pos": audio_pos,
#                     "gt_path": mask_path,
#                     "labels": labels,
#                     "img_id": img_name,
#                     "gt_ids": gt_ids,
#                     "aud_names": aud_names,
#                 })

#     # ---------------------------
#     # Audio: CAVP-style construction
#     # ---------------------------
#     def __len__(self) -> int:
#         return len(self.samples)

#     def _crop_audio_center(self, audio_waveform: torch.Tensor, sr: int = 16000) -> torch.Tensor:
#         # CAVP crop_audio: center crop/pad to audio_len seconds
#         if audio_waveform.ndim == 1:
#             audio_waveform = audio_waveform.unsqueeze(0)
#         mid_ = audio_waveform.shape[1] // 2
#         sample_len = int(self.audio_len * sr)
#         st = mid_ - sample_len // 2
#         et = st + sample_len
#         audio_waveform = audio_waveform[:, st:et]
#         if audio_waveform.shape[1] != sample_len:
#             r_num = sample_len // max(audio_waveform.shape[1], 1) + 1
#             audio_waveform = audio_waveform.repeat(1, r_num)[:, :sample_len]
#         return audio_waveform

#     def _add_position_info(self, wave_: torch.Tensor, pos: float) -> torch.Tensor:
#         # CAVP: mono wave [1, T] -> stereo [2, T] using audio_pos
#         if wave_.ndim == 1:
#             wave_ = wave_.unsqueeze(0)
#         if wave_.shape[0] > 1:
#             # Use mean mono before adding stereo position, matching CAVP semantics
#             wave_ = wave_.mean(dim=0, keepdim=True)
#         L = wave_ * (1.0 - pos)
#         R = wave_ * pos
#         stereo_ = torch.cat([L, R], dim=0)
#         return stereo_

#     def get_audio(self, item: int) -> torch.Tensor:
#         sample = self.samples[item]
#         audio_paths: List[str] = sample["audio_paths"]
#         pos_list: List[float] = sample["audio_pos"]

#         wave_list = []
#         for p, pos in zip(audio_paths, pos_list):
#             wav, rate = torchaudio.load(p)
#             wav = torchaudio.transforms.Resample(rate, self.SAMPLE_RATE)(wav)
#             wav = self._crop_audio_center(wav, sr=self.SAMPLE_RATE)
#             wav = self._add_position_info(wav, pos)
#             wave_list.append(wav)

#         mixed = torch.stack(wave_list, dim=0).sum(dim=0)  # [2, T]

#         if self.audio_output_mode == "stereo":
#             return mixed
#         if self.audio_output_mode == "concat":
#             return torch.cat([mixed[0], mixed[1]], dim=0)
#         if self.audio_output_mode == "mono_mean":
#             return mixed.mean(dim=0)

#         raise ValueError(f"Unknown audio_output_mode: {self.audio_output_mode}")

#     # ---------------------------
#     # Image / GT
#     # ---------------------------
#     def get_image(self, item: int) -> Image.Image:
#         img_path: str = self.samples[item]["img_path"]
#         return Image.open(img_path).convert("RGB")

#     def get_gt(self, item: int) -> Optional[torch.Tensor]:
#         gt_path: str = self.samples[item]["gt_path"]
#         if not os.path.isfile(gt_path):
#             return None

#         # CAVP visual side reads one sample-level label image.
#         gt = self.gt_transform(Image.open(gt_path)).squeeze(0)  # [H, W], integer-like
#         if self.binary_gt:
#             gt = (gt > 0).float().unsqueeze(0)  # [1, H, W] for binary SSL eval compatibility
#         else:
#             gt = gt.long()
#         return gt

#     def __getitem__(self, item: int) -> Dict[str, Union[torch.Tensor, str, List[str], int]]:
#         audio = self.get_audio(item)
#         image = self.image_transform(self.get_image(item))
#         gt = self.get_gt(item)
#         sample = self.samples[item]

#         out: Dict[str, Union[torch.Tensor, str, List[str], int]] = {
#             "images": image,
#             "audios": audio,
#             "labels": "|".join(sample["labels"]),
#             "ids": sample["img_id"],
#             "gtid": "|".join(sample["gt_ids"]),
#             "aud_name": "|".join(sample["aud_names"]),
#             "source_count": len(sample["audio_paths"]),
#         }
#         if gt is not None:
#             out["gts"] = gt
#         return out




############ VPO-MS (오디오 addition & gt merging) ###########
# class VPODataset(Dataset):
#     """
#     Drop-in replacement for the original VPODataset with proper multi-source
#     grouping/mixing for VPO-MS / VPO-MSMI.

#     Key differences from the original implementation:
#     1) VPO-SS is still loaded row-by-row (single-source).
#     2) VPO-MS / VPO-MSMI are loaded sample-by-sample by grouping rows that
#        belong to the same image, then mixing the corresponding source audios
#        with waveform addition.
#     3) Multiple instance masks are merged into a single binary union mask by
#        default (appropriate for binary sounding-object localization).

#     Assumptions:
#     - The CSV contains one row per sounding object.
#     - For VPO-MS/VPO-MSMI, multiple rows can share the same image ID.
#     - Each row's `vgg_file` points to a source audio clip, not to an already
#       pre-mixed multi-source wav.

#     If your metadata instead points to pre-mixed audio files, set
#     `group_multi_source=False` to recover the old row-wise loading behavior.
#     """

#     def __init__(
#         self,
#         data_path: str,
#         split: str,
#         is_train: bool = True,
#         set_length: int = 10,
#         input_resolution: int = 224,
#         audio_root: Optional[str] = None,
#         group_multi_source: Optional[bool] = None,
#         stereo_mode: str = "mean",
#         merge_masks: bool = True,
#     ) -> None:
#         super().__init__()

#         self.SAMPLE_RATE = 16000
#         self.split = split
#         self.set_length = set_length
#         self.csv_dir = Path("VPO/metadata") / f"{split}.csv"
#         self.setting = "VPO-" + split.split("_")[1].upper()  # e.g. VPO-SS, VPO-MS, VPO-MSMI
#         self.data_path = data_path
#         self.stereo_mode = stereo_mode
#         self.merge_masks = merge_masks

#         # Default audio root kept compatible with the user's current code.
#         self.audio_root = audio_root or "/data3/local_datasets/ACL_Datasets/VGGSound/vggss_audio_1channel"

#         # By default, group and mix only for multi-source settings.
#         if group_multi_source is None:
#             group_multi_source = self.setting in {"VPO-MS", "VPO-MSMI"}
#         self.group_multi_source = group_multi_source

#         self.samples: List[Dict[str, Union[str, List[str]]]] = []

#         self._build_samples()
#         self._build_transforms(is_train=is_train, input_resolution=input_resolution)

#     def _build_transforms(self, is_train: bool, input_resolution: int) -> None:
#         if is_train:
#             self.image_transform = vt.Compose([
#                 vt.Resize((int(input_resolution * 1.1), int(input_resolution * 1.1)), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#                 vt.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
#                 vt.RandomCrop((input_resolution, input_resolution)),
#                 vt.RandomHorizontalFlip(),
#             ])
#         else:
#             self.image_transform = vt.Compose([
#                 vt.Resize((input_resolution, input_resolution), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#                 vt.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
#             ])

#         self.gt_transform = vt.Compose([
#             vt.Resize((224, 224), vt.InterpolationMode.BICUBIC),
#             vt.ToTensor(),
#         ])

#     @staticmethod
#     def _digits_only(value: Union[str, int]) -> str:
#         return re.sub(r"\D", "", str(value))

#     def _resolve_image_path(self, cate: str, img_name: str) -> Optional[str]:
#         candidates = []
#         if self.setting == "VPO-SS":
#             candidates.extend([
#                 os.path.join(self.data_path, self.setting, "data", cate, f"{img_name}.jpg"),
#                 os.path.join(self.data_path, self.setting, "data", f"{img_name}.jpg"),
#             ])
#         else:
#             candidates.extend([
#                 os.path.join(self.data_path, self.setting, "data", f"{img_name}.jpg"),
#                 os.path.join(self.data_path, self.setting, "data", cate, f"{img_name}.jpg"),
#             ])

#         for p in candidates:
#             if os.path.isfile(p):
#                 return p
#         return None

#     def _resolve_audio_path(self, aud_name: str) -> Optional[str]:
#         p = os.path.join(self.audio_root, f"{aud_name}.wav")
#         return p if os.path.isfile(p) else None

#     def _resolve_gt_path(self, cate: str, img_name: str, ann_digits: str) -> Optional[str]:
#         ann_name_with_img = f"{img_name}_{ann_digits}"
#         candidates = []

#         if self.setting == "VPO-SS":
#             candidates.extend([
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_name_with_img}.png"),
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_digits}.png"),
#             ])
#         else:
#             # Keep the same fallback order as the user's code, but allow both styles.
#             candidates.extend([
#                 os.path.join(self.data_path, "VPO-SS", "mask", cate, f"{ann_name_with_img}.png"),
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_name_with_img}.png"),
#                 os.path.join(self.data_path, self.setting, "mask", cate, f"{ann_digits}.png"),
#             ])

#         for p in candidates:
#             if os.path.isfile(p):
#                 return p
#         return None

#     def _build_samples(self) -> None:
#         rows: List[Dict[str, str]] = []
#         with self.csv_dir.open("r", newline="", encoding="utf-8") as f:
#             for row in csv.DictReader(f):
#                 # Preserve original behavior: skip rows explicitly marked as train.
#                 if row.get("split", "").strip() == "train":
#                     continue
#                 rows.append(row)

#         if not self.group_multi_source:
#             for row in rows:
#                 cate = row.get("cateName", "").strip()
#                 img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
#                 aud_name = row.get("vgg_file", "").strip()
#                 ann_digits = f"{int(self._digits_only(row.get('ann_Ids', '0'))):012d}"

#                 img_path = self._resolve_image_path(cate, img_name)
#                 aud_path = self._resolve_audio_path(aud_name)
#                 gt_path = self._resolve_gt_path(cate, img_name, ann_digits)
                
#                 if img_path and aud_path and gt_path:
#                     self.samples.append({
#                         "img_path": img_path,
#                         "audio_paths": [aud_path],
#                         "gt_paths": [gt_path],
#                         "labels": [cate],
#                         "img_id": img_name,
#                         "gt_ids": [ann_digits],
#                         "aud_names": [aud_name],
#                     })
#             return

#         # Multi-source: group rows by image id.
#         grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
#         for row in rows:
#             img_name = f"{int(self._digits_only(row.get('img_Id', '0'))):012d}"
#             grouped[img_name].append(row)
#             #print(f"Grouping row with img_Id {img_name}: {row}")

#         for img_name, group_rows in grouped.items():
#             labels: List[str] = []
#             audio_paths: List[str] = []
#             gt_paths: List[str] = []
#             gt_ids: List[str] = []
#             aud_names: List[str] = []
#             img_path: Optional[str] = None

#             for row in group_rows:
#                 cate = row.get("cateName", "").strip()
#                 aud_name = row.get("vgg_file", "").strip()
#                 ann_digits = f"{int(self._digits_only(row.get('ann_Ids', '0'))):012d}"

#                 if img_path is None:
#                     img_path = self._resolve_image_path(cate, img_name)

#                 aud_path = self._resolve_audio_path(aud_name)
#                 gt_path = self._resolve_gt_path(cate, img_name, ann_digits)


#                 if aud_path is not None:
#                     audio_paths.append(aud_path)
#                     aud_names.append(aud_name)
#                 if gt_path is not None:
#                     gt_paths.append(gt_path)
#                     gt_ids.append(ann_digits)
#                     labels.append(cate)

#             # Deduplicate while preserving order.
#             audio_paths = list(dict.fromkeys(audio_paths))
#             gt_paths = list(dict.fromkeys(gt_paths))
#             labels = list(dict.fromkeys(labels))
#             aud_names = list(dict.fromkeys(aud_names))
#             gt_ids = list(dict.fromkeys(gt_ids))
#             # print(audio_paths, gt_paths, labels, aud_names, gt_ids)
#             # audio_paths, labels

#             if img_path and audio_paths and gt_paths:
#                 self.samples.append({
#                     "img_path": img_path,
#                     "audio_paths": audio_paths,
#                     "gt_paths": gt_paths,
#                     "labels": labels,
#                     "img_id": img_name,
#                     "gt_ids": gt_ids,
#                     "aud_names": aud_names,
#                 })

#     def __len__(self) -> int:
#         return len(self.samples)

#     def _fix_length(self, wav: torch.Tensor) -> torch.Tensor:
#         target_len = self.SAMPLE_RATE * self.set_length
#         if wav.shape[0] > target_len:
#             wav = wav[:target_len]
#         elif wav.shape[0] < target_len:
#             wav = torch.cat([wav, torch.zeros(target_len - wav.shape[0])], dim=0)
#         return wav

#     def _prepare_waveform(self, wav: torch.Tensor) -> torch.Tensor:
#         """
#         Convert [C, T] or [T] audio into a single 1-D waveform.

#         stereo_mode:
#             - 'mean': downmix by averaging channels
#             - 'left': keep left channel only
#             - 'concat': concatenate channels in time (useful for AVSBench-style stereo->10s conversion)
#         """
#         if wav.ndim == 1:
#             return self._fix_length(wav)

#         if wav.ndim != 2:
#             raise ValueError(f"Expected waveform with shape [T] or [C, T], got {tuple(wav.shape)}")

#         if wav.shape[0] == 1:
#             return self._fix_length(wav.squeeze(0))

#         if self.stereo_mode == "mean":
#             mono = wav.mean(dim=0)
#             return self._fix_length(mono)
#         if self.stereo_mode == "left":
#             return self._fix_length(wav[0])
#         if self.stereo_mode == "concat":
#             concat = torch.cat([wav[c] for c in range(wav.shape[0])], dim=0)
#             return self._fix_length(concat)

#         raise ValueError(f"Unknown stereo_mode: {self.stereo_mode}")

#     def get_audio(self, item: int) -> torch.Tensor:
#         sample = self.samples[item]
#         audio_paths: List[str] = sample["audio_paths"]  # type: ignore[assignment]

#         waveforms = []
#         for p in audio_paths:
#             wav, _ = torchaudio.load(p)
#             wav = self._prepare_waveform(wav)
#             waveforms.append(wav)

#         if len(waveforms) == 1:
#             return waveforms[0]

#         # Multi-source: waveform addition.
#         mixed = torch.stack(waveforms, dim=0).sum(dim=0)

#         # Peak normalize only if needed to avoid clipping.
#         peak = mixed.abs().max().item()
#         if peak > 1.0:
#             mixed = mixed / peak
#         return mixed

#     def get_image(self, item: int) -> Image.Image:
#         img_path: str = self.samples[item]["img_path"]  # type: ignore[assignment]
#         return Image.open(img_path).convert("RGB")

#     def _load_mask(self, path: str) -> torch.Tensor:
#         mask = self.gt_transform(Image.open(path)).float()
#         denom = (mask.max() - mask.min()).clamp_min(1e-8)
#         mask = (mask - mask.min()) / denom
#         return mask

#     def get_gt(self, item: int) -> Optional[torch.Tensor]:
#         gt_paths: List[str] = self.samples[item]["gt_paths"]  # type: ignore[assignment]
#         if len(gt_paths) == 0:
#             return None

#         masks = [self._load_mask(p) for p in gt_paths]
#         if not self.merge_masks or len(masks) == 1:
#             return masks[0]

#         # Binary union mask for multi-source sounding-object localization.
#         merged = torch.stack(masks, dim=0).max(dim=0).values
#         return merged

#     def __getitem__(self, item: int) -> Dict[str, Union[torch.Tensor, str, List[str], int]]:
#         audio = self.get_audio(item)
#         image = self.image_transform(self.get_image(item))
#         gt = self.get_gt(item)
#         sample = self.samples[item]

#         out: Dict[str, Union[torch.Tensor, str, List[str], int]] = {
#             "images": image,
#             "audios": audio,
#             "labels": sample["labels"],
#             "ids": sample["img_id"],
#             "gtid": sample["gt_ids"],
#             "aud_name": sample["aud_names"],
#             "source_count": len(sample["audio_paths"]),
#         }
#         if gt is not None:
#             out["gts"] = gt
#         return out







############# 잘못된 원본 (논문은 이 코드 사용) #############
# class VPODataset(Dataset):
#     def __init__(self, data_path: str, split: str, is_train: bool = True, set_length: int = 10,
#                  input_resolution: int = 224) -> None:
#         """
#         Initialize AVSBench Dataset.

#         Args:
#             data_path (str): Path to the dataset.
#             split (str): Dataset split (Use csv file name in metadata directory).
#             is_train (bool, optional): Whether it's a training set. Default is True.
#             set_length (int, optional): Duration of input audio. Default is 10.
#             input_resolution (int, optional): Resolution of input images. Default is 224.
#         """
#         super(VPODataset, self).__init__()

#         self.SAMPLE_RATE = 16000
#         self.split = split
#         self.set_length = set_length
#         self.csv_dir = 'VPO/metadata/' + split + '.csv' # ex: "vpo_ss_data_stereo.csv"
#         self.setting = 'VPO' + '-' + (split.split('_')[1]).upper() # ex: VPO-SS

#         if self.setting == 'VPO-SS':
#             self.image_path = os.path.join(data_path, self.setting, 'data')
#             self.gt_path = os.path.join(data_path, self.setting, 'mask')
#         else:
#             self.image_path = os.path.join(data_path, self.setting, 'data')
#             self.gt_path = os.path.join(data_path, 'VPO-SS', 'mask')
            
#         self.audio_files = []
#         self.image_files = []
#         self.gt_files = []
#         self.label_dict = []
#         self.ids = []
#         self.gtid = []
#         self.aud_names = []

#         '''Audio, Image files'''
#         with Path(self.csv_dir).open("r", newline="", encoding="utf-8") as f:
#             for row in csv.DictReader(f):
#                 if row.get("split").strip() == 'train':
#                     continue
#                 cate = row.get("cateName").strip()
#                 img_name = "{:012d}".format(int(re.sub(r"\D", "", str(row.get('img_Id')))))
#                 aud_name = row.get("vgg_file").strip()
#                 ann_name = f"{img_name}" + "_" + "{:012d}".format(int(re.sub(r"\D", "", str(row.get('ann_Ids'))))) 

#                 if self.setting == 'VPO-SS':                    
#                     img_path = str(os.path.join(data_path, self.setting, 'data', cate, f'{img_name}.jpg'))
#                     aud_path = str(os.path.join('/local_datasets/ACL_Datas/ACL_Datasets/VGGSound/vggss_audio_1channel', f'{aud_name}.wav'))
#                     gt_path = str(os.path.join(data_path, self.setting, 'mask', cate, f'{ann_name}.png'))
#                 else:
#                     img_path = str(os.path.join(data_path, self.setting, 'data', f'{img_name}.jpg'))
#                     aud_path = str(os.path.join('/local_datasets/ACL_Datas/ACL_Datasets/VGGSound/vggss_audio_1channel', f'{aud_name}.wav'))
#                     #gt_path = str(os.path.join(data_path, self.setting, 'mask', f'{ann_name}.png'))
#                     gt_path = str(os.path.join(data_path, 'VPO-SS', 'mask', cate, f'{ann_name}.png'))
#                     if not os.path.isfile(gt_path):
#                         ann_name = "{:012d}".format(int(re.sub(r"\D", "", str(row.get('ann_Ids')))))
#                         gt_path = str(os.path.join(data_path, self.setting, 'mask', cate, f'{ann_name}.png'))
                    
#                 noting = []
#                 if os.path.isfile(img_path) and os.path.isfile(aud_path) and os.path.isfile(gt_path):
#                     self.image_files.append(img_path)
#                     self.audio_files.append(aud_path)
#                     self.gt_files.append(gt_path)
#                     self.label_dict.append(cate)
#                     self.ids.append(img_name)
#                     self.gtid.append(ann_name)
#                     self.aud_names.append(aud_name)
#                 else:
#                     #print(aud_name) #, os.path.isfile(gt_path))
#                     noting.append(aud_name)
#                     #print(aud_name)
#                     pass

#         ''' Transform '''
#         if is_train:
#             self.image_transform = vt.Compose([
#                 vt.Resize((int(input_resolution * 1.1), int(input_resolution * 1.1)), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#                 vt.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),  # CLIP
#                 vt.RandomCrop((input_resolution, input_resolution)),
#                 vt.RandomHorizontalFlip(),
#             ])
#         else:
#             self.image_transform = vt.Compose([
#                 vt.Resize((input_resolution, input_resolution), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#                 vt.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),  # CLIP
#             ])
        
#         self.gt_transform = vt.Compose([
#                 vt.Resize((224, 224), vt.InterpolationMode.BICUBIC),
#                 vt.ToTensor(),
#             ])

#     def __len__(self):
#         """
#         Return the number of items in the dataset.
#         """
#         return len(self.image_files)

#     def get_audio(self, item: int) -> torch.Tensor:
#         """
#         Get audio data for a given item.

#         Args:
#             item (int): Index of the item.

#         Returns:
#             torch.Tensor: Audio data.
#         """
#         audio_file, _ = torchaudio.load(self.audio_files[item])
#         audio_file = audio_file.squeeze(0)

#         # slicing or padding based on set_length
#         # slicing
#         if audio_file.shape[0] > (self.SAMPLE_RATE * self.set_length):
#             audio_file = audio_file[:self.SAMPLE_RATE * self.set_length]
#         # zero padding
#         if audio_file.shape[0] < (self.SAMPLE_RATE * self.set_length):
#             pad_len = (self.SAMPLE_RATE * self.set_length) - audio_file.shape[0]
#             pad_val = torch.zeros(pad_len)
#             audio_file = torch.cat((audio_file, pad_val), dim=0)

#         return audio_file

#     def get_image(self, item: int) -> Image.Image:
#         """
#         Get image data for a given item.

#         Args:
#             item (int): Index of the item.

#         Returns:
#             Image.Image: Image data.
#         """
#         image_file = Image.open(self.image_files[item]).convert("RGB") 
#         return image_file

#     def get_gt(self, item: int) -> Optional[torch.Tensor]:
#         """
#         Get ground truth data for a given item.

#         Args:
#             item (int): Index of the item.

#         Returns:
#             Optional[torch.Tensor]: Ground truth data.
#         """
#         # Ground truth
#         if self.gt_files is None:
#             return None
#         else:
#             #gt = self.gt_transform(
#             #    Image.open(self.gt_files[item]).convert('1')).float()
#             gt = self.gt_transform(Image.open(self.gt_files[item])).float()
#             gt = (gt - gt.min()) / (gt.max() - gt.min()).float()
#             #gt = (gt > 0.1).float()
#             #print(gt.max(), gt.min())
#             return gt

#     def __getitem__(self, item: int) -> Dict[str, Union[torch.Tensor, torch.Tensor, Optional[torch.Tensor], str, str]]:
#         """
#         Get item from the dataset.

#         Args:
#             item (int): Index of the item.

#         Returns:
#             Dict[str, Union[torch.Tensor, torch.Tensor, Optinal[torch.Tensor], str, str]]: Data example
#         """

#         ''' Load data '''
#         audio_file = self.get_audio(item)
#         image_file = self.get_image(item)
#         label = self.label_dict[item]
#         gtid = self.gtid[item]
#         gts = self.get_gt(item)
#         id = self.ids[item]
#         aud_name = self.aud_names[item]

#         ''' Transform '''
#         audio = audio_file
#         image = self.image_transform(image_file)

#         out = {'images': image, 'audios': audio, 'gts': gts, 'labels': label, 'ids': id, 'gtid': gtid, 'aud_name':aud_name}
#         out = {key: value for key, value in out.items() if value is not None}
#         return out