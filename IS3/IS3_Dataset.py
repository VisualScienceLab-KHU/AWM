import torch
from torch.utils.data import Dataset
import torchaudio
from torchvision import transforms as vt
from PIL import Image
import os
import csv
from typing import Dict, Optional, Union, List
from pathlib import Path
import re
import json
import numpy as np

def bbox2gtmap(bboxes: List[List[int]]) -> np.ndarray:
    """
    Convert bounding boxes to numpy ground truth map.

    Args:
        bboxes (List[List[int]]): List of bounding boxes.

    Returns:
        np.ndarray: Ground truth map.
    """
    gt_map = np.zeros([224, 224])
    xmin, ymin, xmax, ymax = bboxes
    xmin, ymin, xmax, ymax = int(xmin), int(ymin), int(xmax), int(ymax)
    gt_map[ymin:ymax, xmin:xmax] = 1.0
    return gt_map.astype(np.float32)


class IS3Dataset(Dataset):
    def __init__(self, data_path: str, split: str, is_train: bool = True, set_length: int = 10,
                 input_resolution: int = 224) -> None:
        """
        Initialize AVSBench Dataset.

        Args:
            data_path (str): Path to the dataset.
            split (str): Dataset split (Use csv file name in metadata directory).
            is_train (bool, optional): Whether it's a training set. Default is True.
            set_length (int, optional): Duration of input audio. Default is 10.
            input_resolution (int, optional): Resolution of input images. Default is 224.
        """
        super(IS3Dataset, self).__init__()

        self.SAMPLE_RATE = 16000
        self.split = split
        self.set_length = set_length
        self.json_dir = 'IS3/metadata/IS3_annotation.json'
        self.setting = 'IS3'

        self.image_path = f'{data_path}/images/'

        self.audio_files = []
        self.image_files = []
        self.gt_paths = []
        self.label_dict = []
        self.name = []

        '''Audio, Image files'''
        with Path(self.json_dir).open("r", encoding="utf-8") as f:
            data = json.load(f)  # <- list[dict] 형태로 로드됨
        
        for rec in data:
            img_path = os.path.join(data_path, rec.get("image")[2:])
            audio_path = os.path.join(data_path, rec.get("audio")[2:])
            #gt_box = rec.get("gt_box")
            gt_path = os.path.join(data_path, 'gt_segmentation', rec.get("image").split("/")[-1])
            cls = rec.get("class")

            self.image_files.append(img_path)
            self.audio_files.append(audio_path)
            self.gt_paths.append(gt_path)
            self.label_dict.append(cls)
            self.name.append(
                rec.get('image').split('/')[-1][:-4] # img_name
                #f"{rec.get('image').split('/')[-1][:-4]}@{rec.get('audio').split('/')[-1][:-4]}"
            )

        print("IS3 len:", len(self.image_files))
        

        ''' Transform '''
        if is_train:
            self.image_transform = vt.Compose([
                vt.Resize((int(input_resolution * 1.1), int(input_resolution * 1.1)), vt.InterpolationMode.BICUBIC),
                vt.ToTensor(),
                vt.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),  # CLIP
                vt.RandomCrop((input_resolution, input_resolution)),
                vt.RandomHorizontalFlip(),
            ])
        else:
            self.image_transform = vt.Compose([
                vt.Resize((input_resolution, input_resolution), vt.InterpolationMode.BICUBIC),
                vt.ToTensor(),
                vt.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),  # CLIP
            ])

    def __len__(self):
        """
        Return the number of items in the dataset.
        """
        return len(self.image_files)

    def get_audio(self, item: int) -> torch.Tensor:
        """
        Get audio data for a given item.

        Args:
            item (int): Index of the item.

        Returns:
            torch.Tensor: Audio data.
        """
        audio_file, _ = torchaudio.load(self.audio_files[item])
        audio_file = audio_file.squeeze(0)

        # slicing or padding based on set_length
        # slicing
        if audio_file.shape[0] > (self.SAMPLE_RATE * self.set_length):
            audio_file = audio_file[:self.SAMPLE_RATE * self.set_length]
        # zero padding
        if audio_file.shape[0] < (self.SAMPLE_RATE * self.set_length):
            pad_len = (self.SAMPLE_RATE * self.set_length) - audio_file.shape[0]
            pad_val = torch.zeros(pad_len)
            audio_file = torch.cat((audio_file, pad_val), dim=0)
        return audio_file

    def get_image(self, item: int) -> Image.Image:
        """
        Get image data for a given item.

        Args:
            item (int): Index of the item.

        Returns:
            Image.Image: Image data.
        """
        image_file = Image.open(self.image_files[item])#.convert("RGB") 
        return image_file

    def get_gt(self, item: int) -> Optional[torch.Tensor]:
        """
        Get ground truth data for a given item.

        Args:
            item (int): Index of the item.

        Returns:
            Optional[torch.Tensor]: Ground truth data.
        """
        # Ground truth
        if self.gt_paths is None:
            return None
        else:
            gt = vt.ToTensor()(Image.open(self.gt_paths[item])).float()
            return gt

    def __getitem__(self, item: int) -> Dict[str, Union[torch.Tensor, torch.Tensor, Optional[torch.Tensor], str, str]]:
        """
        Get item from the dataset.

        Args:
            item (int): Index of the item.

        Returns:
            Dict[str, Union[torch.Tensor, torch.Tensor, Optinal[torch.Tensor], str, str]]: Data example
        """

        ''' Load data '''
        audio_file = self.get_audio(item)
        image_file = self.get_image(item)
        label = self.label_dict[item]
        gts = self.get_gt(item)

        ''' Transform '''
        audio = audio_file
        image = self.image_transform(image_file)

        out = {'images': image, 'audios': audio, 'gts': gts, 'labels': label, 'name': self.name[item]}
        out = {key: value for key, value in out.items() if value is not None}
        return out