# Align What Matters: Selective Source-Oriented Audio-Visual Alignment for Sound Source Localization (IEEE TMM 2026)

Official PyTorch implementation of **Align What Matters (AWM)**.

> Wongyu Lee, YoungBin Kim, KunHo Heo, and MyeongAh Cho. \
> *IEEE Transactions on Multimedia*, 2026

[![arXiv](https://img.shields.io/badge/arXiv-2612.24416-b31b1b.svg?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.24416)
[![Paper](https://img.shields.io/badge/Paper-IEEE%20TMM-b31b1b.svg?style=flat-square&logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/document/11783166)
[![Project Page](https://img.shields.io/badge/Project-Page-2563eb.svg?style=flat-square&logo=googlechrome&logoColor=white)](https://visualsciencelab-khu.github.io/AWM_project)


## Overview

**Align What Matters (AWM)** is a self-supervised framework for localizing
sound sources in images when the paired audio contains background noise
or sounds unrelated to the visible scene. It combines **Visual-Guided
Selective Perception (VGSP)**, which uses visual cues to emphasize
scene-consistent audio features, with **Coarse-to-Fine Semantic Alignment
(CFSA)**, which progressively refines audio–visual correspondence from
the scene level to the source level during training.

![AWM framework showing visually guided audio reweighting, sound source localization, and coarse-to-fine alignment](asset/awm_overview.png)

*Figure. Overview of AWM. VGSP uses visual cues to emphasize audio features consistent with the scene. During training, CFSA progressively refines their alignment from the overall scene to the sounding region.*

## Required packages

- Python = 3.10.8
- Pytorch = 1.13.0
- transformers = 4.25.1

### Installation

```bash
$ conda install -c nvidia cudatoolkit=11.7
$ conda install -c conda-forge cudnn
$ conda install python=3.10
$ pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu117
$ pip install tensorboard
$ pip install transformers==4.25.1
$ pip install opencv-python
$ pip install tqdm
$ pip install scikit-learn
```

## Data preparation

Download the [complete dataset bundle from Google Drive](https://drive.google.com/file/d/1vQRQgyZfmHHsuz6StLGV9RcopBafyIZZ/view?usp=drive_link).
After extracting the bundle, set `DATA_ROOT` in [Test_PTModels.sh](Test_PTModels.sh) to the directory containing `VGGSound/`, `Flikcr/`, and `AVS1/`. For training, set the corresponding dataset paths in your training script.

**Important Note:** All audio samples must be converted to 16kHz, and for detailed instructions, refer to the readme in each dataset-specific directory.

- **Dataset**
    - VGG-Sound: [[Link]](https://www.robots.ox.ac.uk/~vgg/data/vggsound/)
        - VGG-SS: [[Link]](https://www.robots.ox.ac.uk/~vgg/research/lvs/)
    - Flickr: [[Link]](https://github.com/ardasnck/learning_to_localize_sound_source)
    - AVSBench: [[Link]](http://www.avlbench.opennlplab.cn/dataset/avsbench)
    - Extended VGG-SS/Flickr: [[Link]](https://github.com/stoneMo/SLAVC)

## Model preparation

Downloading pretrained model (audio backbone) in pretrain folder
- BEATs: https://github.com/microsoft/unilm/tree/master/beats
  - BEATs_iter3_plus_AS2M_finedtuned_on_AS2M_cpt2.pt


## Training

- Ensure that you check the .sh files and set the `$ export CUDA_VISIBLE_DEVICES=”**”` according to your hardware setup.
- Make sure that `—model_name` corresponds to the configuration file located at `./config/model/{-model_name}.yaml`.
- Model files (.pth) will be saved in the directory `{—save_path}/Train_record/{-model_name}_{-exp_name}/`.
- Review the configuration settings in `./config/train/{-train_config}.yaml` to ensure they match your training requirements.
- Choose one of the following methods to initiate training:

```bash
$ bash SingleGPU_Experiment.sh. # For single GPU setup
$ bash Distributed_Experiment.sh. # For multi-GPU setup (DDP)
```

## Test

- Before testing, please review the .sh file and set the `$ export CUDA_VISIBLE_DEVICES=”**”` environment variable according to your hardware configuration.
- Ensure that the `—model_name` parameter corresponds to the configuration file located at `./config/model/{-model_name}.yaml`.
- Model files (.pth) located in the directory `{—save_path}/{-model_name}_{-exp_name}/Param_{-epochs}.pth` will be used for testing.
- The `—epochs` parameter can accept either an integer or a list of integers (e.g., 1, 2, 3).
- If `—epochs` is left unspecified (null), the default model file `{—save_path}/Train_record/{-model_name}_{-exp_name}/Param_best.pth` will be used for testing.

```bash
$ bash Test_PTModels
```

## P**retrained models**

**Important Note:** After downloading the Param_best.pth file, move it to the directory `{—save_path}/{-model_name}_{-exp_name}/` before use.

- VGG-Sound 144k trained model: [[Link]](https://drive.google.com/file/d/16sapp1pm0Ss4TvdBvVAoKx0k-4MyBFFF/view?usp=drive_link)
  - This model was trained using a 2-GPU setup.

## Acknowledgments

We used the [official Audio-Grounded Contrastive Learning (ACL-SSL) implementation](https://github.com/swimmiing/ACL-SSL) as a reference when developing AWM. We thank the authors for making their code publicly available.

## **Citation**

If you use this project, please cite this project as:

```latex
@article{lee2026align,
  title   = {Align What Matters: Selective Source-Oriented Audio-Visual Alignment for Sound Source Localization},
  author  = {Lee, Wongyu and Kim, YoungBin and Heo, KunHo and Cho, MyeongAh},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  volume  = {28},
  pages   = {18710--18722},
  doi     = {10.1109/TMM.2026.3751969}
}
```
