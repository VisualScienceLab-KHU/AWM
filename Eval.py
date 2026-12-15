import torch
import os
import cv2

import numpy as np

from PIL import Image
from tqdm import tqdm
from typing import Optional

from torchvision import transforms as vt
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader

from util import get_prompt_template
from viz_utils import draw_overall, draw_overlaid
from torchvision.transforms.functional import to_pil_image

import VGGSS.eval_utils as vggss_eval
import VGGSS.extend_eval_utils as exvggss_eval
import Flickr.eval_utils as flickr_eval
import Flickr.extend_eval_utils as exflickr_eval
import AVSBench.eval_utils as avsbench_eval
import VPO.eval_utils as vpo_eval
import IS3.eval_utils as is3_eval
from typing import List, Optional, Tuple, Dict
import torch.nn.functional as F



import os
import time
from typing import Dict, Optional, Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.profiler import profile, ProfilerActivity
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


@torch.no_grad()
def eval_vggss_agg(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> Dict[str, float]:
    '''
    Evaluate provided  model on VGG-SS (VGG Sound Source) test dataset.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        result_dict (Dict): Best AUC value (threshold optimized)

    Notes:
        The evaluation includes threshold optimization for VGG-SS.
    '''

    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.split

    # Get placeholder text
    prompt_template, text_pos_at_prompt, prompt_length = get_prompt_template()

    # Thresholds for evaluation
    thrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [vggss_eval.Evaluator() for i in range(len(thrs))]
    
    for step, data in enumerate(tqdm(test_dataloader, desc=f"Evaluate VGG-SS({test_split}) dataset...")):
        images, audios, bboxes = data['images'], data['audios'], data['bboxes']
        labels, name = data['labels'], data['ids']

        # Inference
        placeholder_tokens = model.get_placeholder_token(prompt_template.replace('{}', ''))
        placeholder_tokens = placeholder_tokens.repeat((test_dataloader.batch_size, 1))
        audio_driven_embedding, *rest = model.encode_audio_ideas(audios.to(model.device), images.to(model.device),placeholder_tokens,text_pos_at_prompt, prompt_length) # A: [B, 512]
        
        # Localization result
        out_dict = model(images.to(model.device), audio_driven_embedding, 224)

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            evaluators[i].evaluate_batch(out_dict['heatmap'], bboxes, thr)

        # Visual results
        # for j in range(test_dataloader.batch_size):
        #     seg = out_dict['heatmap'][j:j+1]
        #     seg_image = ((1 - seg.squeeze().detach().cpu().numpy()) * 255).astype(np.uint8)

        #     os.makedirs(f'{result_dir}/heatmap', exist_ok=True)
        #     cv2.imwrite(f'{result_dir}/heatmap/{name[j]}.jpg', seg_image)

        # # Overall figure
        # for j in range(test_dataloader.batch_size):
        #     original_image = Image.open(os.path.join(test_dataloader.dataset.image_path, name[j] + '.jpg')).resize(
        #         (224, 224))
        #     gt_image = vt.ToPILImage()(bboxes[j]).resize((224, 224)).point(lambda p: 255 - p)
        #     heatmap_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224))
        #     seg_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224)).point(
        #         lambda p: 0 if p / 255 < 0.5 else 255)

        #     draw_overall(result_dir, original_image, gt_image, heatmap_image, seg_image, labels[j], name[j])
        #     draw_overlaid(result_dir, original_image, heatmap_image, name[j])

    # Save result
    os.makedirs(result_dir, exist_ok=True)
    rst_path = os.path.join(f'{result_dir}/', 'test_rst.txt')
    msg = ''

    # Final result
    best_AUC = 0.0

    for i, thr in enumerate(thrs):
        audio_loc_key, audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        msg += 'AP50(cIoU)={}, AUC={}\n'.format(audio_loc_dict['cIoU'], audio_loc_dict['AUC'])

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/{test_split}({thr})', audio_loc_dict, epoch)

        best_AUC = audio_loc_dict['AUC'] if best_AUC < audio_loc_dict['AUC'] else best_AUC

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()

    result_dict = {'epoch': epoch, 'best_AUC': best_AUC}

    return result_dict

@torch.no_grad()
def eval_avsbench_agg(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> None:
    '''
    Evaluate provided  model on AVSBench (S4, MS3) test dataset.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        None

    Notes:
        The evaluation includes threshold optimization for AVSBench.
    '''
    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.setting

    # test
    # length = len(test_dataloader.dataset) # 320
    # similarity = 0.0

    # Get placeholder text
    prompt_template, text_pos_at_prompt, prompt_length = get_prompt_template()

    # Thresholds for evaluation
    thrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [avsbench_eval.Evaluator() for i in range(len(thrs))]

    for step, data in enumerate(tqdm(test_dataloader, desc=f"Evaluate AVSBench dataset({test_split})...")):
        images, audios, gts, labels, name = data['images'].to(model.device), data['audios'].to(model.device), data['gts'].to(model.device), data['labels'], data['ids']
        
        # Inference
        placeholder_tokens = model.get_placeholder_token(prompt_template.replace('{}', ''))
        placeholder_tokens = placeholder_tokens.repeat((test_dataloader.batch_size, 1))
            
        audio_driven_embedding, img_token, aud_token = model.encode_audio_ideas(audios.to(model.device), images.to(model.device),placeholder_tokens,text_pos_at_prompt, prompt_length) # A: [B, 512]
        
        # Localization result
        out_dict = model(images, audio_driven_embedding, 224)

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            evaluators[i].evaluate_batch(out_dict['heatmap'], gts, thr)

        # # Visual results
        # for j in range(test_dataloader.batch_size):
        #     seg = out_dict['heatmap'][j:j+1]
        #     seg_image = ((1 - seg.squeeze().detach().cpu().numpy()) * 255).astype(np.uint8)

        #     os.makedirs(f'{result_dir}/heatmap', exist_ok=True)
        #     cv2.imwrite(f'{result_dir}/heatmap/{name[j]}.jpg', seg_image)

        # # Overall figure
        # for j in range(test_dataloader.batch_size):
        #     original_image = Image.open(os.path.join(test_dataloader.dataset.image_path, name[j] + '.png')).resize(
        #         (224, 224))
        #     gt_image = Image.open(os.path.join(test_dataloader.dataset.gt_path, name[j] + '.png')).resize(
        #         (224, 224)).point(
        #         lambda p: 255 - p)
        #     heatmap_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224))
        #     seg_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224)).point(
        #         lambda p: 0 if p / 255 < 0.5 else 255)

        #     draw_overall(result_dir, original_image, gt_image, heatmap_image, seg_image, labels[j], name[j])
        #     draw_overlaid(result_dir, original_image, heatmap_image, name[j])
    

    # Save result
    os.makedirs(result_dir, exist_ok=True)
    rst_path = os.path.join(f'{result_dir}', 'test_rst.txt')
    msg = ''

    # Final result
    for i, thr in enumerate(thrs):
        audio_loc_key, audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        msg += 'mIoU={}, F={}\n'.format(audio_loc_dict['mIoU'], audio_loc_dict['Fmeasure'])

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/avs({test_split})({thr})', audio_loc_dict, epoch)

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()


@torch.no_grad()
def eval_flickr_agg(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> None:
    '''
    Evaluate provided  model on AVSBench (S4, MS3) test dataset.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        None

    Notes:
        The evaluation includes threshold optimization for AVSBench.
    '''
    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.split

    # Get placeholder text
    prompt_template, text_pos_at_prompt, prompt_length = get_prompt_template()

    # Thresholds for evaluation
    thrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [flickr_eval.Evaluator() for i in range(len(thrs))]

    for step, data in enumerate(tqdm(test_dataloader, desc="Evaluate Flickr dataset...")):
        images, audios, bboxes = data['images'], data['audios'], data['bboxes']
        labels, name = data['labels'], data['ids']

        # Inference
        placeholder_tokens = model.get_placeholder_token(prompt_template.replace('{}', ''))
        placeholder_tokens = placeholder_tokens.repeat((test_dataloader.batch_size, 1))
        audio_driven_embedding, *rest = model.encode_audio_ideas(audios.to(model.device), images.to(model.device),placeholder_tokens,
                                                            text_pos_at_prompt, prompt_length) # A: [B, 512]

       
        # Localization result
        out_dict = model(images.to(model.device), audio_driven_embedding, 224)

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            evaluators[i].evaluate_batch(out_dict['heatmap'], bboxes, thr)

        # Visual results
        for j in range(test_dataloader.batch_size):
            seg = (out_dict['heatmap'][j:j+1])
            seg_image = ((1 - seg.squeeze().detach().cpu().numpy()) * 255).astype(np.uint8)

            os.makedirs(f'{result_dir}/heatmap', exist_ok=True)
            cv2.imwrite(f'{result_dir}/heatmap/{name[j]}.jpg', seg_image)

        # Overall figure
        for j in range(test_dataloader.batch_size):
            original_image = Image.open(os.path.join(test_dataloader.dataset.image_path, name[j] + '.jpg')).resize(
                (224, 224))
            gt_image = vt.ToPILImage()(bboxes[j]).resize((224, 224)).point(lambda p: 255 - p)
            heatmap_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224))
            seg_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224)).point(
                lambda p: 0 if p / 255 < 0.5 else 255)

            draw_overall(result_dir, original_image, gt_image, heatmap_image, seg_image, labels[j], name[j])
            draw_overlaid(result_dir, original_image, heatmap_image, name[j])

    # Save result
    rst_path = os.path.join(f'{result_dir}/', 'test_rst.txt')
    msg = ''

    # Final result (aggressive)
    for i, thr in enumerate(thrs):
        audio_loc_key, audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        msg += 'AP50(cIoU)={}, AUC={}\n'.format(audio_loc_dict['cIoU'], audio_loc_dict['AUC'])

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/flickr({thr})', audio_loc_dict, epoch)

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()


@torch.no_grad()
def eval_exvggss_agg(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> None:
    '''
    Evaluate provided  model on AVSBench (S4, MS3) test dataset.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        None

    Notes:
        The evaluation includes threshold optimization for AVSBench.
    '''
    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.split

    # Get placeholder text
    prompt_template, text_pos_at_prompt, prompt_length = get_prompt_template()

    # Thresholds for evaluation
    thrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [exvggss_eval.Evaluator() for i in range(len(thrs))]

    for step, data in enumerate(tqdm(test_dataloader, desc="Evaluate Extend VGG-SS dataset...")):
        images, audios, bboxes,  = data['images'], data['audios'], data['bboxes']
        labels, name = data['labels'], data['ids']

        # Inference
        placeholder_tokens = model.get_placeholder_token(prompt_template.replace('{}', ''))
        placeholder_tokens = placeholder_tokens.repeat((test_dataloader.batch_size, 1))
        audio_driven_embedding, img_token, aud_token = model.encode_audio_ideas(audios.to(model.device), images.to(model.device),placeholder_tokens,text_pos_at_prompt, prompt_length) # A: [B, 512]

        # Localization result
        out_dict = model(images.to(model.device), audio_driven_embedding, 224)

        # Calculate confidence value for extended dataset
        v_f = model.encode_masked_vision(images.to(model.device), audio_driven_embedding)[0]
        ind = torch.arange(test_dataloader.batch_size).to(images.device)
        confs = torch.cosine_similarity(img_token, aud_token) # 우리 모델

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            evaluators[i].evaluate_batch(out_dict['heatmap'], bboxes, labels, confs, name, thr)

        
        ### 추가된 부분 ---------------------------------------------------------------------------
        # visualization
        
        for j in range(test_dataloader.batch_size):
            seg = (out_dict['heatmap'][j:j+1])
            seg_image = ((1 - seg.squeeze().detach().cpu().numpy()) * 255).astype(np.uint8)
            os.makedirs(f'{result_dir}/heatmap', exist_ok=True)
            cv2.imwrite(f'{result_dir}/heatmap/{labels[j]}@{name[j]}.jpg', seg_image)
        
        # Overall figure
        for j in range(test_dataloader.batch_size):
            original_image = Image.open(os.path.join(test_dataloader.dataset.image_path, str(name[j].split("+")[0]) + '.jpg')).resize(
                (224, 224))
            gt_image = vt.ToPILImage()(bboxes[j]).resize((224, 224)).point(lambda p: 255 - p)
            heatmap_image = Image.open(f'{result_dir}/heatmap/{labels[j]}@{name[j]}.jpg').resize((224, 224))
            seg_image = Image.open(f'{result_dir}/heatmap/{labels[j]}@{name[j]}.jpg').resize((224, 224)).point(
                lambda p: 0 if p / 255 < 0.5 else 255)

            draw_overall(result_dir, original_image, gt_image, heatmap_image, seg_image, labels[j], f'{labels[j]}@{name[j]}')
            draw_overlaid(result_dir, original_image, heatmap_image, f'{labels[j]}@{name[j]}')
        
        #### 추가된 부분 ---------------------------------------------------------------------------
        

    # Save result
    os.makedirs(result_dir, exist_ok=True)
    rst_path = os.path.join(f'{result_dir}/', 'test_rst.txt')
    msg = ''

    # Final result
    for i, thr in enumerate(thrs):
        audio_loc_key, audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        msg += 'AP={}, Max-F1={}\n'.format(audio_loc_dict['AP'], audio_loc_dict['Max-F1'])

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/exvggss({thr})', audio_loc_dict, epoch)

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()


@torch.no_grad()
def eval_exflickr_agg(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> None:
    '''
    Evaluate provided  model on AVSBench (S4, MS3) test dataset.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        None

    Notes:
        The evaluation includes threshold optimization for AVSBench.
    '''
    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.split

    # Get placeholder text
    prompt_template, text_pos_at_prompt, prompt_length = get_prompt_template()

    # Thresholds for evaluation
    thrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [exflickr_eval.Evaluator() for i in range(len(thrs))]

    for step, data in enumerate(tqdm(test_dataloader, desc="Evaluate Extend Flickr dataset...")):
        images, audios, bboxes,  = data['images'], data['audios'], data['bboxes']
        labels, name = data['labels'], data['ids']

        # Inference
        placeholder_tokens = model.get_placeholder_token(prompt_template.replace('{}', ''))
        placeholder_tokens = placeholder_tokens.repeat((test_dataloader.batch_size, 1))
        audio_driven_embedding, img_token, aud_token = model.encode_audio_ideas(audios.to(model.device), images.to(model.device),placeholder_tokens,
                                                            text_pos_at_prompt, prompt_length) # A: [B, 512]

        # Localization result
        out_dict = model(images.to(model.device), audio_driven_embedding, 224)

        # Calculate confidence value for extended dataset
        v_f = model.encode_masked_vision(images.to(model.device), audio_driven_embedding)[0]
        ind = torch.arange(test_dataloader.batch_size).to(images.device)
        confs = torch.cosine_similarity(img_token, aud_token) 

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            evaluators[i].evaluate_batch(out_dict['heatmap'], bboxes, labels, confs, name, thr)
        
    # Save result
    os.makedirs(result_dir, exist_ok=True)
    rst_path = os.path.join(f'{result_dir}/', 'test_rst.txt')
    msg = ''

    # Final result
    for i, thr in enumerate(thrs):
        audio_loc_key, audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        msg += 'AP={}, Max-F1={}\n'.format(audio_loc_dict['AP'], audio_loc_dict['Max-F1'])

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/exflickr({thr})', audio_loc_dict, epoch)

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()


# VPO
@torch.no_grad()
def eval_vpo_agg(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> None:
    '''
    Evaluate provided  model on AVSBench (S4, MS3) test dataset.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        None

    Notes:
        The evaluation includes threshold optimization for AVSBench.
    '''
    def _sanitize_filename(s: str) -> str:
        return str(s).replace("/", "_").replace("\\", "_").replace("|", "__").replace(":", "_")


    def _image_tensor_to_pil(img: torch.Tensor) -> Image.Image:
        """
        VPODataset에서 사용한 CLIP 정규화를 되돌려서 PIL 이미지로 변환.
        """
        mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=img.device).view(3, 1, 1)
        std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=img.device).view(3, 1, 1)

        img = img.detach().float()
        img = (img * std + mean).clamp(0, 1).cpu()
        return vt.ToPILImage()(img)


    def _mask_tensor_to_pil(mask: torch.Tensor) -> Image.Image:
        """
        [1,H,W] 또는 [H,W] binary GT를 시각화용 PIL 이미지로 변환.
        기존 코드와 동일하게 1 -> 0, 0 -> 255로 뒤집어서 표시.
        """
        mask = mask.detach().float().cpu()
        if mask.ndim == 3 and mask.size(0) == 1:
            mask = mask.squeeze(0)

        mask = ((1.0 - mask.clamp(0, 1)) * 255.0).numpy().astype(np.uint8)
        return Image.fromarray(mask)

    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)


    test_split = test_dataloader.dataset.setting
    # Get placeholder text
    prompt_template, text_pos_at_prompt, prompt_length = get_prompt_template()

    # Thresholds for evaluation
    thrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [vpo_eval.Evaluator() for i in range(len(thrs))]

    for step, data in enumerate(tqdm(test_dataloader, desc=f"Evaluate VPO dataset({test_split})...")):
        images, audios, gts, labels, name, gtid = data['images'].to(model.device), data['audios'].to(model.device), data['gts'].to(model.device), data['labels'], data['ids'], data['gtid']
        aud_name = data['aud_name']

        #print(labels)

        # Inference
        placeholder_tokens = model.get_placeholder_token(prompt_template.replace('{}', ''))
        placeholder_tokens = placeholder_tokens.repeat((test_dataloader.batch_size, 1))
        
        # 원본 코드
        #audio_driven_embedding = model.encode_audio(audios, placeholder_tokens, text_pos_at_prompt, prompt_length)
        audio_driven_embedding, img_token, aud_token = model.encode_audio_ideas(audios.to(model.device), images.to(model.device),placeholder_tokens,text_pos_at_prompt, prompt_length) # A: [B, 512]
        

        # Localization result
        out_dict = model(images, audio_driven_embedding, 224)

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            evaluators[i].evaluate_batch(out_dict['heatmap'], gts, thr)

        # ---------------------------
        # Visual results + Overall figure
        # ---------------------------
        # curr_bs = images.size(0)
        # os.makedirs(f'{result_dir}/heatmap', exist_ok=True)

        # for j in range(curr_bs):
        #     sample_id = str(name[j])
        #     sample_label = str(labels[j])
        #     sample_aud_name = str(aud_name[j])
        #     file_tag = f"{sample_id}@{_sanitize_filename(sample_aud_name)}"

        #     # heatmap tensor: [1,H,W] or [H,W]
        #     heatmap = out_dict['heatmap'][j].detach().float().cpu()
        #     if heatmap.ndim == 3 and heatmap.size(0) == 1:
        #         heatmap = heatmap.squeeze(0)
        #     heatmap = heatmap.clamp(0, 1)

        #     # 기존 코드와 동일한 저장 방식: (1 - seg) * 255
        #     heatmap_np = ((1.0 - heatmap.numpy()) * 255.0).astype(np.uint8)
        #     heatmap_path = f'{result_dir}/heatmap/{file_tag}.jpg'
        #     cv2.imwrite(heatmap_path, heatmap_np)

        #     # binary seg image (기존 threshold 0.5 유지)
        #     seg_np = np.where((heatmap_np / 255.0) < 0.5, 0, 255).astype(np.uint8)

        #     # 원본 이미지 / GT를 파일에서 다시 열지 말고, batch tensor에서 직접 생성
        #     original_image = _image_tensor_to_pil(images[j]).resize((224, 224))
        #     gt_image = _mask_tensor_to_pil(gts[j]).resize((224, 224), Image.NEAREST)
        #     heatmap_image = Image.fromarray(heatmap_np).resize((224, 224))
        #     seg_image = Image.fromarray(seg_np).resize((224, 224), Image.NEAREST)

        #     draw_overall(
        #         result_dir,
        #         original_image,
        #         gt_image,
        #         heatmap_image,
        #         seg_image,
        #         sample_label,
        #         file_tag
        #     )
        #     draw_overlaid(
        #         result_dir,
        #         original_image,
        #         heatmap_image,
        #         file_tag
        #     )

    # Save result
    rst_path = os.path.join(f'{result_dir}', 'test_rst.txt')
    msg = ''

    # Final result
    for i, thr in enumerate(thrs):
        audio_loc_key, audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        msg += 'mIoU={}, F={}\n'.format(audio_loc_dict['mIoU'], audio_loc_dict['Fmeasure'])

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/avs({test_split})({thr})', audio_loc_dict, epoch)

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()


@torch.no_grad()
def eval_is3_agg(
    model: torch.nn.Module,
    test_dataloader: DataLoader,
    result_dir: str,
    epoch: Optional[int] = None,
    tensorboard_path: Optional[str] = None
) -> None:
    '''
    Evaluate provided  model on AVSBench (S4, MS3) test dataset.

    Args:
        model (torch.nn.Module): Sound localization model to evaluate.
        test_dataloader (DataLoader): DataLoader for the test dataset.
        result_dir (str): Directory to save the evaluation results.
        epoch (int, optional): The current epoch number (default: None).
        tensorboard_path (str, optional): Path to store TensorBoard logs. If None, TensorBoard logs won't be written.

    Returns:
        None

    Notes:
        The evaluation includes threshold optimization for AVSBench.
    '''
    if tensorboard_path is not None and epoch is not None:
        os.makedirs(tensorboard_path, exist_ok=True)
        writer = SummaryWriter(tensorboard_path)

    test_split = test_dataloader.dataset.setting

    # Get placeholder text
    prompt_template, text_pos_at_prompt, prompt_length = get_prompt_template()

    # Thresholds for evaluation
    thrs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]
    evaluators = [is3_eval.Evaluator() for i in range(len(thrs))]

    for step, data in enumerate(tqdm(test_dataloader, desc=f"Evaluate AVSBench dataset({test_split})...")):
        images, audios, gts, labels, name = data['images'].to(model.device), data['audios'].to(model.device), data['gts'].to(model.device), data['labels'], data['name']
        
        # Inference
        placeholder_tokens = model.get_placeholder_token(prompt_template.replace('{}', ''))
        placeholder_tokens = placeholder_tokens.repeat((test_dataloader.batch_size, 1))
        
        # 원본 코드
        audio_driven_embedding = model.encode_audio(audios, placeholder_tokens, text_pos_at_prompt, prompt_length)
        #audio_driven_embedding, *rest = model.encode_audio_ideas(audios.to(model.device), images.to(model.device),placeholder_tokens, text_pos_at_prompt, prompt_length) # A: [B, 512]
        
        # Localization result
        out_dict = model(images, audio_driven_embedding, 224)

        # Evaluation for all thresholds
        for i, thr in enumerate(thrs):
            evaluators[i].evaluate_batch(out_dict['heatmap'], gts, thr)

        # Visual results
        for j in range(test_dataloader.batch_size):
            seg = out_dict['heatmap'][j:j+1]
            seg_image = ((1 - seg.squeeze().detach().cpu().numpy()) * 255).astype(np.uint8)

            os.makedirs(f'{result_dir}/heatmap', exist_ok=True)
            cv2.imwrite(f'{result_dir}/heatmap/{name[j]}.jpg', seg_image)

        # Overall figure
        '''
        for j in range(test_dataloader.batch_size):
            #original_image = to_pil_image(images[j].detach().cpu()).resize((224, 224))
            #gt_image = to_pil_image(gts[j].detach().cpu()).point(lambda p: 255 - p)
            original_image = Image.open(os.path.join(test_dataloader.dataset.image_path, name[j] + '.jpg')).resize((224, 224))
            gt_image = to_pil_image(gts[j].detach().cpu()).point(lambda p: 255 - p)

            heatmap_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224))
            seg_image = Image.open(f'{result_dir}/heatmap/{name[j]}.jpg').resize((224, 224)).point(
                lambda p: 0 if p / 255 < 0.5 else 255)

            draw_overall(result_dir, original_image, gt_image, heatmap_image, seg_image, labels[j], name[j])
            draw_overlaid(result_dir, original_image, heatmap_image, name[j])
        '''
        
    # Save result
    rst_path = os.path.join(f'{result_dir}', 'test_rst.txt')
    msg = ''

    # Final result
    for i, thr in enumerate(thrs):
        audio_loc_key, audio_loc_dict = evaluators[i].finalize()

        msg += f'{model.__class__.__name__} ({test_split} with thr = {thr})\n'
        msg += 'mIoU={}, F={}\n'.format(audio_loc_dict['mIoU'], audio_loc_dict['Fmeasure'])

        if tensorboard_path is not None and epoch is not None:
            writer.add_scalars(f'test/avs({test_split})({thr})', audio_loc_dict, epoch)

    print(msg)
    with open(rst_path, 'w') as fp_rst:
        fp_rst.write(msg)

    if tensorboard_path is not None and epoch is not None:
        writer.close()
