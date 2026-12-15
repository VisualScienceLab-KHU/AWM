import os

from VGGSS.VGGSS_Dataset import VGGSSDataset, ExtendVGGSSDataset
from Flickr.Flickr_Dataset import FlickrDataset, ExtendFlickrDataset
from AVSBench.AVSBench_Dataset import AVSBenchDataset
from VPO.VPO_Dataset import VPODataset
from IS3.IS3_Dataset import IS3Dataset

from Eval import eval_vggss_agg, eval_flickr_agg, eval_avsbench_agg, eval_exvggss_agg, eval_exflickr_agg, eval_vpo_agg, eval_is3_agg

from modules.models import *
from modules.arg_utils import int_or_int_list_or_none
from typing import Union, List, Any
from torch.utils.data._utils.collate import default_collate

os.environ["TOKENIZERS_PARALLELISM"] = "true"

def custom_collate(batch):
    out = {}
    keys = batch[0].keys()

    for k in keys:
        vals = [b[k] for b in batch]

        # 텐서는 기본 방식으로 stack
        if torch.is_tensor(vals[0]):
            out[k] = default_collate(vals)
        else:
            # 문자열, 리스트, 기타 metadata는 그냥 리스트로 둠
            out[k] = vals

    return out

@torch.no_grad()
def main(
        model_name: str,
        exp_name: str,
        epochs: Union[int, List[Union[int, None]]],
        data_path_dict: dict,
        save_path: str) -> None:
    """
    Main function for evaluating sound source localization model.

    Args:
        model_name (str): The name of the model, corresponding to the model config file in './config/model'.
        exp_name (str): The postfix for saving the experiment.
        epochs (Union[int, List[Union[int, None]]]): List of epochs to evaluate.
        data_path_dict (dict): The directory for dataset.
        save_path (str): The directory for saving evaluation results.
    """

    USE_CUDA = torch.cuda.is_available()
    device = torch.cuda.current_device() if USE_CUDA else torch.device('cpu')

    model_exp_name = f'{model_name}_{exp_name}' if exp_name != "" else model_name

    print(f"Exp_name: {model_exp_name}")

    for epoch in epochs:
        # Get model
        model_conf_file = f'./config/model/{model_name}.yaml'
        model = ACL(model_conf_file, device)
        model.train(False)

        # Load model
        postfix = str(epoch) if epoch is not None else 'best'
        #model_dir = os.path.join("/ceph_data/fovert/datasets/models", "Param_14.pth") # 우리모델 - epoch14
        model_dir = os.path.join(
            save_path, 'Train_record', model_exp_name, f'Param_{postfix}.pth'
        )
        model.load(model_dir)
        print("model_dir :", model_dir)

        # Set directory
        viz_dir_template = os.path.join(save_path, 'Visual_results', '{}', model_exp_name, f'epoch{postfix}')
        tensorboard_path = os.path.join(save_path, 'Train_record', model_exp_name)

        # Get dataloader
        exvggss_dataset = ExtendVGGSSDataset(data_path_dict['vggss'], input_resolution=352)
        exvggss_dataloader = torch.utils.data.DataLoader(exvggss_dataset, batch_size=1, shuffle=False, num_workers=1,
                                                         pin_memory=True, drop_last=False)

        exflickr_dataset = ExtendFlickrDataset(data_path_dict['flickr'], input_resolution=352)
        exflickr_dataloader = torch.utils.data.DataLoader(exflickr_dataset, batch_size=1, shuffle=False, num_workers=1,
                                                          pin_memory=True, drop_last=False)

        flickr_dataset = FlickrDataset(data_path_dict['flickr'], 'flickr_test', is_train=False, input_resolution=352)
        flickr_dataloader = torch.utils.data.DataLoader(flickr_dataset, batch_size=1, shuffle=False, num_workers=1,
                                                        pin_memory=True, drop_last=False)

        vggss_dataset = VGGSSDataset(data_path_dict['vggss'], 'vggss_test', is_train=False, input_resolution=352)
        vggss_dataloader = torch.utils.data.DataLoader(vggss_dataset, batch_size=1, shuffle=False, num_workers=1,
                                                       pin_memory=True, drop_last=False)

        avss4_dataset = AVSBenchDataset(data_path_dict['avs'], 'avs1_s4_test', is_train=False, input_resolution=352)
        avss4_dataloader = torch.utils.data.DataLoader(avss4_dataset, batch_size=5, shuffle=False, num_workers=1,
                                                       pin_memory=True, drop_last=False)

        avsms3_dataset = AVSBenchDataset(data_path_dict['avs'], 'avs1_ms3_test', is_train=False, input_resolution=352)
        avsms3_dataloader = torch.utils.data.DataLoader(avsms3_dataset, batch_size=5, shuffle=False, num_workers=1,
                                                        pin_memory=True, drop_last=False)
        
        ### IS3
        #is3_dataset = IS3Dataset(data_path_dict['is3'], 'is3', is_train=False, input_resolution=352)
        #is3_dataloader = torch.utils.data.DataLoader(is3_dataset, batch_size=5, shuffle=False, num_workers=1,
        #                                               pin_memory=True, drop_last=True)

        # ############### VPO-MS (CVAP에서 불러오는 방식 차용) ################  
        # && ################ VPO-MS (CVAP랑 동일) ################ 
        # && ################ VPO-MS (CVAP랑 동일 - 멀티소스만 남김) ################ 
        # audio_output_mode = "mono_mean" # "stereo" #"concat"  # 현재 파이프라인 호환용
        # vpoms_dataset = VPODataset(
        #     data_path=data_path_dict['vpo'],
        #     split="vpo_ms_data_stereo",
        #     is_train=False,
        #     input_resolution=352,
        #     audio_root="/data3/local_datasets/ACL_Datasets/VGGSound/vggss_audio_1channel",
        #     audio_len=0.96,              # CAVP 기본 audio crop 길이
        #     audio_output_mode=audio_output_mode,  # 현재 파이프라인 호환용
        #     binary_gt=True,              # 현재 eval 호환용
        # )
        # vpoms_dataloader = torch.utils.data.DataLoader(vpoms_dataset, batch_size=5, shuffle=False, num_workers=1,
        #                                                pin_memory=True, drop_last=True, collate_fn=custom_collate)

        ################ VPO-SS (CVAP랑 동일) ################ 
        # audio_output_mode = "mono_mean" # "stereo" #"concat"  # 현재 파이프라인 호환용
        # vposs_dataset = VPODataset(
        #     data_path=data_path_dict['vpo'],
        #     split='vpo_ss_data_stereo',
        #     is_train=False,
        #     input_resolution=352,
        #     audio_root="/data3/local_datasets/ACL_Datasets/VGGSound/vggss_audio_1channel",
        #     audio_len=0.96,              # CAVP 기본 audio crop 길이
        #     audio_output_mode=audio_output_mode,  # 현재 파이프라인 호환용
        #     binary_gt=True,              # 현재 eval 호환용
        # )
        # vposs_dataloader = torch.utils.data.DataLoader(vposs_dataset, batch_size=5, shuffle=False, num_workers=1,
        #                                                pin_memory=True, drop_last=True, collate_fn=custom_collate)
        

        ### -------------------------------------------------- 메모장 ------------------------------------------------------------- ###

        ############ VPO-MS (오디오 addition & gt merging) ###########
        # vpoms_dataset = VPODataset(
        #     data_path=data_path_dict['vpo'],
        #     split='vpo_ms_data_stereo',
        #     is_train=False,
        #     set_length=10,
        #     input_resolution=352,
        #     audio_root="/data3/local_datasets/ACL_Datasets/VGGSound/vggss_audio_1channel",
        #     group_multi_source=True,
        #     stereo_mode="mean",   # AVSBench 스타일이면 "concat"
        #     merge_masks=True,
        # )

        # vpoms_dataloader = torch.utils.data.DataLoader(vpoms_dataset, batch_size=5, shuffle=False, num_workers=1,
        #                                                pin_memory=True, drop_last=True, collate_fn=custom_collate)
        


        ############# VPO 잘못된 원본 (논문은 이 코드 사용) ############# 
        # vpoms_dataset = VPODataset(data_path_dict['vpo'], 'vpo_ms_data_stereo', is_train=False, input_resolution=352)
        # vpoms_dataloader = torch.utils.data.DataLoader(vpoms_dataset, batch_size=5, shuffle=False, num_workers=1,
        #                                                pin_memory=True, drop_last=True)

        # vposs_dataset = VPODataset(data_path_dict['vpo'], 'vpo_ss_data_stereo', is_train=False, input_resolution=352)
        # vposs_dataloader = torch.utils.data.DataLoader(vposs_dataset, batch_size=5, shuffle=False, num_workers=1,
        #                                               pin_memory=True, drop_last=True)
        ### -------------------------------------------------- 메모장 ------------------------------------------------------------- ###




        # Evaluate
        eval_flickr_agg(model, flickr_dataloader, viz_dir_template.format('flickr'), tensorboard_path=tensorboard_path)
        eval_vggss_agg(model, vggss_dataloader, viz_dir_template.format('vggss'), tensorboard_path=tensorboard_path)
        eval_exflickr_agg(model, exflickr_dataloader, viz_dir_template.format('exflickr'))
        eval_exvggss_agg(model, exvggss_dataloader, viz_dir_template.format('exvggss'))
        eval_avsbench_agg(model, avss4_dataloader, viz_dir_template.format('s4'), tensorboard_path=tensorboard_path)
        eval_avsbench_agg(model, avsms3_dataloader, viz_dir_template.format('ms3'), tensorboard_path=tensorboard_path)
        # eval_vpo_agg(model, vposs_dataloader, viz_dir_template.format('vposs'))
        # eval_vpo_agg(model, vpoms_dataloader, viz_dir_template.format('vpoms'))
        # eval_is3_agg(model, is3_dataloader, viz_dir_template.format('is3'))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='ACL_ViT16', help='Use model config file name')
    parser.add_argument('--exp_name', type=str, default='aclifa_2gpu', help='postfix for save experiment')
    parser.add_argument('--epochs', type=int_or_int_list_or_none, default=[None], help='epochs ([None] for released)')
    parser.add_argument('--vggss_path', type=str, default='', help='VGGSS dataset directory')
    parser.add_argument('--flickr_path', type=str, default='', help='Flickr dataset directory')
    parser.add_argument('--avs_path', type=str, default='', help='AVSBench dataset directory')
    parser.add_argument('--vpo_path', type=str, default='', help='VPO dataset directory')
    parser.add_argument('--is3_path', type=str, default='', help='IS3 dataset directory')
    parser.add_argument('--save_path', type=str, default='', help='Checkpoints directory')
    args = parser.parse_args()

    data_dict = {'vggss': args.vggss_path,
                 'flickr': args.flickr_path,
                 'avs': args.avs_path,
                 'vpo': args.vpo_path,
                 'is3': args.is3_path}

    # Run example
    main(args.model_name, args.exp_name, args.epochs, data_dict, args.save_path)
