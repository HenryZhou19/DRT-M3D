## Dual-Res Tandem Mamba-3D: Bilateral Breast Lesion Detection and Classification on Non-contrast Chest CT
### This repository is built based on [Pytorch Template v1.6.0](https://github.com/HenryZhou19/Pytorch-Template/tree/v1.6.0_archive).


## 🚀 Easy Start
### Create a new Python environment and install the requirements
```
conda create -p PATH_TO_ENV python=3.12
conda activate PATH_TO_ENV
# OR
conda create -n ENV_NAME python=3.12
conda activate ENV_NAME
```
```
pip install -r requirements.txt
pip install PATH_TO_CAUSAL_CONV1D_WHL_FILE
pip install PATH_TO_MAMBA_SSM_WHL_FILE
```
For CAUSAL_CONV1D & MAMBA_SSM, please refer to https://github.com/state-spaces/mamba  
We recommend installing `causal_conv1d==1.5.0.post8` and `mamba-ssm==2.2.4`.

### Prepare for datasets
We use the same data format as [nnUNet(v1)]
#### folder structure:
```
nnUNet_raw_data_base
    └── nnUNet_raw_data
        └── Taskxxx
            ├── dataset.json
            ├── imagesTr
                ├── Cohort1_1_malignant_right_0000.nii.gz
                ├── Cohort1_1_normal_left_0000.nii.gz
                ├── Cohort1_2_normal_right_0000.nii.gz
                ├── Cohort1_2_benign_left_0000.nii.gz
                ...
            ├── imagesTs
            ├── labelsTr
                ├── Cohort1_1_malignant_right.nii.gz
                ├── Cohort1_1_normal_left.nii.gz
                ├── Cohort1_2_normal_right.nii.gz
                ├── Cohort1_2_benign_left.nii.gz
                ...
            └── labelsTs (if any)
```

prepare your dataset with cropped right and left breasts, and rename them as:
```
CohortX_Y_C_SIDE_0000.nii.gz in imagesTr/imagesTs
CohortX_Y_C_SIDE.nii.gz in labelsTr/labelsTs (if any)
```
where:
X: 1, 2, 3 ... (for different cohorts)
Y: 1, 2, 3 ... (for different patients in one cohort)
C: malignant, benign, normal (lesion category, normal means no lesion)
SIDE: right, left  (not the images' right/left, but the breasts' right/left --- these are often mirrored in CT scans)
0000: for one modality, e.g. NCCT, only used in imagesTr/imagesTs


run `nnUNet_plan_and_preprocess` as instructed in nnUNet(v1) repo
to get the preprocessed data in `nnUNet_preprocessed` folder

set the path of `nnUNet_preprocessed/Taskxxx` in the `pretrain_mae` and `train_seg_class` config yaml files
-> `data.dataset_directory=...`

set the path of `nnUNet_raw_data_base/nnUNet_raw_data/Taskxxx/labelsTs` in the `sliding_windows_infer` config yaml file
-> `data.infer_input_folder=...`


### Prepare the config files in the `configs` folder
For example, pre-training DRT-M3D and fine-tuning it:
#### Pre-training phase
* Use 'configs/pretrain_mae_drtm3d.yaml' as the main config file.
* Set **data.dataset_directory: YOUR_DATASET_DIR**
  * e.g., `.../nnUNet_preprocessed/Taskxxx`
* (Optional) Set **info.output_dir: YOUR_PRETRAIN_OUTPUT_DIR**
* Set other configs as needed.
```
# run pre-training on 2 GPUs without wandb & tensorboard loggers
bash scripts/train.sh -d 0,1 -c configs/pretrain_mae_drtm3d.yaml special.no_logger=True
```
#### Fine-tuning phase
* Use 'configs/train_seg_class_drtm3d.yaml' as the main config file.
* Set **data.dataset_directory: YOUR_DATASET_DIR**
  * e.g., `.../nnUNet_preprocessed/Taskxxx`
* Set trainer.pretrained_models.pretrained_mamba_3d_model: PATH_OF_THE_PTH_FILE
  * PATH_OF_THE_PTH_FILE is the absolute or relative (to the main path of this project) path of the pre-trained model checkpoint file ('.pth') saved in YOUR_PRETRAIN_OUTPUT_DIR/THIS_RUN_FOLDER.
* (Optional) Set **info.output_dir: YOUR_FINETUNE_OUTPUT_DIR**
* Set other configs as needed.
```
# run fine-tuning on 2 GPUs without wandb & tensorboard loggers
bash scripts/train.sh -d 0,1 -c configs/train_seg_class_drtm3d.yaml special.no_logger=True
```
#### Inference and evaluation
* Use 'configs/sliding_window_infer_seg_class_3d_unilateral.yaml' as the main config file.
* Set **data.infer_input_folder: YOUR_DATASET_DIR**
  * e.g., `.../nnUNet_raw_data/Taskxxx/labelsTs`
* Set other configs as needed.
```
# run inference on 1 GPU (without wandb & tensorboard loggers as default)
# TRAIN_CFG_PATH is the absolute or relative (to the main path of this project) path of the `cfg.yaml` file in your YOUR_FINETUNE_OUTPUT_DIR/THIS_RUN_FOLDER
bash scripts/inference.sh -d 0 -c configs/sliding_window_infer_seg_class_3d_unilateral.yaml -p TRAIN_CFG_PATH
```
* The final outputs will be in `YOUR_FINETUNE_OUTPUT_DIR/THIS_RUN_FOLDER/inference_outputs`
  
### More instructions on executing bash scripts in the `scripts` folder
* Important notices: 
    * Main entry points are the shell scripts in the 'scripts' folder.  
        All '.sh' files can be executed in Linux CLI by:
        ```
        bash scripts/xxx.sh [OPTIONS] [ADDITIONAL_CONFIGS]
        ```
        * 'bash scripts/xxx.sh -h' will show the short manual of this script.
    * **Tensorboard** (offline logger) and **wandb** (online logger) are enabled by default.  
        So you may pre-register a wandb account to log in when the task is starting.

    * Loggers can be configured in 'yaml' config files, or you can disable all of them by running the bash command with 'special.no_logger=True':
        ```
        bash scripts/train.sh -d 0 -c YAML_FILE_NAME special.no_logger=True
        ```
        * '-c YAML_FILE_NAME' means using './configs/YAML_FILE_NAME.yaml' as the main config file.
    * Most of the configs can be modified or added in the bash command line by adding 'X.Y.Z=abc' intuitively, which equals to the following contents in the 'yaml' file:
        ```
        X:
          Y:
            Z: abc
        ```

* run on CPU, GPU and multiple GPUs by standalone DDP
    ```
    # Example(s):
    # CPU (Not applicable to Mamba-SSM)
    bash scripts/train.sh -d cpu -c YAML_FILE_NAME

    # GPU device_id=0
    bash scripts/train.sh -d 0 -c YAML_FILE_NAME

    # GPU device_id=0,1 (DDP)
    bash scripts/train.sh -d 0,1 -c YAML_FILE_NAME
    ```

* Notes on inference: 
    * The config 'tester.use_best' can control whether to use the best model or the latest model in the outputs folder.

    * Other configs will be the same as in **TRAIN_CFG_PATH** if not specified in the bash command or the inference 'yaml' file.


## Citation
If you find our paper or this repository useful for your research, please consider citing:
```
@inproceedings{
    anonymous2025dualres,
    title={Dual-Res Tandem Mamba-3D: Bilateral Breast Lesion Detection and Classification on Non-contrast Chest {CT}},
    author={Zhou, Jiaheng and Fang, Wei and Xie, Luyuan and Zhou, Yanfeng and Xu, Lianyan and Xu, Minfeng and Yang, Ge and Tang, Yuxing},
    booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
    year={2025},
    url={https://openreview.net/forum?id=VkSd42HWil}
}
```