import torch


def get_label_case_from_filename(cfg, file_names, device): # define classification label by file
    assert getattr(cfg.model, 'case_classes', 3) == 3, f'case_classes should be 3 for dataset_tag "{cfg.data.dataset_tag}".'
    def _get_label_case(file_name):
        ## for lesion seg and 3 classes classification
        file_name = file_name.lower()
        if 'malignant' in file_name:
            return 1
        elif 'normal' in file_name:
            return 0
        elif 'benign' in file_name:
            return 2
        else:
            raise ValueError(f"Wrong file name: {file_name}")
    return torch.as_tensor(list(map(_get_label_case, file_names)), dtype=torch.long, device=device)
    
def get_label_case_from_filename_and_check_seg_labels(cfg, file_names, label_segs, device): # define classification label by file
    assert cfg.model.seg_classes in [3, 4], f'seg_classes should be 3 or 4 for dataset_tag "{cfg.data.dataset_tag}".'
    ## seg labels only have 3 classes, even if seg_classes is 4!!!
    def _get_label_case(file_name, label_seg):
        ## for lesion seg and 3 classes classification
        file_name = file_name.lower()
        if 'malignant' in file_name:
            # assert torch.any(label_seg == 2), f'For file "{file_name}", label_seg should have at least one voxel in class 2.'
            # return 1
            if torch.any(label_seg == 2):
                return 1  # if any voxel in class 2, then treat it as malignant
            else:
                return 0  # if no voxel in class 2, then treat it as normal
        elif 'normal' in file_name:
            assert torch.all(label_seg <= 1), f'For file "{file_name}", label_seg should have all voxels in class 0 or 1.'
            return 0
        elif 'benign' in file_name:
            # assert torch.any(label_seg == 2), f'For file "{file_name}", label_seg should have at least one voxel in class 2.'
            # return 2
            if torch.any(label_seg == 2):
                return 2  # if any voxel in class 2, then treat it as benign
            else:
                return 0  # if no voxel in class 2, then treat it as normal
        else:
            raise ValueError(f"Wrong file name: {file_name}")
    return torch.as_tensor(list(map(_get_label_case, file_names, label_segs)), dtype=torch.long, device=device)