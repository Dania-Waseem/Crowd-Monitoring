import numpy as np
from Dataset import dataprocessor as dp


class V_Data_Aug():
    def __init__(self,low_bound,upper_bound,aug_list,c_prob=1.1):
        self.low_bound = low_bound
        self.upper_bound = upper_bound
        self.c_prob = c_prob
        if aug_list is not None:
            with open(aug_list, 'r') as f:
                self.aug_list = f.readlines()
            for i in range(len(self.aug_list)):
                self.aug_list[i] = self.aug_list[i].replace('\r', '').replace('\n', '')
        else:
            self.aug_list = None
        self.fixed_random_status = False
        self.ratio = None
    def aug(self, *args, name=None):
        pass
    def fix_inner_status(self, on: bool):
        if on:
            self.fixed_random_status = True
        else:
            self.fixed_random_status = False

    def reset(self):
        if not self.fixed_random_status:
            self.ratio = None

class V_Composite_Aug():
    def __init__(self,augmentors):
        self.augmentors = augmentors

    def aug(self, *args, name=None):
        for auger in self.augmentors.values():
            try:
                args = auger.aug(*args, name=name)
            except TypeError as e:
                args = auger.aug(*args)
        return args

    def fix_inner_status(self, on:bool):
        for auger in self.augmentors.values():
            auger.fix_inner_status(on)

    def reset(self):
        for auger in self.augmentors.values():
            auger.reset()

    def get_augmentor(self, i):
        return self.augmentors[i]


class V_RCrop_Aug(V_Data_Aug):
    def __init__(self, crop_size, aug_list=None):
        super(V_RCrop_Aug, self).__init__(0,np.inf,aug_list)
        self.crop_size = crop_size

    def aug(self, *args, name=None):
        img = args[0]
        dot_ann = args[1]
        roi = args[2]
        if self.aug_list is None or name in self.aug_list:
            if self.ratio is None:
                selectable_range = np.array(img.size) - np.array(self.crop_size)
                assert (selectable_range >= 0).all()
                left_up = np.random.rand(2) * selectable_range
                right_down = left_up + self.crop_size
                self.ratio = tuple(np.concatenate((left_up, right_down)))
            args = dp.Image_dotmap_processing.crop(img, dot_ann, self.ratio, roi)
        return args

class V_RHFlip_Aug(V_Data_Aug):
    def __init__(self, aug_list=None):
        super(V_RHFlip_Aug, self).__init__(0, np.inf, aug_list)

    def aug(self, *args, name=None):
        img = args[0]
        dot_ann = args[1]
        roi = args[2]
        if self.aug_list is None or name in self.aug_list:
            if self.ratio is None:
                self.ratio = np.random.rand(1) < 0.5
            if self.ratio:
                args = dp.Image_dotmap_processing.random_mirrow(img, dot_ann, roi, 1.1)
        return args

class V_RVFlip_Aug(V_Data_Aug):
    def __init__(self, aug_list=None):
        super(V_RVFlip_Aug, self).__init__(0, np.inf, aug_list)

    def aug(self, *args, name=None):
        img = args[0]
        dot_ann = args[1]
        roi = args[2]
        if self.aug_list is None or name in self.aug_list:
            if self.ratio is None:
                self.ratio = np.random.rand(1) < 0.5
            if self.ratio:
                args = dp.Image_dotmap_processing.random_mirrow_vertically(img, dot_ann, roi, 1.1)
        return args


class V_Inner_Data_Aug():
    def __init__(self):
        self.random_status = None
        self.fixed_random_status = False

    def aug(self, *args):
        pass

    def fix_inner_status(self, on: bool):
        if on:
            self.fixed_random_status = True
        else:
            self.fixed_random_status = False

    def reset(self):
        if not self.fixed_random_status:
            self.random_status = None

class VI_RCrop_Aug(V_Inner_Data_Aug):
    def __init__(self, crop_size):
        super().__init__()
        self.crop_size = crop_size

    def aug(self, *args):
        img = args[0]
        dot_ann = args[1]
        roi = args[2]
        if self.random_status is None:
            selectable_range = np.array([img.shape[-1], img.shape[-2]]) - np.array(self.crop_size)
            assert (selectable_range >= 0).all()
            left_up = np.floor(np.random.rand(2) * selectable_range).astype(int)

            if type(dot_ann) is list:
                dm = dot_ann[0]
                assert img.shape[-1] % dm.shape[-1] == 0 and img.shape[-2] % dm.shape[-2] == 0
                downsample_ratio_x = int(img.shape[-1] / dm.shape[-1])
                downsample_ratio_y = int(img.shape[-2] / dm.shape[-2])
                temp_csize = np.array(self.crop_size)
                try:
                    if len(temp_csize) == 2:
                        assert self.crop_size[0] % downsample_ratio_x == 0 and self.crop_size[1] % downsample_ratio_y == 0
                except TypeError as e:
                    if 'unsized object' in str(e):
                        assert self.crop_size % downsample_ratio_x == 0 and self.crop_size % downsample_ratio_y == 0
                    else:
                        raise e
                left_up[0] = int(int(left_up[0] / downsample_ratio_x) * downsample_ratio_x)
                left_up[1] = int(int(left_up[1] / downsample_ratio_y) * downsample_ratio_y)

            right_down = np.floor(left_up + self.crop_size).astype(int)
            self.random_status = tuple(np.concatenate((left_up, right_down)))

        args = dp.ImgTensor_dotTensor_processing.crop(img, dot_ann, self.random_status, roi)
        return args

class VI_RHFlip_Aug(V_Inner_Data_Aug):
    def aug(self, *args):
        img = args[0]
        dot_ann = args[1]
        roi = args[2]
        if self.random_status is None:
            self.random_status = np.random.rand(1) < 0.5
        if self.random_status:
            args = dp.ImgTensor_dotTensor_processing.random_mirrow(img, dot_ann, roi, 1.1)
        return args

class VI_RVFlip_Aug(V_Inner_Data_Aug):
    def aug(self, *args):
        img = args[0]
        dot_ann = args[1]
        roi = args[2]
        if self.random_status is None:
            self.random_status = np.random.rand(1) < 0.5
        if self.random_status:
            args = dp.ImgTensor_dotTensor_processing.random_mirrow_vertically(img, dot_ann, roi, 1.1)
        return args
