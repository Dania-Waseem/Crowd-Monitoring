import collections
import torch.utils.data as data
import os
from PIL import Image
import numpy as np
import torch
from glob import glob
from torchvision import transforms
from torch.utils.data.dataloader import default_collate

import Dataset.dataprocessor as dp


class Collate_F():
    @staticmethod
    def train_collate(batch):
        batch = list(zip(*batch))
        images = torch.stack(batch[0], 0)
        chfs = torch.stack(batch[1], 0)
        return images, chfs

    @staticmethod
    def collate_fn_with_NoneType(batch):
        if isinstance(batch[0], collections.abc.Sequence):
            things = []
            transposed = zip(*batch)
            for i in transposed:
                flag = False
                for j in i:
                    if j is None:
                        flag = True
                        break
                if flag:
                    things.append(i)
                else:
                    try:
                        things.append(default_collate(i))
                    except RuntimeError as e:
                        if str(e).find('expects each tensor to be equal size') >= 0:
                            things.append(None)
                            continue
                        else:
                            raise e
            return things
        else:
            for i in batch:
                if i is None:
                    return batch
            return default_collate(batch)

    @staticmethod
    def collate_fn_for_Group_No_Dup(batch):
        things = []
        transposed = zip(*batch)
        for i in transposed:
            thing = []
            for j in i:
                thing.append(Collate_F.collate_fn_with_NoneType([j,]))
            things.append(thing)
        return things


class VideoCrowdData(data.Dataset):
    def __init__(self, img_path: str, mode: str, device: str = 'cuda', is_gray: bool = False,
                 img_size=None, with_roi=False, inner_aug_method=None, dilution_factor=1):
        '''

        Args:
            img_path ():
            mode (): 'train', 'val', or 'test'
            device ():
            is_gray ():
            dilution_factor: only keeps the frame 'dilution_factor' position after the previous frame, e.g. suppose each
                             sequence has frames 1~20, the dilution factor is 5, then only keeps the frame 1,6,11,16, and
                             the other is not used.
        '''
        self.img_to_frame_no = []
        self.sequence_max_frame = []
        self.video_frames = []
        self.img_to_sequence_no = []
        self.im_list = []

        suffix = '*.png' if is_gray else '*.jpg'
        sequences = sorted(os.listdir(img_path))
        for k in range(len(sequences)):
            i = sequences[k]
            sequence_frames = sorted(glob(os.path.join(os.path.join(img_path, i), suffix)))
            if dilution_factor != 1:
                sequence_frames = [sequence_frames[j] for j in range(0, len(sequence_frames), dilution_factor)]
            self.img_to_frame_no.extend(list(np.arange(1, len(sequence_frames) + 1)))
            self.sequence_max_frame.extend([len(sequence_frames) for i in range(len(sequence_frames))])
            self.img_to_sequence_no.extend([k for i in range(len(sequence_frames))])
            self.video_frames.append(len(sequence_frames))
            self.im_list.extend(sequence_frames)

        self.mode = mode
        self.device = device
        self.is_gray = is_gray
        self.img_size = img_size
        self.with_roi = with_roi
        self.aug_method = inner_aug_method

        if self.is_gray:
            self.transform = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        self.people_counts = []
        self.dealt_imgs = []
        self.dealt_dotmap = []
        self.dealt_roi = []

        for item in range(0, len(self.im_list)):
            img_path = self.im_list[item]
            dot_ann_path = os.path.join(os.path.join(os.path.dirname(img_path), 'gt_points'),
                                        os.path.basename(img_path).replace(suffix[1:], '.npy'))

            if self.is_gray:
                img = Image.open(img_path).convert('L')
            else:
                img = Image.open(img_path).convert('RGB')

            gt_data = np.load(dot_ann_path)
            if gt_data.shape[0] > 0:
                if gt_data.ndim == 1:
                    gt_data = np.expand_dims(gt_data[:2], axis=0)
                dot_ann = gt_data[:, :2]
            else:
                dot_ann = gt_data
            if with_roi:
                roi_path = os.path.join(os.path.join(os.path.dirname(img_path), 'roi'),
                                        os.path.basename(img_path).replace(suffix[1:], '.npy'))
                roi = np.load(roi_path)
            else:
                roi = None

            if (self.mode.lower().startswith('train') or roi is None) and self.img_size is not None:
                img, dot_ann, roi = dp.Image_dotmap_processing.resize(img, dot_ann, self.img_size, roi)
            elif not self.mode.lower().startswith('train') and img_path.lower().find('ucsd')>=0:
                s = (238, 158) if self.img_size is None else self.img_size
                img, dot_ann, roi = dp.Image_dotmap_processing.Resize_with_Roi_for_Test.UCSD(img, dot_ann, roi, s)
            elif not self.mode.lower().startswith('train') and img_path.lower().find('venice')>=0:
                s = (1280, 720) if self.img_size is None else self.img_size
                img, dot_ann, roi = dp.Image_dotmap_processing.Resize_with_Roi_for_Test.VENICE(img, dot_ann, roi, s)
            elif self.img_size is None:
                pass
            else:
                raise NotImplementedError

            self.process(img, dot_ann, roi)

    def process(self, img, dot_ann, roi=None):
        '''

        Args:
            img (PIL Image):  image
            gt_data (ndarray):  dotted_annotation with or without other information, the first line is x, second line is y
            roi: None or h*w 2D ndarray, focus area is 1, masked area is 0.

        Returns: deal with image and dotted_annotation, and put the dealt result into dealt_imgs/dealt_dotmap/people_count

        '''
        raise NotImplemented

    def __len__(self):
        return len(self.im_list)

    def __getitem__(self, item):
        if self.mode.lower().startswith('train'):
            ''' do two things, get img/dot_ann/roi from memory and then do augmentation (if applicable)'''
            img = self.dealt_imgs[item].to(device=self.device)
            dot_ann = self.dealt_dotmap[item]
            roi = self.dealt_roi[item]
            if roi is not None:
                roi = roi.to(device=self.device)
            if self.aug_method is not None:
                if type(dot_ann) is tuple or type(dot_ann) is list:
                    copy = []
                    copy.extend(list(dot_ann))
                    img, dot_ann, roi = self.aug_method.aug(img, copy, roi)
                else:
                    img, dot_ann, roi = self.aug_method.aug(img, dot_ann, roi)
            return img, dot_ann, roi
        else:
            img = self.dealt_imgs[item].to(device=self.device)
            dot_ann = self.dealt_dotmap[item]
            roi = self.dealt_roi[item]

            return img, dot_ann, roi, self.people_counts[item], self.im_list[item]


class VideoCrowdData_Harddish_Load(data.Dataset):
    def __init__(self, img_path: str, mode: str, device: str = 'cuda', is_gray: bool = False,
                 img_size=None, with_roi=False, aug_method=None, dilution_factor=1):
        '''

        Args:
            img_path ():
            mode (): 'train', 'val', or 'test'
            device ():
            is_gray ():
            dilution_factor: only keeps the frame 'dilution_factor' position after the previous frame, e.g. suppose each
                             sequence has frames 1~20, the dilution factor is 5, then only keeps the frame 1,6,11,16, and
                             the other is not used.
        '''
        self.img_to_frame_no = []
        self.sequence_max_frame = []
        self.img_to_sequence_no = []
        self.video_frames = []
        self.im_list = []

        self.suffix = '*.png' if is_gray else '*.jpg'
        sequences = sorted(os.listdir(img_path))
        for k in range(len(sequences)):
            i = sequences[k]
            sequence_frames = sorted(glob(os.path.join(os.path.join(img_path, i), self.suffix)))
            if dilution_factor != 1:
                sequence_frames = [sequence_frames[j] for j in range(0, len(sequence_frames), dilution_factor)]
            self.img_to_frame_no.extend(list(np.arange(1, len(sequence_frames) + 1)))
            self.sequence_max_frame.extend([len(sequence_frames) for i in range(len(sequence_frames))])
            self.img_to_sequence_no.extend([k for i in range(len(sequence_frames))])
            self.video_frames.append(len(sequence_frames))
            self.im_list.extend(sequence_frames)

        self.mode = mode
        self.device = device
        self.is_gray = is_gray
        self.img_size = img_size
        self.with_roi = with_roi
        self.aug_method = aug_method

        if self.is_gray:
            self.transform = transforms.Compose([
                transforms.Grayscale(3),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        self.people_counts = []
        self.dealt_imgs = []
        self.dealt_dotmap = []
        self.dealt_roi = []

        for item in range(0, len(self.im_list)):
            img_path = self.im_list[item]

            self.process(img_path)

    def process(self, img):
        '''

        Args:
            img (PIL Image):  image
            gt_data (ndarray):  dotted_annotation with or without other information

        Returns: deal with image and dotted_annotation, and put the dealt result into dealt_imgs/dealt_dotmap/people_count

        '''
        pass

    def __len__(self):
        return len(self.im_list)

    def __getitem__(self, item):
        if self.mode.lower().startswith('train'):
            img_path = self.im_list[item]
            dot_ann_path = os.path.join(os.path.join(os.path.dirname(img_path), 'gt_points'),
                                        os.path.basename(img_path).replace(self.suffix[1:], '.npy'))

            if self.is_gray:
                img = Image.open(img_path).convert('L')
            else:
                img = Image.open(img_path).convert('RGB')

            gt_data = np.load(dot_ann_path)
            if gt_data.shape[0] > 0:
                if gt_data.ndim == 1:
                    gt_data = np.expand_dims(gt_data[:2], axis=0)
                dot_ann = gt_data[:, :2]
            else:
                dot_ann = gt_data
            if self.with_roi:
                roi_path = os.path.join(os.path.join(os.path.dirname(img_path), 'roi'),
                                        os.path.basename(img_path).replace(self.suffix[1:], '.npy'))
                roi = np.load(roi_path)
            else:
                roi = None

            if self.img_size is not None:
                img, dot_ann, roi = dp.Image_dotmap_processing.resize(img, dot_ann, self.img_size, roi)

            # data augmentation
            if self.aug_method is not None:
                img, dot_ann, roi = self.aug_method.aug(img, dot_ann, roi, name=img_path)
                if roi is not None:
                    roi = np.ascontiguousarray(roi)
            img = self.transform(img)
            if roi is not None:
                roi = torch.from_numpy(roi)
            return img, dot_ann, roi
        else:
            img_path = self.im_list[item]
            dot_ann_path = os.path.join(os.path.join(os.path.dirname(img_path), 'gt_points'),
                                        os.path.basename(img_path).replace(self.suffix[1:], '.npy'))

            if self.is_gray:
                img = Image.open(img_path).convert('L')
            else:
                img = Image.open(img_path).convert('RGB')

            gt_data = np.load(dot_ann_path)
            if gt_data.shape[0] > 0:
                if gt_data.ndim == 1:
                    gt_data = np.expand_dims(gt_data[:2], axis=0)
                dot_ann = gt_data[:, :2]
            else:
                dot_ann = gt_data
            if self.with_roi:
                roi_path = os.path.join(os.path.join(os.path.dirname(img_path), 'roi'),
                                        os.path.basename(img_path).replace(self.suffix[1:], '.npy'))
                roi = np.load(roi_path)
            else:
                roi = None


            if roi is None and self.img_size is not None:
                img, dot_ann, roi = dp.Image_dotmap_processing.resize(img, dot_ann, self.img_size, roi)
            elif img_path.lower().find('ucsd')>=0:
                s = (238, 158) if self.img_size is None else self.img_size
                img, dot_ann, roi = dp.Image_dotmap_processing.Resize_with_Roi_for_Test.UCSD(img, dot_ann, roi, s)
            elif img_path.lower().find('venice')>=0:
                s = (1280, 720) if self.img_size is None else self.img_size
                img, dot_ann, roi = dp.Image_dotmap_processing.Resize_with_Roi_for_Test.VENICE(img, dot_ann, roi, s)
            elif self.img_size is None and roi is None:
                pass
            else:
                raise NotImplementedError


            img = self.transform(img)
            if type(dot_ann) is not tuple and type(dot_ann) is not list:
                people_counts = dot_ann.shape[0]
            else:
                # people_counts = []
                # for i in range(len(dot_ann)):
                #     people_counts.append(dot_ann[i].shape[0])
                raise NotImplementedError

            return img, dot_ann, roi, people_counts, self.im_list[item]



class ESTF_Group_No_Dup(VideoCrowdData):
    def __init__(self, img_path: str, mode: str, device: str = 'cuda', is_gray: bool = False,
                 img_size: tuple = None, with_roi=False, inner_aug_method=None, bandwidth: int = 8, sample_interval=8,
                 make_dms: bool = True, train_frame_interval=(5,), test_frame_interval=(5,), group_num=6,
                 use_start_offset: bool=True, dilution_factor=1):
        self.bandwidth = bandwidth
        self.sample_interval = sample_interval
        self.make_dms_onetime = make_dms
        self.train_frames_interval = train_frame_interval
        self.test_frames_interval = test_frame_interval
        self.group_num = group_num
        self.use_start_offset = use_start_offset

        self.seqs = []

        super().__init__(img_path, mode, device, is_gray, img_size, with_roi, inner_aug_method, dilution_factor)
        if self.mode.lower().startswith('train'):
            self.make_random_aranged_seqs(True)
        else:
            self.make_random_aranged_seqs(False)

    def process(self, img, dot_ann, roi=None):
        img = self.transform(img)
        if roi is not None and type(roi) is not list and type(roi) is not tuple:
            roi = torch.from_numpy(roi)
        if self.mode.lower().startswith('train'):
            if self.make_dms_onetime:
                dm = dp.Generating_data_from_dotted_annotation.construct_estf_density_map([img.shape[-1],img.shape[-2]], dot_ann, roi,
                                                                                          self.bandwidth,
                                                                                          self.sample_interval,
                                                                                          align=False)
                dot_ann = torch.from_numpy(dot_ann)
                dot_ann = [dm, dot_ann]
            else:
                dot_ann = torch.from_numpy(dot_ann)
        else:
            if type(dot_ann) is not tuple and type(dot_ann) is not list:
                self.people_counts.append(dot_ann.shape[0])
            else:
                dot_ann_c = []
                for i in range(len(dot_ann)):
                    dot_ann_c.append(dot_ann[i].shape[0])
                self.people_counts.append(dot_ann_c)

        self.dealt_imgs.append(img)
        self.dealt_dotmap.append(dot_ann)
        self.dealt_roi.append(roi)

    def make_random_aranged_seqs(self, randomized=True):
        index = 0
        self.seqs = []
        if self.mode.lower().startswith('train'):
            frame_interval = self.train_frames_interval[np.random.randint(len(self.train_frames_interval))]
        else:
            frame_interval = self.test_frames_interval[np.random.randint(len(self.test_frames_interval))]

        index_of_video = []
        index_of_group_in_video = []
        start_offset_in_video = []
        group_number = 0
        for i in range(len(self.video_frames)):
            # assert self.fi * self.group_num <= self.video_frames[i]
            if self.use_start_offset and randomized:
                # the random start offset makes each frame has the chance of being the first frame in a packaged sequence data (delivered to the network)
                offset_step = np.random.randint(min([self.group_num, self.video_frames[i] // frame_interval + 1]))
            else:
                offset_step = 0
            random_start_offset = offset_step * frame_interval
            left_frames = self.video_frames[i] - random_start_offset
            front_group_num = frame_interval if offset_step != 0 else 0

            # process the left frames to short sequences (delivered to the network)
            tail = left_frames % (frame_interval * self.group_num)
            if tail > frame_interval:
                group_num_of_video = left_frames // (frame_interval * self.group_num) * frame_interval + frame_interval
            else:
                group_num_of_video = left_frames // (frame_interval * self.group_num) * frame_interval + tail
            group_number += (group_num_of_video + front_group_num)
            index_of_video.extend([i for k in range(front_group_num + group_num_of_video)])
            index_of_group_in_video.extend([k for k in range(front_group_num + group_num_of_video)])
            start_offset_in_video.extend([offset_step for k in range(front_group_num + group_num_of_video)])

        if randomized:
            temp_shuffle = torch.randperm(group_number)
        else:
            temp_shuffle = torch.arange(0, group_number)
        for i in range(len(temp_shuffle)):
            group_index = index_of_group_in_video[temp_shuffle[i].item()]
            video_index = index_of_video[temp_shuffle[i].item()]
            start_offset = start_offset_in_video[temp_shuffle[i].item()]
            phase = group_index // frame_interval
            shift = group_index % frame_interval
            if start_offset > 0 and phase==0:
                start_in_video = shift
            elif start_offset == 0:
                start_in_video = phase * frame_interval * self.group_num + shift
            else:
                start_in_video = (phase-1) * frame_interval * self.group_num + shift + start_offset * frame_interval

            tik = 0
            for i in range(video_index):
                tik += self.video_frames[i]
            tik += start_in_video

            seq = []
            seq_len = start_offset if start_offset > 0 and phase == 0 else self.group_num
            for k in range(seq_len):
                if start_in_video + k * frame_interval < self.video_frames[video_index]:
                    index += 1
                    seq.append(tik + k * frame_interval)
                else:
                    break
            self.seqs.append(seq)
        assert index == super().__len__()

        return frame_interval

    def __len__(self):
        return len(self.seqs)


    def __getitem__(self, item):
        if self.mode.lower().startswith('train'):
            imgs = []
            dots = []
            rois = []
            for item_ in self.seqs[item]:
                corr_img, corr_dot_ann, corr_roi = super().__getitem__(item_)
                if not self.make_dms_onetime:
                    corr_dot_ann = dp.Generating_data_from_dotted_annotation.construct_estf_density_map([corr_img.shape[-1],corr_img.shape[-2]], corr_dot_ann.numpy(),
                                                                                                       corr_roi,
                                                                                                       self.bandwidth,
                                                                                                       self.sample_interval,
                                                                                                       align=False)
                else:
                    corr_dot_ann = corr_dot_ann[0]
                imgs.append(corr_img)
                dots.append(corr_dot_ann.to(device=self.device, dtype=corr_img.dtype))
                if corr_roi is not None:
                    rois.append(corr_roi)

            img = torch.stack(imgs, dim=0)   # 4-dim
            dot = torch.stack(dots, dim=0)   # 3-dim
            if len(rois)>0:
                roi = torch.stack(rois, dim=0)   # 3-dim
            else:
                roi = None

            if self.aug_method is not None:
                self.aug_method.reset()

            return img, dot, roi
        else:
            imgs = []
            dots = []
            rois = []
            counts = []
            names = []
            for item_ in self.seqs[item]:
                corr_img, corr_dot_ann, corr_roi, corr_count, corr_name = super().__getitem__(item_)

                imgs.append(corr_img)
                dots.append(corr_dot_ann)
                if corr_roi is not None:
                    rois.append(corr_roi)
                counts.append(corr_count)
                names.append(corr_name)

            img = torch.stack(imgs, dim=0)   # 4-dim
            if len(rois)>0:
                roi = rois
            else:
                roi = None
            return img, dots, counts, names, roi


class HESTF_Group_No_Dup(VideoCrowdData_Harddish_Load):
    def __init__(self, img_path: str, mode: str, device: str = 'cuda', is_gray: bool = False,
                 img_size: tuple = None, with_roi=False, aug_method=None, bandwidth: int = 8, sample_interval=8,
                 train_frame_interval=(5,), test_frame_interval=(5,), group_num=6, use_start_offset=True, dilution_factor=1):
        self.bandwidth = bandwidth
        self.sample_interval = sample_interval
        self.train_frames_interval = train_frame_interval
        self.test_frames_interval = test_frame_interval
        self.group_num = group_num
        self.use_start_offset = use_start_offset

        self.seqs = []

        super().__init__(img_path, mode, device, is_gray, img_size, with_roi, aug_method, dilution_factor)

        if self.mode.lower().startswith('train'):
            self.make_random_aranged_seqs(True)
        else:
            self.make_random_aranged_seqs(False)

    def make_random_aranged_seqs(self, randomized=True):
        index = 0
        self.seqs = []
        if self.mode.lower().startswith('train'):
            frame_interval = self.train_frames_interval[np.random.randint(len(self.train_frames_interval))]
        else:
            frame_interval = self.test_frames_interval[np.random.randint(len(self.test_frames_interval))]

        index_of_video = []
        index_of_group_in_video = []
        start_offset_in_video = []
        group_number = 0
        for i in range(len(self.video_frames)):
            # assert self.fi * self.group_num <= self.video_frames[i]
            if self.use_start_offset and randomized:
                # the random start offset makes each frame has the chance of being the first frame in a packaged sequence data (delivered to the network)
                offset_step = np.random.randint(min([self.group_num, self.video_frames[i] // frame_interval + 1]))
            else:
                offset_step = 0
            random_start_offset = offset_step * frame_interval
            left_frames = self.video_frames[i] - random_start_offset
            front_group_num = frame_interval if offset_step != 0 else 0

            # process the left frames to short sequences (delivered to the network)
            tail = left_frames % (frame_interval * self.group_num)
            if tail > frame_interval:
                group_num_of_video = left_frames // (frame_interval * self.group_num) * frame_interval + frame_interval
            else:
                group_num_of_video = left_frames // (frame_interval * self.group_num) * frame_interval + tail
            group_number += (group_num_of_video + front_group_num)
            index_of_video.extend([i for k in range(front_group_num + group_num_of_video)])
            index_of_group_in_video.extend([k for k in range(front_group_num + group_num_of_video)])
            start_offset_in_video.extend([offset_step for k in range(front_group_num + group_num_of_video)])

        if randomized:
            temp_shuffle = torch.randperm(group_number)
        else:
            temp_shuffle = torch.arange(0, group_number)
        for i in range(len(temp_shuffle)):
            group_index = index_of_group_in_video[temp_shuffle[i].item()]
            video_index = index_of_video[temp_shuffle[i].item()]
            start_offset = start_offset_in_video[temp_shuffle[i].item()]
            phase = group_index // frame_interval
            shift = group_index % frame_interval
            if start_offset > 0 and phase==0:
                start_in_video = shift
            elif start_offset == 0:
                start_in_video = phase * frame_interval * self.group_num + shift
            else:
                start_in_video = (phase-1) * frame_interval * self.group_num + shift + start_offset * frame_interval

            tik = 0
            for i in range(video_index):
                tik += self.video_frames[i]
            tik += start_in_video

            seq = []
            seq_len = start_offset if start_offset > 0 and phase == 0 else self.group_num
            for k in range(seq_len):
                if start_in_video + k * frame_interval < self.video_frames[video_index]:
                    index += 1
                    seq.append(tik + k * frame_interval)
                else:
                    break
            self.seqs.append(seq)
        assert index == super().__len__()

        return frame_interval

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, item):
        if self.mode.lower().startswith('train'):
            imgs = []
            dots = []
            rois = []
            try:
                for item_ in self.seqs[item]:
                    corr_img, corr_dot_ann, corr_roi = super().__getitem__(item_)
                    corr_dot_ann = dp.Generating_data_from_dotted_annotation.construct_estf_density_map([corr_img.shape[-1],corr_img.shape[-2]], corr_dot_ann,
                                                                                                           corr_roi,
                                                                                                           self.bandwidth,
                                                                                                           self.sample_interval,
                                                                                                           align=False)
                    imgs.append(corr_img)
                    dots.append(corr_dot_ann.to(dtype=corr_img.dtype))
                    if corr_roi is not None:
                        rois.append(corr_roi)

                img = torch.stack(imgs, dim=0)  # 4-dim
                dot = torch.stack(dots, dim=0)  # 3-dim
                if len(rois) > 0:
                    roi = torch.stack(rois, dim=0)  # 3-dim
                else:
                    roi = None

                if self.aug_method is not None:
                    self.aug_method.reset()

                return img, dot, roi
            except IndexError as e:
                print(str(e),item)
        else:
            imgs = []
            dots = []
            rois = []
            counts = []
            names = []
            for item_ in self.seqs[item]:
                corr_img, corr_dot_ann, corr_roi, corr_count, corr_name = super().__getitem__(item_)

                imgs.append(corr_img)
                dots.append(corr_dot_ann)
                if corr_roi is not None:
                    rois.append(corr_roi)
                counts.append(corr_count)
                names.append(corr_name)

            img = torch.stack(imgs, dim=0)   # 4-dim
            if len(rois)>0:
                roi = rois
            else:
                roi = None
            return img, dots, counts, names, roi




class IMG_Crowd_Data(VideoCrowdData):
    def __init__(self, img_path: str, mode: str, device: str = 'cuda', is_gray: bool = False,
                 img_size: tuple = None, with_roi=False, inner_aug_method=None, bandwidth: int = 8, sample_interval=8,
                 make_dms: bool=True, dilution_factor=1):
        self.bandwidth = bandwidth
        self.sample_interval = sample_interval
        self.make_dms_onetime = make_dms

        super().__init__(img_path, mode, device, is_gray, img_size, with_roi, inner_aug_method, dilution_factor)

    def process(self, img, dot_ann, roi=None):
        img = self.transform(img)
        if roi is not None and type(roi) is not list and type(roi) is not tuple:
            roi = torch.from_numpy(roi)
        if self.mode.lower().startswith('train'):
            if self.make_dms_onetime:
                dm = dp.Generating_data_from_dotted_annotation.construct_estf_density_map([img.shape[-1],img.shape[-2]], dot_ann, roi,
                                                                                          self.bandwidth,
                                                                                          self.sample_interval,
                                                                                          align=False)
                dot_ann = torch.from_numpy(dot_ann)
                dot_ann = [dm, dot_ann]
            else:
                dot_ann = torch.from_numpy(dot_ann)
        else:
            if type(dot_ann) is not tuple and type(dot_ann) is not list:
                self.people_counts.append(dot_ann.shape[0])
            else:
                dot_ann_c = []
                for i in range(len(dot_ann)):
                    dot_ann_c.append(dot_ann[i].shape[0])
                self.people_counts.append(dot_ann_c)

        self.dealt_imgs.append(img)
        self.dealt_dotmap.append(dot_ann)
        self.dealt_roi.append(roi)

    def __getitem__(self, item):
        if self.mode.lower().startswith('train'):
            img, dot_ann, roi = super().__getitem__(item)
            if not self.make_dms_onetime:
                dot_ann = dp.Generating_data_from_dotted_annotation.construct_estf_density_map([img.shape[-1],img.shape[-2]], dot_ann.numpy(), roi,
                                                                                               self.bandwidth,
                                                                                               self.sample_interval,
                                                                                               align=False)
            else:
                dot_ann = dot_ann[0]

            if self.aug_method is not None:
                self.aug_method.reset()

            return img, dot_ann.to(dtype=img.dtype), roi
        else:
            img, dot, roi, count, name = super().__getitem__(item)
            return img, dot, count, name, roi

class HIMG_Crowd_Data(VideoCrowdData_Harddish_Load):
    def __init__(self, img_path: str, mode: str, device: str = 'cuda', is_gray: bool = False,
                 img_size: tuple = None, with_roi=False, aug_method=None, bandwidth: int = 8, sample_interval=8,
                 dilution_factor = 1):
        self.bandwidth = bandwidth
        self.sample_interval = sample_interval

        super().__init__(img_path, mode, device, is_gray, img_size, with_roi, aug_method, dilution_factor)

    def __getitem__(self, item):
        if self.mode.lower().startswith('train'):
            img, dot_ann, roi = super().__getitem__(item)
            dot_ann = dp.Generating_data_from_dotted_annotation.construct_estf_density_map([img.shape[-1] // (self.sample_interval*2) * self.sample_interval*2, img.shape[-2] // (self.sample_interval*2) * self.sample_interval*2], dot_ann, roi,
                                                                                           self.bandwidth,
                                                                                           self.sample_interval,
                                                                                           align=False)

            if self.aug_method is not None:
                self.aug_method.reset()

            return img, dot_ann.to(dtype=img.dtype), roi
        else:
            img, dot, roi, count, name = super().__getitem__(item)
            return img, dot, count, name, roi

