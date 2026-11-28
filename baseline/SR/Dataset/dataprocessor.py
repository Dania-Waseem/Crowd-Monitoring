import os
import numpy as np
import torch
from PIL import Image
import cv2
from scipy.ndimage import zoom
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter


class ImgTensor_dotTensor_processing():
    '''
    This class severs the purpose of speedup, we move the synchronous manipulations from (img,dot ndarray) pair to
    (img tensor, dot tensor) pair, so the gpu acceleration can be used because the manipulation can be completed on tensor
    directly.
    '''

    @staticmethod
    def crop(img_tensor, dot_tensor, crop_position, roi_tensor=None):
        '''
        It can serve the RGB and Gray image tensor.
        Args:
            img_tensor ():
            dot_tensor ():
            crop_position (4-int-tuple): image axis: (left, upper, right, lower) , img.crop(crop_position).ToTensor() ==
                                        crop(img.ToTensor(), dot_tensor, crop_position)[0]

        Returns: cropped image tensor together with its dot_tensor

        '''

        def crop_dot(dot_tensor, crop_position, downsample_ratio_x=0, downsample_ratio_y=0):
            if dot_tensor.shape[0] > 0:
                if dot_tensor.shape[1] == 2:
                    mask = (dot_tensor[:, 0] > crop_position[0]) & (dot_tensor[:, 0] < crop_position[2]) & (
                            dot_tensor[:, 1] > crop_position[1]) & (dot_tensor[:, 1] < crop_position[3])
                    dot_tensor = dot_tensor[mask] - torch.tensor(crop_position[0:2]).to(dtype=dot_tensor.dtype,
                                                                                        device=dot_tensor.device)
                else:
                    assert crop_position[1] % downsample_ratio_y == 0 and crop_position[
                        3] % downsample_ratio_y == 0 and crop_position[0] % downsample_ratio_x == 0 and crop_position[
                               2] % downsample_ratio_x == 0
                    dot_tensor = dot_tensor[
                                 int(crop_position[1] / downsample_ratio_y):int(crop_position[3] / downsample_ratio_y),
                                 int(crop_position[0] / downsample_ratio_x):int(crop_position[2] / downsample_ratio_x)]
            return dot_tensor

        assert (0 <= crop_position[0]) & (crop_position[0] < crop_position[2]) & (
                crop_position[2] <= img_tensor.size()[2]) & (0 <= crop_position[1]) & (
                       crop_position[1] < crop_position[3]) & (crop_position[3] <= img_tensor.size()[1])
        assert type(dot_tensor) is not tuple

        if type(dot_tensor) is list:
            dm = dot_tensor[0]
            dot = dot_tensor[1]
            assert img_tensor.shape[-1] % dm.shape[-1] == 0 and img_tensor.shape[-2] % dm.shape[-2] == 0
            downsample_ratio_x = int(img_tensor.shape[-1] / dm.shape[-1])
            downsample_ratio_y = int(img_tensor.shape[-2] / dm.shape[-2])
            dot_tensor[0] = crop_dot(dm, crop_position, downsample_ratio_x, downsample_ratio_y)
            dot_tensor[1] = crop_dot(dot, crop_position)
            # if dot_tensor[0].sum()>0.1:
            #     dot_tensor[0] = dot_tensor[0] * dot_tensor[1].shape[0] / dot_tensor[0].sum()
        else:
            dot_tensor = crop_dot(dot_tensor, crop_position)

        img_tensor = img_tensor[:, crop_position[1]:crop_position[3], crop_position[0]:crop_position[2]]
        if roi_tensor is not None:
            roi_tensor = roi_tensor[crop_position[1]:crop_position[3], crop_position[0]:crop_position[2]]

        return img_tensor, dot_tensor, roi_tensor

    @staticmethod
    def random_crop(img_tensor, dot_tensor, size, crop_mode, roi_tensor=None):
        '''
        random crop
        Args:
            img_tensor ():
            dot_tensor ():
            size (single value or 2-arraylike): crop size, single value: cropped to (size,size); 2-arraylike: cropped to
                                                 size (w,h).
            crop_mode (callable crop function):  crop function

        Returns: the image tensor and dotted_map tensor after random cropping
        '''
        selectable_range = np.array([img_tensor.shape[-1], img_tensor.shape[-2]]) - np.array(size)
        assert (selectable_range >= 0).all()
        assert type(dot_tensor) is not tuple
        left_up = np.floor(np.random.rand(2) * selectable_range).astype(int)
        if type(dot_tensor) is list:
            dm = dot_tensor[0]
            assert img_tensor.shape[-1] % dm.shape[-1] == 0 and img_tensor.shape[-2] % dm.shape[-2] == 0
            downsample_ratio_x = int(img_tensor.shape[-1] / dm.shape[-1])
            downsample_ratio_y = int(img_tensor.shape[-2] / dm.shape[-2])
            left_up[0] = int(int(left_up[0] / downsample_ratio_x) * downsample_ratio_x)
            left_up[1] = int(int(left_up[1] / downsample_ratio_y) * downsample_ratio_y)
        right_down = np.floor(left_up + size).astype(int)
        return crop_mode(img_tensor, dot_tensor, tuple(np.concatenate((left_up, right_down))), roi_tensor)

    @staticmethod
    def random_mirrow(img_tensor, dot_tensor, roi_tensor=None, prob=0.5):
        '''
        Random mirrow the image
        Args:
            img_tensor ():
            dot_tensor (n×2 tensor): first column x position, second column y position. In Image coordinates.

        Returns: random mirrowed image tensor and dot tensor.

        '''

        def h_flip_dm(img, dm):
            if dm.shape[0] > 0:
                if dm.shape[1] == 2:
                    dm[:, 0] = img.shape[-1] - dm[:, 0]
                else:
                    dm = torch.flip(dm, [-1])
            return dm

        if np.random.rand(1) < prob:
            img_tensor = torch.flip(img_tensor, [-1])

            assert type(dot_tensor) is not tuple
            if type(dot_tensor) is list:
                for i in range(len(dot_tensor)):
                    dot_tensor[i] = h_flip_dm(img_tensor, dot_tensor[i])
            else:
                dot_tensor = h_flip_dm(img_tensor, dot_tensor)

            if roi_tensor is not None:
                roi_tensor = torch.flip(roi_tensor, [-1])
        return img_tensor, dot_tensor, roi_tensor

    @staticmethod
    def random_mirrow_vertically(img_tensor, dot_tensor, roi_tensor=None, prob=0.5):
        def v_flip_dm(img, dm):
            if dm.shape[0] > 0:
                if dm.shape[1] == 2:
                    dm[:, 0] = img.shape[-2] - dm[:, 1]
                else:
                    dm = torch.flip(dm, [-2])
            return dm

        if np.random.rand(1) < prob:
            img_tensor = torch.flip(img_tensor, [-2])

            assert type(dot_tensor) is not tuple
            if type(dot_tensor) is list:
                for i in range(len(dot_tensor)):
                    dot_tensor[i] = v_flip_dm(img_tensor, dot_tensor[i])
            else:
                dot_tensor = v_flip_dm(img_tensor, dot_tensor)

            if roi_tensor is not None:
                roi_tensor = torch.flip(roi_tensor, [-2])
        return img_tensor, dot_tensor, roi_tensor


class Image_dotmap_processing():
    @staticmethod
    def roi_resize(roi, ratio, order=1, bool_value=True):
        if bool_value:
            if os.environ.get('SR_ROI_FIX', '0') == '1':
                # reproducibility fix: resize the mask as float and round; resizing the bool mask shrinks it
                return zoom(np.asarray(roi, dtype=np.float64), ratio, order=order) >= 0.5
            return zoom(roi, ratio, order=order).astype(np.bool_)
        else:
            return zoom(roi, ratio, order=order).astype(np.float32)

    @staticmethod
    def crop(img, dotted_map, crop_position=(0, 0, 512, 512), roi=None):
        '''
        General crop
        Args:
            img (Image): PIL Image
            dotted_map (n × 2 ndarray):
            crop_position (4-tuple): (left, upper, right, lower)
            roi (2d ndarray, have the same shape to the image): region of interset by boolean mask map.
        Returns: the image and dotted_map (and roi) after cropping

        '''
        crop_position = tuple(np.array(crop_position).astype(np.int_))
        img = img.crop(crop_position)
        if dotted_map.shape[0] > 0:
            mask = (dotted_map[:, 0] > crop_position[0]) & (dotted_map[:, 0] < crop_position[2]) & (
                    dotted_map[:, 1] > crop_position[1]) & (dotted_map[:, 1] < crop_position[3])
            dotted_map = dotted_map[mask]
            dotted_map[:, 0:2] = dotted_map[:, 0:2] - crop_position[0:2]
        if roi is not None:
            roi = roi[crop_position[1]:crop_position[3], crop_position[0]:crop_position[2]]

        return img, dotted_map, roi

    @staticmethod
    def random_crop(img, dotted_map, size, roi=None):
        '''
        random crop
        Args:
            img (Image): PIL Image
            dotted_map (n×2 ndarray): head position
            size (single value or 2-arraylike): crop size, single value: cropped to (size,size); 2-arraylike: cropped to
                                                 size (w,h).
            roi (2d ndarray, have the same shape to the image): region of interset by boolean mask map.

        Returns: the image and dotted_map after random cropping

        '''
        selectable_range = np.array(img.size) - np.array(size)
        assert (selectable_range >= 0).all()
        left_up = np.random.rand(2) * selectable_range
        right_down = left_up + size
        return Image_dotmap_processing.crop(img, dotted_map, tuple(np.concatenate((left_up, right_down))), roi)

    @staticmethod
    def resize(img, dotted_map, size=512, roi=None):
        '''
        Resize the image and dotted map
        Args:
            img (Image): PIL Image
            dotted_map ((n×2 ndarray): head position
            size (single value or 2-arraylike): resizing size, single value: resize to (size,size); 2-arraylike: resize
                                                to size (w,h)
            roi (np.ndarray): h*w 2D array.

        Returns: image and dotted map (or roi) after resizing

        '''
        size = np.array(size)
        ratio = size / np.array(img.size)
        if size.size == 1:
            image = img.resize((size, size))
            if roi is not None:
                roi = Image_dotmap_processing.roi_resize(roi, (size[0] / roi.shape[0], size[0] / roi.shape[1]))
        elif size.size == 2:
            image = img.resize(size)
            if roi is not None:
                roi = Image_dotmap_processing.roi_resize(roi, (size[1] / roi.shape[0], size[0] / roi.shape[1]))

        if dotted_map.shape[0] > 0:
            dotted_map = dotted_map * ratio

        return image, dotted_map, roi

    @staticmethod
    def random_mirrow(img, dotted_map, roi=None, prob=0.5):
        '''
        Random mirrow the image horizontally
        Args:
            img (Image): PIL Image
            dotted_map (ndarray): head position
            roi (if applicable): ROI in image

        Returns: random mirrowed image and dotted map

        '''
        w, h = img.size
        if np.random.rand(1) < prob:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if dotted_map.shape[0] > 0:
                dotted_map[:, 0] = w - dotted_map[:, 0]
            if roi is not None:
                roi = np.fliplr(roi)
        return img, dotted_map, roi

    @staticmethod
    def random_mirrow_vertically(img, dotted_map, roi=None, prob=0.5):
        '''
        Random mirrow the image horizontally
        Args:
            img (Image): PIL Image
            dotted_map (ndarray): head position
            roi (if applicable): ROI in image

        Returns: random mirrowed image and dotted map
        '''
        w, h = img.size
        if np.random.rand(1) < prob:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            if dotted_map.shape[0] > 0:
                dotted_map[:, 1] = h - dotted_map[:, 1]
            if roi is not None:
                roi = np.flipud(roi)
        return img, dotted_map, roi

    class Resize_with_Roi_for_Test():
        @staticmethod
        def VENICE(img, dotted_map, roi=None, size=512):
            size = np.array(size)
            if size.size == 1:
                size = np.array([size[0],size[0]])
            ratio = size / np.array(img.size)
            assert roi is not None
            roi_ = []

            if not (ratio == 1).all():
                img = img.resize(size)
                if roi is not None:
                    roi_ = [Image_dotmap_processing.roi_resize(roi, (
                            size[1] / roi.shape[0], size[0] / roi.shape[1]), 1),]

                if dotted_map.shape[0] > 0:
                    dots = Data_Processing.dot_map_with_roi(dotted_map * ratio,Image_dotmap_processing.roi_resize(roi, (
                            size[1] / roi.shape[0], size[0] / roi.shape[1]), 0))
                    # dots[0] = dots[0] * ratio
                    # dots[1] = dots[1] * ratio
                    # for i in range(0, 2):
                    #     dots.append(Data_Processing.dot_map_with_roi(dots[0], rois[i]))
                else:
                    dots = dotted_map
            else:
                dots = Data_Processing.dot_map_with_roi(dotted_map, roi.astype(bool))
                roi_ = [roi,]

            return img, dots, roi_

        @staticmethod
        def UCSD(img, dotted_map, roi=None, size=512):
            return Image_dotmap_processing.Resize_with_Roi_for_Test.VENICE(img, dotted_map, roi, size)


class Generating_data_from_dotted_annotation:
    @staticmethod
    def dot_ann_debug(dot_ann):
        '''

        :param dot_ann:  ndarray / tensor
        :return: n×2 ndarray / tensor
        '''
        if len(dot_ann.shape) == 1 and dot_ann.shape[0]!=0:
            dot_map = dot_ann[None,:]
            return dot_map
        return dot_ann


    @staticmethod
    def construct_characteristic_function(head_position, bandwidth, origin=0,
                                          step=50, step_length=0.01):
        '''

        discretized characteristic function

        Args:
            head_position (n×2 tensor): 2D tensor, the length of first dimension corresponds to the number of heads,
            each line corresponds to a head, the first column is the x coordinate, the second column is the y coordinate.

            bandwidth (1D tensor or single value): the bandwidth of each head's Gauss

            origin (1×2 tensor or single value): decide the origin of the image plane

            step (single integer): how many steps the c.f. span in the plane (originate in the origin and expand to
            4 directions, up, down, left, right)

            step_length (single value): the span of each step, the final presented domain of the c.f. is decided by step
            and step_length

        Returns: the c.f. values in the range [-step * step_length, step * step_length) × [-step * step_length, step * step_length)

        '''
        if head_position.shape[0] > 0:
            head_position = Generating_data_from_dotted_annotation.dot_ann_debug(head_position)
            gauss_mean = head_position - origin
            if not isinstance(bandwidth, (int, float)):
                bandwidth = torch.reshape(bandwidth, (1, 1, head_position.shape[0])).to(dtype=gauss_mean.dtype,
                                                                                        device=gauss_mean.device)
            plane = torch.cat(
                [torch.arange(-step, step).unsqueeze(0).expand(2 * step, 2 * step).unsqueeze(2) * step_length,
                 torch.arange(-step, step).unsqueeze(1).expand(2 * step, 2 * step).unsqueeze(2) * step_length],
                dim=2).to(device=gauss_mean.device)
            angle = torch.matmul(plane.to(dtype=gauss_mean.dtype), gauss_mean.t())
            length = torch.exp(-1 / 2 * (plane * plane).sum(dim=2, keepdim=True) * bandwidth ** 2)
            angle_real = torch.cos(angle)
            angle_img = torch.sin(angle)

            cf_real = (angle_real * length).sum(dim=2, keepdim=True)
            cf_img = (angle_img * length).sum(dim=2, keepdim=True)
            return torch.cat([cf_real, cf_img], dim=2).to(dtype=torch.float32)
        else:
            return torch.zeros(step * 2, step * 2, 2).to(dtype=torch.float32)

    @staticmethod
    def construct_chf_from_dm(density_map, bandwidth=0, sample_step=8, chf_step=30, chf_tik=0.01):
        x_axis = torch.linspace(sample_step / 2, density_map.shape[-1] * sample_step - sample_step / 2,
                                density_map.shape[-1])
        y_axis = torch.linspace(sample_step / 2, density_map.shape[-2] * sample_step - sample_step / 2,
                                density_map.shape[-2])
        sample_coordinates = torch.stack([torch.repeat_interleave(x_axis, len(y_axis)), y_axis.repeat(len(x_axis))],
                                         dim=0).to(dtype=density_map.dtype, device=density_map.device)

        plane = torch.cat(
            [torch.arange(-chf_step, chf_step).unsqueeze(0).expand(2 * chf_step,
                                                                             2 * chf_step).unsqueeze(
                2) * chf_tik,
             torch.arange(-chf_step, chf_step).unsqueeze(1).expand(2 * chf_step,
                                                                             2 * chf_step).unsqueeze(
                 2) * chf_tik],
            dim=2).to(dtype=density_map.dtype, device=density_map.device)
        angle = torch.matmul(plane, sample_coordinates)
        angle_real = torch.cos(angle)
        angle_img = torch.sin(angle)

        if bandwidth != 0:
            scale = torch.exp(-1 / 2 * (plane * plane).sum(dim=2, keepdim=True) * bandwidth ** 2)
        else:
            scale = 1

        real_template = angle_real * scale
        img_template = angle_img * scale

        multi_flag = True
        if len(density_map.shape) == 2:
            multi_flag = False
            density_map = density_map[None, None, :, :]
        elif len(density_map.shape) == 3:
            density_map = density_map[:, None, :, :]

        flatten_output = density_map.transpose(-1, -2).contiguous().view(density_map.shape[0], -1)
        chf_real = (real_template * flatten_output[:, None, None, :]).sum(dim=3, keepdim=True)
        chf_img = (img_template * flatten_output[:, None, None, :]).sum(dim=3, keepdim=True)
        chf = torch.cat([chf_real, chf_img], dim=3)

        if multi_flag:
            return chf
        else:
            return chf.squeeze()

    @staticmethod
    def construct_density_map(head_position, bandwidth, domain, scale=1, tik=1, origin=0):
        '''

        Args:
            head_position (n×2 2D tensor):  a 2D tensor, the number of first dimension is the number of heads,
                                        the first column is the x coordinates of the head, the second column is the
                                        y coordinates of the head.
            bandwidth (1D tensor or single value): the bandwidth of each head's Gauss
            domain (an array-like element composed of four values): 1st: start point of x axis,
                                        2nd: start point of y axis, 3rd: end point of x axis, 4th: end point of y axis
            scale (1×n 1D tensor or single value): scaling factor of each head_position's Gaussian
            tik (single value): length between two adjacent sample points in x or y axis.
            origin (1×2 tensor or single value): decide the origin of the image plane

        Returns: the density map with dimension 0 corresponding y axis and  dimension 1 corresponding x axis (to be same
                 with the image coordinate system)

        '''
        domainX = torch.arange(domain[0], domain[2], tik) + tik / 2
        domainY = torch.arange(domain[1], domain[3], tik) + tik / 2

        if head_position.shape[0] > 0:
            head_position = Generating_data_from_dotted_annotation.dot_ann_debug(head_position)
            gauss_mean = head_position - origin
            coordinates = torch.stack([torch.repeat_interleave(domainX, len(domainY)), domainY.repeat(len(domainX))],
                                      dim=0).t().to(dtype=gauss_mean.dtype, device=gauss_mean.device)

            if bandwidth == 0:
                bandwidth = 0.1
            if not isinstance(bandwidth, (int, float)):
                bandwidth = torch.reshape(bandwidth, (1, head_position.shape[0])).to(dtype=gauss_mean.dtype,
                                                                                     device=gauss_mean.device)

            try:
                inner_exp = -0.5 / bandwidth ** 2 * (
                        torch.sum(coordinates ** 2, dim=1, keepdim=True) - 2 * torch.matmul(
                    coordinates, gauss_mean.t()) + torch.sum(gauss_mean.t() ** 2, dim=0, keepdim=True))

                result = 1 / (2 * np.pi * bandwidth ** 2) * torch.exp(inner_exp) * scale
            except RuntimeError as e:
                print(str(e))
                if 'CUDA' in str(e):
                    torch.cuda.empty_cache()
                    coordinates = coordinates.to(device='cpu')
                    gauss_mean = gauss_mean.to(device='cpu')
                    if not isinstance(bandwidth, (int, float)):
                        bandwidth = bandwidth.to(device='cpu')
                    if isinstance(scale, torch.Tensor):
                        scale = scale.to(device='cpu')
                    inner_exp = -0.5 / bandwidth ** 2 * (
                            torch.sum(coordinates ** 2, dim=1, keepdim=True) - 2 * torch.matmul(
                        coordinates, gauss_mean.t()) + torch.sum(gauss_mean.t() ** 2, dim=0, keepdim=True))
                    result = 1 / (2 * np.pi * bandwidth ** 2) * torch.exp(inner_exp) * scale
            result = result.sum(dim=1).reshape((len(domainX), len(domainY))).t()
        else:
            result = torch.zeros(len(domainY), len(domainX))

        return result

    @staticmethod
    def construct_estf_density_map(img_size, dot_ann, roi=None, bandwidth=8, sample_interval=8, align=False):
        '''
        :param img_size: [w, h] or (w,h).
        :param dot_ann: ndarray
        :param roi:  tensor
        :param bandwidth:
        :param sample_interval:
        :param align:
        :return: tensor
        '''
        assert img_size[0] % sample_interval == 0 and img_size[1] % sample_interval == 0
        dot_ann = Generating_data_from_dotted_annotation.dot_ann_debug(dot_ann)
        if dot_ann.shape[0] == 0:
            k = torch.zeros([int(img_size[1] / sample_interval), int(img_size[0] / sample_interval)])
        else:
            k = np.zeros([img_size[1], img_size[0]])
            index = dot_ann.astype(np.int_)
            index[:, 0] = np.clip(index[:, 0], 0, k.shape[1] - 1)
            index[:, 1] = np.clip(index[:, 1], 0, k.shape[0] - 1)
            k[index[:, 1], index[:, 0]] = 1
            k = gaussian_filter(k, bandwidth, mode='constant')
            k = cv2.resize(k, (int(k.shape[1] / sample_interval), int(k.shape[0] / sample_interval)),
                           interpolation=cv2.INTER_CUBIC) * sample_interval ** 2
            k = torch.from_numpy(k)
            if roi is not None:
                k = Data_Processing.density_map_with_roi(k, sample_interval, roi)[0, 0]
            if align:
                if roi is not None:
                    dot_ann = Data_Processing.dot_map_with_roi(dot_ann, roi.numpy())
                k = k * len(dot_ann) / k.sum()
        return k


class Data_Processing():
    @staticmethod
    def cal_new_size(im_h, im_w, min_size, max_size):
        if im_h < im_w:
            if im_h < min_size:
                ratio = 1.0 * min_size / im_h
                im_h = min_size
                im_w = round(im_w * ratio)
            elif im_h > max_size:
                ratio = 1.0 * max_size / im_h
                im_h = max_size
                im_w = round(im_w * ratio)
            else:
                ratio = 1.0
        else:
            if im_w < min_size:
                ratio = 1.0 * min_size / im_w
                im_w = min_size
                im_h = round(im_h * ratio)
            elif im_w > max_size:
                ratio = 1.0 * max_size / im_w
                im_w = max_size
                im_h = round(im_h * ratio)
            else:
                ratio = 1.0
        return im_h, im_w, ratio

    @staticmethod
    def longer_size_scale_ratio(w, h, thresholds: list or tuple, scales: list or tuple):
        def get_ratio(origin, i):
            if scales[i] == 'u':
                return thresholds[i] / origin
            elif scales[i] == 'd':
                return thresholds[i - 1] / origin
            elif scales[i] is None:
                return 1
            else:
                return scales[i]

        longer_side_length = max([w, h])
        ratio = 1
        for i in range(len(thresholds)):
            if longer_side_length <= thresholds[i]:
                ratio = get_ratio(longer_side_length, i)
                break
        return ratio

    @staticmethod
    def shorter_longer_division_size_ratio(w, h, longer_threshold: list or tuple, longer_scales: list or tuple,
                                           shorter_length_min=0, shorter_length_max=np.inf, size_division=1):
        h, w, ratio1 = Data_Processing.cal_new_size(h, w, shorter_length_min, shorter_length_max)
        ratio2 = Data_Processing.longer_size_scale_ratio(w, h, longer_threshold, longer_scales)
        if size_division == 1 and ratio2 != 1:
            w, h = [int(ratio2 * w), int(ratio2 * h)]
        elif ratio2 != 1 or size_division != 1:
            w, h = [int(round(ratio2 * w / size_division) * size_division),
                    int(round(ratio2 * h / size_division) * size_division)]
        return w, h

    @staticmethod
    def density_map_with_roi(density_map, sample_interval, roi):
        '''

        :param density_map: discretization density map, tensor
        :param sample_interval: downsample_ratio, must be even number
        :param roi: tensor
        :return: four dimension in shape, [batch_size, # of feature maps, y dim, x dim]
        '''
        assert sample_interval % 2 == 0
        if len(density_map.shape) == 2:
            density_map = density_map[None, None, :, :]
        else:
            assert len(density_map.shape) == 4
        if len(roi.shape) == 3:
            roi = roi[:, None, :, :]
        c = F.conv_transpose2d(density_map,
                               torch.ones(1, 1, 1, 1).to(dtype=density_map.dtype, device=density_map.device),
                               stride=sample_interval)
        c = F.pad(c, [int(sample_interval / 2), int(sample_interval / 2) - 1, int(sample_interval / 2),
                      int(sample_interval / 2) - 1])
        c = c * roi.to(device=c.device, dtype=c.dtype)
        c = F.max_pool2d(c, sample_interval)
        return c

    @staticmethod
    def dot_map_with_roi(dot_map, roi):
        '''

        :param dot_map: n*2 ndarray
        :param roi:
        :return:
        '''
        if dot_map.shape[0] != 0:
            if dot_map.ndim == 1:
                dot_map = np.expand_dims(dot_map[:2], axis=0)
            dot_map = dot_map[:, :2].astype(np.int_)
            dot_map[:, 0] = np.clip(dot_map[:, 0], 0, roi.shape[1] - 1)
            dot_map[:, 1] = np.clip(dot_map[:, 1], 0, roi.shape[0] - 1)
            dot_map = dot_map[roi[dot_map[:, 1], dot_map[:, 0]].astype(bool)]
        return dot_map

    class DM_with_Roi_for_Test():
        @staticmethod
        def UCSD(density_map, sample_interval, roi):
            dm = Data_Processing.density_map_with_roi(density_map, sample_interval, roi)
            return dm

        @staticmethod
        def VENICE(density_map, sample_interval, roi):
            temp_dm = density_map.squeeze().cpu().numpy()
            rois_ = roi.squeeze().numpy()
            dm = torch.from_numpy(temp_dm * Image_dotmap_processing.roi_resize(rois_, (
                density_map.shape[-2] / rois_.shape[0], density_map.shape[-1] / rois_.shape[1])))
            return dm


