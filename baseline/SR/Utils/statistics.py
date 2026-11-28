from glob import glob
import os
import torch
import numpy as np
from os.path import join
from Dataset import preprocessor as pp
from Dataset import dataprocessor as dp
from Dataset import datapath

class Tools():
    class Dataloader_Here():
        def __init__(self, dataset, mode, roi_together=False, img_size=None):
            path_prefix = datapath.img_folder_prefix(dataset)
            self.img_path = path_prefix + mode + '_data/'
            self.sequences = sorted(os.listdir(self.img_path))
            if dataset.lower() == 'ucsd':
                self.img_suffix = '*.png'
            else:
                self.img_suffix = '*.jpg'
            self.roi_together = roi_together
            self.img_size = img_size

        def __getitem__(self, item):
            if item>=len(self.sequences):
                raise StopIteration
            clip = self.sequences[item]
            name_lists = sorted(glob(join(join(self.img_path, clip), self.img_suffix)))
            img_lists = []
            dot_lists = []
            roi_lists = []
            for j in range(len(name_lists)):
                img, dot, roi = pp.Directory_path.get_data(name_lists[j], roi_together=self.roi_together)
                if self.img_size is not None:
                    img, dot, roi = dp.Image_dotmap_processing.resize(img, dot, self.img_size, roi)
                img_lists.append(img)
                dot_lists.append(dot)
                roi_lists.append(roi)

            return img_lists, dot_lists, roi_lists

    @staticmethod
    def fit_lambda(chf_step, chf_tik, Sw, ground_truth_bandwidth=8,
        max_iters=2000, lr=1e-2, print_every=200, device=None):
        """
        Fit Lambda by minimizing || (1 - exp(-w^T Lambda w)) * gaussian_kernel - Sw ||^2
        Inputs:
          - chf_step: integer, half-size of grid (grid spans [-chf_step, chf_step-1] in each axis)
          - chf_tik: frequency spacing scalar
          - Sw: empirical S(w) tensor with shape (2*chf_step, 2*chf_step) on device
          - ground_truth_bandwidth: gamma (scalar)
          - max_iters, lr: optimizer settings
        Returns:
          - Lambda (2x2 torch tensor)
          - A (2x2 factor such that Lambda = A @ A.T)
          - final_loss (float)
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # construct frequency plane grid: shape (H, W, 2)
        xs = torch.arange(-chf_step, chf_step, device=device).float() * chf_tik
        ys = torch.arange(-chf_step, chf_step, device=device).float() * chf_tik
        X, Y = torch.meshgrid(xs, ys, indexing='xy')  # shapes (H, W)
        plane = torch.stack([X, Y], dim=-1)  # (H, W, 2)
        H, W = plane.shape[:2]

        # gaussian kernel factor exp(-gamma^2 * |w|^2)
        gaussian_kernel_factor = torch.exp(- (plane * plane).sum(dim=2) * (ground_truth_bandwidth ** 2))

        # Ensure Sw is on device and same shape
        Sw = Sw.to(device=device)
        assert Sw.shape == (H, W), f"Sw shape {Sw.shape} incompatible with grid {(H,W)}"

        # parameterize Lambda = A @ A.T to ensure PSD; A is 2x2 unconstrained
        A = torch.nn.Parameter(torch.eye(2, device=device) * 0.5 + 0.1 * torch.randn(2,2, device=device))
        optimizer = torch.optim.Adam([A], lr=lr)

        # Precompute plane for vectorized quadratic form
        # We'll compute quad(w) = w^T Lambda w = || (A.T @ w) ||^2
        # Implementation: tmp = plane @ A  --> shape (H, W, 2), then quad = sum(tmp * tmp, dim=2)
        for it in range(1, max_iters+1):
            optimizer.zero_grad()
            # compute motion variance factor per frequency
            tmp = torch.einsum('hwk,kl->hwl', plane, A)  # plane @ A  => (H,W,2)
            quad = (tmp * tmp).sum(dim=2)  # (H,W)  equals w^T Lambda w

            motion_variance_factor = torch.exp(-quad)  # exp(- w^T Lambda w)

            theoretical_hw = (1.0 - motion_variance_factor) * gaussian_kernel_factor  # (H,W)

            # loss: Riemann sum approx -> elementwise squared error sum; optionally scale by grid cell area
            loss = torch.mean(((theoretical_hw - Sw) ** 2))  # MSE on grid (normalized)
            # add tiny regularizer to A to stabilize optimization
            loss = loss + 1e-6 * (A**2).sum()

            loss.backward()
            optimizer.step()

            # optional: clamp diag of Lambda or similar for stability (not required due to A parametrization)
            # if it % print_every == 0 or it == 1 or it == max_iters:
            #     print(f"[fit] iter {it:04d} loss {loss.item():.6e}")

        tmp = torch.einsum('hwk,kl->hwl', plane, A).detach()  # plane @ A  => (H,W,2)
        quad = (tmp * tmp).sum(dim=2)  # (H,W)  equals w^T Lambda w
        motion_variance_factor = torch.exp(-quad)  # exp(- w^T Lambda w)
        theoretical_hw = (1.0 - motion_variance_factor) * gaussian_kernel_factor  # (H,W)

        return A.detach(), theoretical_hw.detach(), gaussian_kernel_factor, plane

class Statistics():
    @staticmethod
    def get_chf_diff_normalized_var_map_from_train_data(dataset, img_size=None, frame_interval=(1,), bandwidth=8, chf_step=30, chf_tik=0.01, roi_together=False, mode='train', offset=0, strider=1):
        statistics = {}
        for j in frame_interval:
            statistics[j] = []

        dl = Tools.Dataloader_Here(dataset, mode, roi_together, img_size)

        for _, dot_lists, roi_lists in dl:
            temp_stat = {}
            for j in frame_interval:
                temp_stat[j] = []
            for k in statistics.keys():
                normalize_factor = 0
                for m in range(offset, len(dot_lists)-k, strider):
                    if roi_lists[m] is not None:
                        roi = roi_lists[m+k] * roi_lists[m]
                        dot_1 = dp.Data_Processing.dot_map_with_roi(dot_lists[m], roi)
                        dot_2 = dp.Data_Processing.dot_map_with_roi(dot_lists[m+k], roi)
                    else:
                        dot_1 = dot_lists[m]
                        dot_2 = dot_lists[m+k]
                    normalize_factor += len(dot_1)
                    temp_stat[k].append(dp.Generating_data_from_dotted_annotation.construct_characteristic_function(torch.from_numpy(dot_2.astype(np.float32)).cuda(), bandwidth, step=chf_step, step_length=chf_tik).cuda()-dp.Generating_data_from_dotted_annotation.construct_characteristic_function(torch.from_numpy(dot_1.astype(np.float32)).cuda(), bandwidth, step=chf_step, step_length=chf_tik).cuda())
                normalize_factor = normalize_factor / len(temp_stat[k])
                if normalize_factor == 0:
                    normalize_factor = 1
                temp_stat[k] = torch.stack(temp_stat[k])
                statistics[k].append(torch.mean(torch.norm(temp_stat[k],dim=-1)**2, dim=0)/normalize_factor)

        for i in statistics.keys():
            statistics[i] = torch.stack(statistics[i])
        return statistics

    @staticmethod
    def get_avg_normalized_var_map(dataset, img_size=None, frame_interval=(1,), bandwidth=8, chf_step=30, chf_tik=0.01, roi_together=False, mode='train', offset=0, strider=1):
        statistics = Statistics.get_chf_diff_normalized_var_map_from_train_data(dataset, img_size, frame_interval, bandwidth, chf_step, chf_tik, roi_together, mode, offset, strider)

        for i in statistics.keys():
            statistics[i] = torch.mean(statistics[i], dim=0)
            statistics[i] = Tools.fit_lambda(chf_step, chf_tik, statistics[i], bandwidth)[1]
        return statistics

    @staticmethod
    def get_statistical_boundary(dataset, crop_size, img_size=None, frame_interval=(1,), bandwidth=8, chf_step=30, chf_tik=0.01, roi_together=False, percentile: int=95, mode='train', offset=0, strider=1):
        '''

        :param dataset:
        :param img_size:
        :param frame_interval:
        :param bandwidth:
        :param chf_step:
        :param chf_tik:
        :param roi_together:
        :param percentile:  stat inside boundary have a proportion of "percentile".
        :return:
        '''
        statistics = Statistics.get_L1_distance_distribution(dataset, crop_size, img_size, frame_interval, bandwidth, chf_step, chf_tik, roi_together, mode, offset, strider)
        boundary = {}
        for i in statistics.keys():
            stat = statistics[i].cpu().numpy()
            boundary[i] = {'max': np.inf, 'min': np.percentile(stat, 0)-1e6}
            assert percentile <= 100
            boundary[i]['max'] = np.percentile(stat, percentile)
        return boundary

    @staticmethod
    def get_L1_distance_distribution(dataset, crop_size, img_size=None, frame_interval=(1,), bandwidth=8, chf_step=30, chf_tik=0.01, roi_together=False, mode='train', offset=0, strider=1):
        statistics = {}
        for j in frame_interval:
            statistics[j] = []

        dl = Tools.Dataloader_Here(dataset, mode, roi_together, img_size)

        for img_lists, dot_lists, roi_lists in dl:
            for k in statistics.keys():
                for m in range(offset, len(dot_lists) - k, strider):
                    if roi_lists[m] is not None:
                        roi = roi_lists[m + k] * roi_lists[m]
                        dot_1 = dp.Data_Processing.dot_map_with_roi(dot_lists[m], roi)
                        dot_2 = dp.Data_Processing.dot_map_with_roi(dot_lists[m + k], roi)
                    else:
                        dot_1 = dot_lists[m]
                        dot_2 = dot_lists[m + k]

                    # random crop
                    img = img_lists[m]
                    selectable_range = np.array(img.size) - np.array(crop_size)
                    assert (selectable_range >= 0).all()
                    left_up = np.random.rand(2) * selectable_range
                    right_down = left_up + crop_size
                    c_position = tuple(np.concatenate((left_up, right_down)))
                    dot_1 = dp.Image_dotmap_processing.crop(img_lists[m], dot_1, c_position)[1]
                    dot_2 = dp.Image_dotmap_processing.crop(img_lists[m+k], dot_2, c_position)[1]

                    # calculate L1 distance
                    diff_chf = dp.Generating_data_from_dotted_annotation.construct_characteristic_function(
                        torch.from_numpy(dot_2.astype(np.float32)).cuda(), bandwidth, step=chf_step,
                        step_length=chf_tik).cuda() - dp.Generating_data_from_dotted_annotation.construct_characteristic_function(
                        torch.from_numpy(dot_1.astype(np.float32)).cuda(), bandwidth, step=chf_step,
                        step_length=chf_tik).cuda()
                    statistics[k].append(torch.sum(torch.sum(torch.norm(diff_chf, dim=2), dim=[0, 1]) * chf_tik ** 2))

        for i in statistics.keys():
            statistics[i] = torch.stack(statistics[i])
        return statistics
