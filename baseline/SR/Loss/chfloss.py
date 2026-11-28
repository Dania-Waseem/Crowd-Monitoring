from torch import nn
import torch
import numpy as np

class V_Chf_L2(nn.Module):
    def __init__(self, chf_step: int, chf_tik: float, sample_step: float, bandwidth=0):
        '''

        Args:
            chf_step (single integer): how many steps the c.f. span in the plane (originate in the origin and expand to
            4 directions, up, down, left, right)

            chf_tik (single value): the span of each step, the final presented domain of the c.f. is decided by step×tik

            sample_step (single value): the sampling interval of the image plane. DNN outputs corresponds to the discrete
                                        sample in the image plane.
            bandwidth (single value): the bandwidth of the Gaussian used for approximating the density map. this is the
                                      loss bandwidth.

        '''
        super().__init__()
        self.chf_step = chf_step
        self.chf_tik = chf_tik
        self.sample_step = sample_step
        self.bandwidth = bandwidth

        self.plane_shape = None
        self.real_template = None
        self.img_template = None

    def make_template(self, dnn_output: torch.Tensor):
        x_axis = torch.linspace(self.sample_step / 2, dnn_output.shape[-1] * self.sample_step - self.sample_step / 2,
                                dnn_output.shape[-1])
        y_axis = torch.linspace(self.sample_step / 2, dnn_output.shape[-2] * self.sample_step - self.sample_step / 2,
                                dnn_output.shape[-2])
        sample_coordinates = torch.stack([torch.repeat_interleave(x_axis, len(y_axis)), y_axis.repeat(len(x_axis))],
                                         dim=0).to(dtype=dnn_output.dtype, device=dnn_output.device)

        plane = torch.cat(
            [torch.arange(-self.chf_step, self.chf_step).unsqueeze(0).expand(2 * self.chf_step,
                                                                             2 * self.chf_step).unsqueeze(
                2) * self.chf_tik,
             torch.arange(-self.chf_step, self.chf_step).unsqueeze(1).expand(2 * self.chf_step,
                                                                             2 * self.chf_step).unsqueeze(
                 2) * self.chf_tik],
            dim=2).to(dtype=dnn_output.dtype, device=dnn_output.device)
        angle = torch.matmul(plane, sample_coordinates)
        angle_real = torch.cos(angle)
        angle_img = torch.sin(angle)

        if self.bandwidth != 0:
            scale = torch.exp(-1 / 2 * (plane * plane).sum(dim=2, keepdim=True) * self.bandwidth ** 2)
        else:
            scale = 1

        self.real_template = angle_real * scale
        self.img_template = angle_img * scale

    def forward(self, dnn_output: torch.Tensor, gt: torch.Tensor, epoch=0):
        if dnn_output.shape != self.plane_shape:
            self.make_template(dnn_output)
            self.plane_shape = dnn_output.shape

        if len(gt.shape) == 2:
            gt = gt[None, None, :, :]
        if len(dnn_output.shape) == 2:
            dnn_output = dnn_output[None, None, :, :]

        gt += 1e-20
        dnn_output += 1e-20

        flatten_gt = gt.transpose(-1, -2).contiguous().view(dnn_output.shape[0], -1).to(
            device=self.real_template.device, dtype=self.real_template.dtype)
        gt_real = (self.real_template * flatten_gt[:, None, None, :]).sum(dim=3, keepdim=True)
        gt_img = (self.img_template * flatten_gt[:, None, None, :]).sum(dim=3, keepdim=True)
        chf = torch.cat([gt_real, gt_img], dim=3)

        flatten_output = dnn_output.transpose(-1, -2).contiguous().view(dnn_output.shape[0], -1)
        chf_real = (self.real_template * flatten_output[:, None, None, :]).sum(dim=3, keepdim=True)
        chf_img = (self.img_template * flatten_output[:, None, None, :]).sum(dim=3, keepdim=True)
        derived_chf = torch.cat([chf_real, chf_img], dim=3).to(dtype=chf.dtype, device=chf.device)

        loss = torch.sum(torch.norm((derived_chf - chf).view(chf.shape[0], -1), dim=1) * self.chf_tik)

        return loss / chf.shape[0]

class V_Chf_reg(nn.Module):
    def __init__(self, chf_step: int, chf_tik: float, sample_step: float, bandwidth, boundary, var_kernel):
        '''

        Args:
            chf_step (single integer): how many steps the c.f. span in the plane (originate in the origin and expand to
            4 directions, up, down, left, right)

            chf_tik (single value): the span of each step, the final presented domain of the c.f. is decided by step×tik

            sample_step (single value): the sampling interval of the image plane. DNN outputs corresponds to the discrete
                                        sample in the image plane.
            bandwidth (single value): the bandwidth of the Gaussian used for approximating the density map. this is the
                                      loss bandwidth.

        '''
        super().__init__()
        self.chf_step = chf_step
        self.chf_tik = chf_tik
        self.sample_step = sample_step
        self.bandwidth = bandwidth
        self.h_r = var_kernel.to(device='cuda' if torch.cuda.is_available() else 'cpu')

        self.plane_shape = None
        self.scale = None
        self.real_template = None
        self.img_template = None
        self.boundary = boundary
        if len(self.boundary.keys()) == 1:
            self.interval = list(self.boundary.keys())[0]
        else:
            raise NotImplementedError

    def make_template(self, dnn_output: torch.Tensor):
        x_axis = torch.linspace(self.sample_step / 2, dnn_output.shape[-1] * self.sample_step - self.sample_step / 2,
                                dnn_output.shape[-1])
        y_axis = torch.linspace(self.sample_step / 2, dnn_output.shape[-2] * self.sample_step - self.sample_step / 2,
                                dnn_output.shape[-2])
        sample_coordinates = torch.stack([torch.repeat_interleave(x_axis, len(y_axis)), y_axis.repeat(len(x_axis))],
                                         dim=0).to(dtype=dnn_output.dtype, device=dnn_output.device)

        plane = torch.cat(
            [torch.arange(-self.chf_step, self.chf_step).unsqueeze(0).expand(2 * self.chf_step,
                                                                             2 * self.chf_step).unsqueeze(
                2) * self.chf_tik,
             torch.arange(-self.chf_step, self.chf_step).unsqueeze(1).expand(2 * self.chf_step,
                                                                             2 * self.chf_step).unsqueeze(
                 2) * self.chf_tik],
            dim=2).to(dtype=dnn_output.dtype, device=dnn_output.device)
        angle = torch.matmul(plane, sample_coordinates)
        angle_real = torch.cos(angle)
        angle_img = torch.sin(angle)

        if self.bandwidth != 0:
            self.scale = torch.exp(-1 / 2 * (plane * plane).sum(dim=2, keepdim=True) * self.bandwidth ** 2)
        else:
            self.scale = 1

        self.real_template = angle_real * self.scale
        self.img_template = angle_img * self.scale

    def forward(self, dnn_output: torch.Tensor, gt, epoch=0):
        if dnn_output.shape != self.plane_shape:
            self.make_template(dnn_output)
            self.plane_shape = dnn_output.shape

        assert len(dnn_output) % 2==0
        pre = dnn_output[[i*2 for i in range(len(dnn_output)//2)]]
        post = dnn_output[[i*2+1 for i in range(len(dnn_output)//2)]]
        dnn_output = post - pre

        boundary_used = self.boundary[self.interval]
        max_boundary = boundary_used['max'].astype(np.float32)
        dnn_output += 1e-20

        flatten_output = dnn_output.transpose(-1, -2).contiguous().view(dnn_output.shape[0], -1)
        chf_real = (self.real_template * flatten_output[:, None, None, :]).sum(dim=3, keepdim=True)
        chf_img = (self.img_template * flatten_output[:, None, None, :]).sum(dim=3, keepdim=True)
        derived_chf = torch.cat([chf_real, chf_img], dim=3)

        # create loss mask
        loss = torch.sum(torch.norm(derived_chf, dim=3), dim=[1, 2]) * self.chf_tik ** 2
        loss_ = loss.detach()
        loss_mask = torch.relu(torch.sign(loss_ - max_boundary))

        # calculate loss
        pre_pd_count = torch.sum(torch.abs(pre).view(pre.shape[0], -1), dim=-1).detach()
        post_pd_count = torch.sum(torch.abs(post).view(post.shape[0], -1), dim=-1).detach()
        people_count = torch.minimum(pre_pd_count, post_pd_count)
        if type(self.scale) is not int:
            scale = self.scale.reshape(self.h_r.shape[0], self.h_r.shape[1])
        else:
            scale = self.scale
        var = (scale ** 2 * self.h_r).unsqueeze(0) * people_count.unsqueeze(-1).unsqueeze(-1)
        loss = torch.sum(loss_mask * (torch.norm((derived_chf/torch.sqrt(var + 1).unsqueeze(-1)).view(derived_chf.shape[0], -1), dim=1) * self.chf_tik))

        return loss / dnn_output.shape[0]

class V_reg_comp(nn.Module):
    def __init__(self, main_loss, reg_loss, coeff):
        super().__init__()
        self.main_loss = main_loss
        self.reg_loss = reg_loss
        self.coeff = coeff # turn to percentile

    def forward(self, dnn_output, gt, epoch=0):
        return self.main_loss(dnn_output, gt, epoch) + self.coeff * self.reg_loss(dnn_output, gt, epoch)


