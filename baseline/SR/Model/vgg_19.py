import torch.nn as nn
import torch.utils.model_zoo as model_zoo
import torch
from torch.nn import functional as F

model_urls = {
    'vgg19_no_BN': 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth',
    'vgg19_bn': 'https://github.com/wbshu/Crowd_Counting_in_the_Frequency_Domain/releases/download/v1/nwpu.pth'
}


def make_layers(cfg, batch_norm=False):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)


cfg = {
    'Baysian_Ma': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512],
    'Regular': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M']
}


class VGG_Baysian_Ma(nn.Module):
    def __init__(self, features, positive_restrict: bool = True):
        super(VGG_Baysian_Ma, self).__init__()
        self.features = features
        self.reg_layer = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1)
        )
        self.positive_restrict = positive_restrict

    def forward(self, x):
        x = self.features(x)
        x = F.upsample_bilinear(x, scale_factor=2)
        x = self.reg_layer(x)
        if self.positive_restrict:
            return torch.abs(x)
        else:
            return x


def vgg19(use_batch_norm, model_type, layers: str = 'Baysian_Ma', positive_restrict: bool = True,
          state_dict: str = None, feature_layer_only: bool = False):
    """VGG 19-layer model (configuration "E")
        model pre-trained on ImageNet
    """
    model = model_type(make_layers(cfg[layers], batch_norm=use_batch_norm), positive_restrict)
    if state_dict is None:
        if use_batch_norm:
            model.load_state_dict(model_zoo.load_url(model_urls['vgg19_bn'], 'Model/model_pretrain/checkpoints'),
                                  strict=False)
        else:
            model.load_state_dict(model_zoo.load_url(model_urls['vgg19_no_BN'], 'Model/model_pretrain/checkpoints'),
                                  strict=False)
        for j in model.reg_layer.modules():
            try:
                j.reset_parameters()
            except AttributeError as e:
                pass
    else:
        if state_dict.endswith('.pth'):
            model.load_state_dict(torch.load(state_dict))
        elif state_dict.endswith('.tar'):
            model.load_state_dict(torch.load(state_dict)['state_dict'])

        if feature_layer_only:
            for j in model.reg_layer.modules():
                try:
                    j.reset_parameters()
                except AttributeError as e:
                    pass

    return model




