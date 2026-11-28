import torch
from Utils import metric_measure
from Dataset import dataprocessor as dp
import numpy as np
from Dataset import dataloader as dl


class Val_Functions():
    '''
    the first two return items of these functions must be 'best_mae, best_mse'
    '''

    @staticmethod
    def frame_output_dealing(trigger, sample_interval):
        '''
        :param trigger: the dict storing those outputs for the frame
        :param sample_interval: zooming strider
        :return:
        '''
        mae = 0
        mse = 0

        for i in trigger.keys():
            prev_flow = trigger[i]['dm']                    # using the mean of the multioutput as the final prediction ouput of the frame
            roi = trigger[i]['roi']
            target = trigger[i]['target']
            if i.lower().find('ucsd') >= 0 and roi is not None:
                pds = torch.sum(dp.Data_Processing.DM_with_Roi_for_Test.UCSD(prev_flow, sample_interval, roi)).item()
            elif i.lower().find('venice') >= 0 and roi is not None:
                pds = torch.sum(dp.Data_Processing.DM_with_Roi_for_Test.VENICE(prev_flow, sample_interval, roi)).item()
            else:
                pds = torch.sum(prev_flow).item()

            mae += abs(pds-target[0].item())
            mse += (pds-target[0].item()) ** 2

        return mae/len(trigger.keys()), np.sqrt(mse/len(trigger.keys()))

    @staticmethod
    def frame_output_storing(i, pred_dm, target, name, roi, trigger):
        '''

        :param i: batch index
        :param pred_dm: output for the frame
        :param target: the gt count of the frame
        :param name: the frame name
        :param roi: the roi of the frame
        :param trigger:  the dict storing those information for each frame.
        '''
        if name[i] not in trigger.keys():
            trigger[name[i]] = {}
            trigger[name[i]]['dm'] = pred_dm
        else:
            raise IndexError
        trigger[name[i]]['target'] = target[i].unsqueeze(0)
        if roi[0] is not None:
            trigger[name[i]]['roi'] = roi[0][i]
        else:
            trigger[name[i]]['roi'] = None

    @staticmethod
    def val_img_pure(model, val_loader, epoch=None, sample_interval=8, logger=None):
        '''
         work for pure batch img dataloader, and img counting model. receive a batch of images,
         and output a batch of pds .  (i.e., HIMG_Crowd_Data in dataloader.py)
        :return:
        '''
        print('begin val')

        model.eval()

        trigger = {}
        with torch.no_grad():
            for img, _, target, name, roi in val_loader:
                img = img.cuda()
                density_maps = model(img)

                for i in range(density_maps.shape[0]):
                    density_map = density_maps[i].squeeze()
                    Val_Functions.frame_output_storing(i, density_map, target, name, roi, trigger)

            mae, mse = Val_Functions.frame_output_dealing(trigger, sample_interval)

            return mae, mse



class Trainer():
    def __init__(self, logger, model, lossfn, optimizer, dataloaders, train_epoch: int = 100,
                 best_model_save_path: str = 'best_model.pth', sample_interval=8, set_category={'train':('train','train'), 'test':('test','test')},
                 ):
        # register global parameters used in train/val/test process
        if torch.cuda.is_available():
            self.device = 'cuda'
        else:
            self.device = 'cpu'

        # register global parameters
        self.sample_interval = sample_interval
        self.set_category = set_category

        # create key part in DNN training: model, optimizer, dataloader, loss
        self.model = model
        self.optimizer = optimizer
        self.dataloaders = dataloaders
        self.lossfn = lossfn

        # register variables used in train/val/test process
        self.logger = logger
        self.train_epoch = train_epoch
        self.save_path = best_model_save_path
        self.val_f = Val_Functions.val_img_pure

    def train(self, model_save, val_interval=1, val_start=0):
        '''

        :param recorder:
        :param model_save:
        :param val_interval:
        :param model_savor_sets: the set's order in 'model_savor_sets' should be the same with them in 'set_category'
        :return:
        '''
        save_sets = [i for i in self.set_category if not self.set_category[i][0].startswith('train')]
        model_saver = model_save(self.save_path, save_sets)

        train_category = []
        for j in self.set_category:
            if self.set_category[j][0].startswith('train'):
                train_category.append(j)

        for epoch in range(self.train_epoch):
            for q in range(len(train_category)):
                self.model.train()
                self.train_an_epoch(self.dataloaders[train_category[q]], self.lossfn, self.optimizer, epoch*len(train_category)+q)

                if epoch % val_interval == 0 and epoch >= val_start:
                    indices = {}
                    self.model.eval()
                    for i in self.set_category:
                        if not self.set_category[i][0].startswith('train'):
                            val_time = metric_measure.Time_Metric()
                            results = self.val_an_epoch(self.dataloaders[i], epoch*len(train_category)+q)
                            self.logger.log({i+'_mae':results[0], i+'_mse':results[1], i+'_epoch_time':val_time.get_time_consumption()}, step=epoch*len(train_category)+q)
                            if i in save_sets:
                                indices[i] = (results[0], results[1])
                    model_saver.save(epoch * len(train_category) + q, self.model, **indices)
                    self.logger.log(model_saver.get_best_records(), step=epoch*len(train_category)+q)

    def train_an_epoch(self, train_loader, lossfn, optimizer, epoch):
        raise NotImplementedError

    def val_an_epoch(self, val_loader, epoch):
        '''
        :param val_loader:
        :param epoch:
        :return: the first two return items must be 'best_mae, best_mse'
        '''
        return self.val_f(self.model, val_loader, epoch, self.sample_interval, logger=self.logger)

class Trainer_Img_Pure(Trainer):
    '''
    works for pure image dotaloader (i.e., IMG_Crowd_Data/HIMG_Crowd_Data in dataloader.py)
    '''
    def train_an_epoch(self, train_loader, lossfn, optimizer, epoch):
        if isinstance(train_loader.dataset, (dl.HESTF_Group_No_Dup, dl.ESTF_Group_No_Dup)):
            train_loader.dataset.make_random_aranged_seqs()
        losses = {"loss": metric_measure.Average_Metric(), "train_mae": metric_measure.Average_Metric(),
                  "train_mse": metric_measure.Average_Metric()}
        epoch_time = metric_measure.Time_Metric()

        for i, (img, target, roi) in enumerate(train_loader):
            img = img.type(torch.FloatTensor).cuda()
            target = target.type(torch.FloatTensor).cuda()

            pd_dm = self.model(img)  # pd_dm has 4 dimensions: (frame_num, 1, h, w)
            target = target[:, None, :, :]  # target has 4 dimensions: (frame_num, 1, h, w)
            if roi[0] is not None:
                pd_dm = dp.Data_Processing.density_map_with_roi(pd_dm, self.sample_interval, roi.squeeze())
            loss = lossfn(pd_dm, target, epoch)

            losses['loss'].update(loss, target.shape[0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pd_c = torch.sum(pd_dm.view(pd_dm.shape[0], -1), dim=1)
            gt_c = torch.sum(target.view(target.shape[0], -1), dim=1)
            losses['train_mae'].update(torch.mean(torch.abs(pd_c - gt_c)).cpu().item(), target.shape[0])
            losses['train_mse'].update(torch.mean((pd_c - gt_c) ** 2).cpu().item(), target.shape[0])

        self.logger.log({'epoch_time': epoch_time.get_time_consumption(), 'loss': losses['loss'].get_avg(),
                   'train_mae': losses['train_mae'].get_avg(), 'train_mse': np.sqrt(losses['train_mse'].get_avg())},
                  step=epoch)

class Trainer_Img_Reg(Trainer):
    def train_an_epoch(self, train_loader, lossfn, optimizer, epoch):
        if isinstance(train_loader.dataset, (dl.HESTF_Group_No_Dup, dl.ESTF_Group_No_Dup)):
            train_loader.dataset.make_random_aranged_seqs()
        losses = {"loss": metric_measure.Average_Metric(), "train_mae": metric_measure.Average_Metric(),
                  "train_mse": metric_measure.Average_Metric()}
        epoch_time = metric_measure.Time_Metric()

        for i, (img_b, target_b, roi_b) in enumerate(train_loader):
            img_c = [img_b[i] for i in range(len(img_b)) if len(img_b[i][0])==2]
            if len(img_c)==0:
                continue
            target_c = [target_b[i] for i in range(len(img_b)) if len(img_b[i][0])==2]
            roi_c = [roi_b[i] for i in range(len(img_b)) if len(img_b[i][0])==2]
            img = torch.cat(img_c, dim=1)
            target = torch.transpose(torch.cat(target_c, dim=1), 0, 1)  # target has 4 dimensions after transpose: (frame_num, 1, h, w)
            if roi_c[0][0] is not None:
                roi = torch.transpose(torch.cat(roi_c, dim=1), 0, 1)  # roi has 4 dimensions after transpose: (frame_num, 1, h, w)
            else:
                roi = None
            img = img.type(torch.FloatTensor).cuda()
            assert img.shape[0] == 1
            target = target.type(torch.FloatTensor).cuda()

            pd_dm = self.model(img[0])  # pd_dm has 4 dimensions: (frame_num, 1, h, w)
            if roi is not None:
                pd_dm = dp.Data_Processing.density_map_with_roi(pd_dm, self.sample_interval, roi.squeeze())
            loss = lossfn(pd_dm, target, epoch)

            losses['loss'].update(loss, target.shape[0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pd_c = torch.sum(pd_dm.view(pd_dm.shape[0], -1), dim=1)
            gt_c = torch.sum(target.view(target.shape[0], -1), dim=1)
            losses['train_mae'].update(torch.mean(torch.abs(pd_c - gt_c)).cpu().item(), target.shape[0])
            losses['train_mse'].update(torch.mean((pd_c - gt_c) ** 2).cpu().item(), target.shape[0])

        self.logger.log({'epoch_time': epoch_time.get_time_consumption(), 'loss': losses['loss'].get_avg(),
                   'train_mae': losses['train_mae'].get_avg(), 'train_mse': np.sqrt(losses['train_mse'].get_avg())},
                  step=epoch)
