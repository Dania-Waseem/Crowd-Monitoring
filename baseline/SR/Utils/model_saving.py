'''
@author: weiboshu2

@file: model_saving.py
 
@time: 2021/9/5 9:59
 
@purpose: this file works for saving model

'''

import os
import numpy as np
import torch
import logging

class Model_Saver():
    def save(self, *args, **kwargs):
        raise NotImplementedError

    def get_best_records(self):
        raise NotImplementedError

class VM_Model_Saver(Model_Saver):
    def __init__(self, path, val_sets, cpk_freq=1000):
        '''

        :param path:
        :param val_sets: the val_sets should be ordered.
        :param cpk_freq: check_point frequency.
        '''

        save_path = path.split('/')
        prefix = '/'.join(save_path[:-1])

        directory = 'Model/model_pretrain/' + prefix
        if not os.path.exists(directory):
            os.makedirs(directory)

        self.cpk_freq = cpk_freq

        self.model_save_path_mae = {}
        self.model_save_path_mse = {}
        self.best_mae = {}
        self.best_mse = {}
        self.model_save_path_checkpoint = '/'.join((directory, ''.join((save_path[-1].split('.')[0], '_ckp.pth.tar'))))

        for i in val_sets:
            self.model_save_path_mae[i] = '/'.join(
                (directory, ''.join((save_path[-1].split('.')[0], '_', i, '_mae.pth.tar'))))
            self.model_save_path_mse[i] = '/'.join(
                (directory, ''.join((save_path[-1].split('.')[0], '_', i, '_mse.pth.tar'))))
            self.best_mae[i] = np.inf
            self.best_mse[i] = np.inf

    def save(self, epoch, model, **kargs):
        for i in kargs.keys():
            mae, mse = kargs[i]
            if mae < self.best_mae[i]:
                self.best_mae[i] = mae
                logging.debug("save best {} mae {:.2f} model epoch {}".format(i, self.best_mae[i], epoch))
                model_state_dict = {'state_dict': model.state_dict(), 'epoch': epoch}
                torch.save(model_state_dict, self.model_save_path_mae[i])
            if mse < self.best_mse[i]:
                self.best_mse[i] = mse
                logging.debug("save best {} mse {:.2f} model epoch {}".format(i, self.best_mse[i], epoch))
                model_state_dict = {'state_dict': model.state_dict(), 'epoch': epoch}
                torch.save(model_state_dict, self.model_save_path_mse[i])
        if epoch % self.cpk_freq == 0:
            model_state_dict = {'state_dict': model.state_dict(), 'epoch': epoch}
            torch.save(model_state_dict, self.model_save_path_checkpoint)


    def get_best_records(self):
        d = {}
        best = [['mae', self.best_mae], ['mse', self.best_mse]]
        for k in best:
            for j in k[1].keys():
                d['best_' + j + '_' + k[0]] = k[1][j]
        return d


class VM_empty_Saver(Model_Saver):
    def __init__(self, path, val_sets):
        '''

        :param path:
        :param val_sets: the val_sets should be ordered.
        '''

        self.best_mae_mae = {}
        self.best_mae_mse = {}
        self.best_mae_epoch = {}
        self.best_mse_mae = {}
        self.best_mse_mse = {}
        self.best_mse_epoch = {}

        for i in val_sets:
            self.best_mae_mae[i] = np.inf
            self.best_mae_mse[i] = np.inf
            self.best_mae_epoch[i] = 0
            self.best_mse_mae[i] = np.inf
            self.best_mse_mse[i] = np.inf
            self.best_mse_epoch[i] = 0

    def save(self, epoch, model, **kargs):
        for i in kargs.keys():
            mae, mse = kargs[i]
            if mae < self.best_mae_mae[i]:
                self.best_mae_mae[i] = mae
                self.best_mae_mse[i] = mse
                self.best_mae_epoch[i] = epoch
                # logging.debug("save best {} mae {:.2f} model epoch {}".format(i, self.best_mae_mae[i], epoch))
            if mse < self.best_mse_mse[i]:
                self.best_mse_mae[i] = mae
                self.best_mse_mse[i] = mse
                self.best_mse_epoch[i] = epoch
                # logging.debug("save best {} mse {:.2f} model epoch {}".format(i, self.best_mse[i], epoch))

    def get_best_records(self):
        d = {}
        best = [['mae_mae', self.best_mae_mae], ['mae_mse', self.best_mae_mse], ['mae_epoch', self.best_mae_epoch],
                ['mse_mae', self.best_mse_mae], ['mse_mse', self.best_mse_mse], ['mse_epoch', self.best_mse_epoch]]
        for k in best:
            for j in k[1].keys():
                d['best_' + j + '_' + k[0]] = k[1][j]
        return d
