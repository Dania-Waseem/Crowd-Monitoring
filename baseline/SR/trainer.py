import torch
from torch.utils.data import DataLoader
from Dataset.dataloader import Collate_F
from Dataset import datapath
import Dataset.dataloader as dl
from Loss import chfloss
import Dataset.data_augmentation as da
from Model import vgg_19
from Utils import trainer_factory
from Utils.statistics import Statistics

def aug_method_parser(kind: str, params: dict, aug_list: str = None):
    if kind.startswith('V_Composite'):
        augers = {}
        if 'aut_list' in params.keys():
            aug_list = params['aug_list']
        else:
            aug_list = [None for i in range(len(params['attr']))]
        for i in range(len(params['attr'])):
            augers[params['attr'][i]] = aug_method_parser(params['attr'][i], params['params'][i], aug_list[i])
        return da.V_Composite_Aug(augers)
    elif kind.startswith('V_RCrop'):
        Auger = da.V_RCrop_Aug(params['crop_size'], aug_list)
        return Auger
    elif kind.startswith('V_RHFlip'):
        Auger = da.V_RHFlip_Aug(aug_list)
        return Auger
    elif kind.startswith('V_RVFlip'):
        Auger = da.V_RVFlip_Aug(aug_list)
        return Auger
    elif kind.startswith('I_V_RCrop'):
        Auger = da.VI_RCrop_Aug(params['crop_size'])
        return Auger
    elif kind.startswith('I_V_RHFlip'):
        Auger = da.VI_RHFlip_Aug()
        return Auger
    elif kind.startswith('I_V_RVFlip'):
        Auger = da.VI_RVFlip_Aug()
        return Auger

def dataloader_parser(params: dict, dataset: str, category={'train':('train','train'), 'test':('test','test')}, num_workers_for_test=0, pin_memory_for_test=False):
    '''
    :param params:
    general complete template for harddish-load dataloaders:
    {'datahandler':'h_estf_o', 'batch_size':1, 'img_size':(640,360), 'is_gray':False,
     'data_aug': {'attribute':'V_Composite','parameters':{'attr':['V_RCrop','V_RHFlip','V_RVFlip'],
     'params':[{'crop_size':512},{},{}],'aug_list':[None,None,None]},
      'sampler': {'name':'MS','fpv':3}}
    //except for 'datahandler', all have default value, the values in the template are their default value, except for
      'img_size'=None, 'data_aug'=None, 'sampler'=None.
    // in the above case, all the 'aug_list' is None, then the 'aug_list' can be removed in this case, if it exist, then
      its length must equal the length of `attr'.

    // for non-harddish-load and harddish-load dataloaders, if the img_size is the original size, then 'img_size' item
      can be removed.

    :param dataset:
    :param category: {'dataloader_name':('mode','folder'),....}
    :param num_workers_for_test: used for model_test, when we want to use num_workers in Utils/model_test.py
    :param pin_memory_for_test: used for model_test, when we want to use pin_memory in Utils/model_test.py
    :return:
    '''
    datasets = {}
    path_prefix = datapath.img_folder_prefix(dataset)

    keys = params.keys()
    category = params['set_category'] if 'set_category' in keys else category
    img_size = params['img_size'] if 'img_size' in keys else None
    with_roi = {}
    for x in category.keys():
        with_roi[x] = params['with_roi'] if 'with_roi' in keys else False
    if 'data_aug' in keys and params['data_aug'] is not None:
        aug_list = params['data_aug']['aug_list'] if 'aug_list' in params['data_aug'].keys() else None
        aug_method = aug_method_parser(params['data_aug']['attribute'], params['data_aug']['parameters'], aug_list)
    else:
        aug_method = None
    sample_interval = params['sample_interval'] if 'sample_interval' in keys else 8
    is_gray = params['is_gray'] if 'is_gray' in keys else False
    make_dms = params['make_dms'] if 'make_dms' in keys else True
    bandwidth = params['bandwidth'] if 'bandwidth' in keys else 8
    if 'device' in keys:
        device = params['device']
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dilution_factor = params['strider'] if 'strider' in keys else 1

    if params['datahandler'].lower() == 'estf_group':
        '''
        {'datahandler': 'estf_group', 'img_size': (640,360), 'make_dms':True, 'with_roi': False, 'train_frame_interval': (1,), 
        'test_frame_interval': (1,), 'train_group_num':2, 'test_group_num':1, 'use_start_offset':True}
        '''
        train_f_i = params['train_frame_interval'] if 'train_frame_interval' in keys else (1,)
        test_f_i = params['test_frame_interval'] if 'test_frame_interval' in keys else (1,)
        train_gn = params['train_group_num'] if 'train_group_num' in keys else 2
        test_gn = params['test_group_num'] if 'test_group_num' in keys else 1
        use_start_offset = params['use_start_offset'] if 'use_start_offset' in keys else True
        datasets = {x: dl.ESTF_Group_No_Dup(path_prefix + category[x][1] + '_data', category[x][0], device, is_gray, img_size, with_roi[x],
                                            inner_aug_method=aug_method,
                                            bandwidth=bandwidth, sample_interval=sample_interval, make_dms=make_dms,
                                            train_frame_interval=train_f_i, test_frame_interval=test_f_i,
                                            group_num=train_gn if category[x][0].lower().startswith('train') else test_gn,
                                            use_start_offset=use_start_offset,
                                            dilution_factor=dilution_factor) for x in category}

    elif params['datahandler'].lower() == 'h_estf_group':
        '''
        {'datahandler': 'h_estf_group', 'with_roi': False, train_frame_interval': (1,), 
        'test_frame_interval': (1,), 'train_group_num':2, 'test_group_num':1, 'use_start_offset':True}
        '''
        train_f_i = params['train_frame_interval'] if 'train_frame_interval' in keys else (1,)
        test_f_i = params['test_frame_interval'] if 'test_frame_interval' in keys else (1,)
        train_gn = params['train_group_num'] if 'train_group_num' in keys else 2
        test_gn = params['test_group_num'] if 'test_group_num' in keys else 1
        use_start_offset = params['use_start_offset'] if 'use_start_offset' in keys else True
        datasets = {x: dl.HESTF_Group_No_Dup(path_prefix + category[x][1] + '_data', category[x][0], device, is_gray, img_size, with_roi[x],
                                         aug_method=aug_method, bandwidth=bandwidth, sample_interval=sample_interval,
                                         train_frame_interval=train_f_i, test_frame_interval=test_f_i,
                                             group_num=train_gn if category[x][0].lower().startswith('train') else test_gn,
                                             use_start_offset=use_start_offset,
                                             dilution_factor=dilution_factor) for x in category}

    elif params['datahandler'].lower() == 'img':
        '''
        {'datahandler': 'img', 'batch_size': 8, 'img_size': (640,360), 'with_roi': False, 'make_dms':True}
        '''
        datasets = {x: dl.IMG_Crowd_Data(path_prefix + category[x][1] + '_data', category[x][0], device, is_gray, img_size, with_roi[x],
                                          inner_aug_method=aug_method,
                                          bandwidth=bandwidth, sample_interval=sample_interval, make_dms=make_dms,
                                         dilution_factor=dilution_factor) for x in category}

    elif params['datahandler'].lower() == 'h_img':
        '''
        {'datahandler': 'h_img', 'batch_size': 8, 'img_size': (640,360), 'with_roi': False}
        '''
        datasets = {x: dl.HIMG_Crowd_Data(path_prefix + category[x][1] + '_data', category[x][0], device, is_gray, img_size, with_roi[x],
                                          aug_method=aug_method,
                                          bandwidth=bandwidth, sample_interval=sample_interval,
                                          dilution_factor=dilution_factor) for x in category}

    elif params['datahandler'].lower() == 'comp':
        '''
        NOTE, IMPORTANT!!!  it must include 'train_dl' and 'test_dl' params.
        
        if the train_dl and the test_dl share some parameters, then those parameters can be written outside the dict
        of 'train_dl' and 'test_dl' and in the public region of the whole dict. If they are different, then write them in
        the 'train_dl' dict and 'test_dl' dict respectively.  
        
        when test_dl is 'h_estf_diff' or 'estf_diff', please remember to use shuffle setting
        
        for test-category dataloader, use 'test_shuffle' (True/False) in '_dl' params to decide whether to use shuffle when
        loading data.
        
        {'datahandler': 'comp', 'train_dl':{'datahandler': 'h_img'},
        'test_dl':{'datahandler': 'h_estf_diff', 'test_shuffle':True}, 'batch_size': 8,
        'img_size': (640,360), 'with_roi': False, 'train_frame_interval': (5,), 
        'test_frame_interval': (5,), 'is_gray': False, 'aug_method':...}
        '''
        dataloaders = {}

        for i in keys:
            if i.endswith('_dl'):
                temp_parms = {}
                temp_parms.update(params)
                temp_parms.update(params[i])
                dataloaders.update(dataloader_parser(temp_parms, dataset))

        return dataloaders

    keys = params.keys()
    train_batch_size = params['batch_size'] if 'batch_size' in keys else 1
    test_batch_size = params['test_batch_size'] if 'test_batch_size' in keys else 1
    test_shuffle = params['test_shuffle'] if 'test_shuffle' in keys else False

    dataloaders = {}
    for x in category:
        collate_function = Collate_F.collate_fn_for_Group_No_Dup if params['datahandler'].lower().startswith('estf_group') or params['datahandler'].lower().startswith('h_estf_group') else Collate_F.collate_fn_with_NoneType
        batch_size = train_batch_size if category[x][0].lower().startswith('train') else test_batch_size
        d_shuffle = True if category[x][0].lower().startswith('train') else test_shuffle
        if not params['datahandler'].lower().startswith('h'):
            d_num_workers = 0 if category[x][0].lower().startswith('train') else num_workers_for_test
            d_pin_memory = False if category[x][0].lower().startswith('train') else pin_memory_for_test
        else:
            d_num_workers = 8
            d_pin_memory = True
        dataloaders[x] = DataLoader(datasets[x], collate_fn=collate_function, batch_size=batch_size, shuffle=d_shuffle,
                                        num_workers=d_num_workers, pin_memory=d_pin_memory)
    return dataloaders

def loss_parser(params: dict):
    keys = params.keys()
    loss_bandwidth = params["loss_bandwidth"] if 'loss_bandwidth' in keys else 0
    sample_interval = params['sample_interval'] if 'sample_interval' in keys else 8
    map_scaling = params['map_scaling'] if 'map_scaling' in keys else 1
    if params['lossfn'].lower() == 'loss.chfloss.v_chf_l2':
        '''
        {'lossfn':chfloss.xxxx, 'loss_bandwidth':0}
        '''
        return chfloss.V_Chf_L2(params['chf_step'], params['chf_tik'], sample_interval * map_scaling, loss_bandwidth)
    elif params['lossfn'].lower() == 'loss.chfloss.v_reg_comp':
        '''
        {'lossfn':'chfloss.xxxx', 'main_loss':{}, 'reg_loss':{}, 'coeff':1}
        '''
        main_loss = loss_parser(params['main_loss'])
        reg_loss = loss_parser(params['reg_loss'])
        return chfloss.V_reg_comp(main_loss, reg_loss, params['coeff'])

    elif params['lossfn'].lower() == 'loss.chfloss.v_chf_reg':
        '''
        {'lossfn': chfloss.xxx, 'sample_step':8, 'boundary':{}, 'push_mode':{}}
        'boundary': {"frame_interval":(1,),  "roi_together":False, "percentile":100, "dataset":'visdrone', "chf_step":30, 
        "chf_tik":0.01, "bandwidth":8, "img_size": (1920,1080), 'window':{'name':'rectangle','size':100}, 'strider':1}
        
        '''
        b_para = params['boundary']
        b_key = b_para.keys()
        boundary = Statistics.get_statistical_boundary(b_para['dataset'], b_para['crop_size'], b_para['img_size'] if 'img_size' in b_key else None,
                                                                                        b_para['frame_interval'],
                                                                                        b_para['bandwidth'],
                                                                                        b_para['chf_step'],
                                                                                        b_para['chf_tik'],
                                                                                        b_para['roi_together'],
                                                                                        strider=b_para['frame_interval'][0])

        assert len(b_para['frame_interval']) == 1
        h_r = Statistics.get_avg_normalized_var_map(b_para['dataset'], b_para['img_size'] if 'img_size' in b_key else None,
                                                                                        b_para['frame_interval'],
                                                                                        b_para['bandwidth'],
                                                                                        b_para['chf_step'],
                                                                                        b_para['chf_tik'],
                                                                                        b_para['roi_together'],
                                                                                        strider=b_para['strider'] if 'strider' in b_key else 1)[b_para['frame_interval'][0]]
        return chfloss.V_Chf_reg(b_para['chf_step'], b_para['chf_tik'], params['sample_step'], 0, boundary, h_r)

def trainer_parser(dataset_name, logger, coeff=0.8):
    save_path = 'Model/model_pretrain/' + dataset_name + '.pth'
    sample_interval =  8
    bandwidth = 8
    chf_step = 30
    chf_tik = 0.01
    set_category = {'train':('train','train'), 'test':('test','test')}
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = vgg_19.vgg19(True, vgg_19.VGG_Baysian_Ma).to(device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)

    if dataset_name.lower().startswith('fdst'):
        crop_size = 256
        strider = 2
        with_roi = False
        if coeff>0:
            train_dl = {'datahandler': 'estf_group', 'set_category': {'train': ['train', 'train']}, 'strider': strider}
        else:
            train_dl = {'datahandler': 'img', 'set_category': {'train': ['train', 'train']}}
        dl_dict = {'datahandler': 'comp',
         'train_dl': train_dl,
         'test_dl': {'datahandler': 'img', 'set_category': {'test': ['test', 'test']}}, 'with_roi': with_roi,
         'is_gray': False, 'img_size': (640, 360),
         'data_aug': {'attribute': 'V_Composite', 'parameters': {'attr': ['I_V_RCrop', 'I_V_RHFlip'],
                                                                 'params': [{'crop_size': crop_size}, {}]}}, "batch_size": 4, "bandwidth": bandwidth,
         }
        dl = dataloader_parser(dl_dict, dataset_name)
        train_epoch = 200
    elif dataset_name.lower().startswith('mall'):
        crop_size = 128
        strider = 1
        with_roi = False
        if coeff>0:
            train_dl = {'datahandler': 'estf_group', 'set_category': {'train': ['train', 'train']}, 'strider': strider}
        else:
            train_dl = {'datahandler': 'img', 'set_category': {'train': ['train', 'train']}}

        dl_dict = {'datahandler': 'comp',
                       'train_dl': train_dl,
                       'test_dl': {'datahandler': 'img', 'set_category': {'test': ['test', 'test']}}, 'with_roi': with_roi,
                       'is_gray': False,
                       'data_aug': {'attribute': 'V_Composite', 'parameters': {'attr': ['I_V_RCrop', 'I_V_RHFlip'],
                                                                               'params': [{'crop_size': crop_size}, {}]}},
                       "batch_size": 4, "bandwidth": bandwidth,
                       }
        dl = dataloader_parser(dl_dict, dataset_name)
        train_epoch = 500
    elif dataset_name.lower().startswith('ucsd'):
        crop_size = 128
        strider = 2
        with_roi = True
        if coeff>0:
            train_dl = {'datahandler': 'estf_group', 'set_category': {'train': ['train', 'train']}, 'strider': strider}
        else:
            train_dl = {'datahandler': 'img', 'set_category': {'train': ['train', 'train']}}
        dl_dict = {'datahandler': 'comp',
                       'train_dl': train_dl,
                       'test_dl': {'datahandler': 'img', 'set_category': {'test': ['test', 'test']}}, 'with_roi': with_roi,
                       'is_gray': True, 'img_size': (720, 480),
                       'data_aug': {'attribute': 'V_Composite', 'parameters': {'attr': ['I_V_RCrop', 'I_V_RHFlip'],
                                                                               'params': [{'crop_size': crop_size}, {}]}},
                       "batch_size": 4, "bandwidth": bandwidth,
                       }
        dl = dataloader_parser(dl_dict, dataset_name)
        train_epoch = 1000
    elif dataset_name.lower().startswith('venice'):
        crop_size = 128
        strider = 1
        with_roi = True
        if coeff>0:
            train_dl = {'datahandler': 'h_estf_group', 'set_category': {'train': ['train', 'train']}, 'strider': strider}
        else:
            train_dl = {'datahandler': 'h_img', 'set_category': {'train': ['train', 'train']}}

        dl_dict =  {'datahandler': 'comp', 'train_dl':train_dl,
                   'test_dl':{'datahandler':'h_img','set_category':{'test':['test','test']}}, 'with_roi': with_roi, 'is_gray': False,
                   'data_aug': {'attribute':'V_Composite', 'parameters':{'attr':['V_RCrop','V_RHFlip'],
                'params':[{'crop_size':crop_size},{}]}},  "batch_size":4, "bandwidth": bandwidth,
                      }
        dl = dataloader_parser(dl_dict, dataset_name)
        train_epoch = 1000
    elif dataset_name.lower().startswith('dronecrowd'):
        crop_size = 512
        strider = 50
        with_roi = False
        if coeff > 0:
            train_dl = {'datahandler':'h_estf_group','set_category':{'train':['train','train']},'strider':strider}
        else:
            train_dl = {'datahandler': 'h_img', 'set_category': {'train': ['train', 'train']}}
        dl_dict = {'datahandler': 'comp', 'train_dl': train_dl,
                   'test_dl':{'datahandler':'h_img','set_category':{'test':['test','test']}}, 'with_roi': with_roi, 'is_gray': False,
                   'data_aug': {'attribute':'V_Composite', 'parameters':{'attr':['V_RCrop','V_RHFlip'],
                'params':[{'crop_size':crop_size},{}]}},  "batch_size":4, "bandwidth": bandwidth,
                      }
        dl = dataloader_parser(dl_dict, dataset_name)
        train_epoch = 100
    elif dataset_name.lower().startswith('vscrowd'):
        crop_size = 256
        strider = 20
        with_roi = False
        if coeff > 0:
            train_dl = {'datahandler':'h_estf_group','set_category':{'train':['train','train']},'strider':strider}
        else:
            train_dl = {'datahandler': 'h_img', 'set_category': {'train': ['train', 'train']}}

        dl_dict = {'datahandler': 'comp', 'train_dl': train_dl,
                   'test_dl':{'datahandler':'h_img','set_category':{'test':['test','test']}}, 'with_roi': with_roi, 'is_gray': False,
                   'data_aug': {'attribute':'V_Composite', 'parameters':{'attr':['V_RCrop','V_RHFlip'],
                'params':[{'crop_size':crop_size},{}]}},  "batch_size":4, "bandwidth": bandwidth,
                      }
        dl = dataloader_parser(dl_dict, dataset_name)
        train_epoch = 50
    else:
        raise NotImplementedError

    loss = loss_parser({"lossfn": "loss.chfloss.V_reg_comp",
                        'main_loss': {"lossfn": "loss.chfloss.V_Chf_L2", "chf_step": chf_step, "chf_tik": chf_tik},
                        'coeff': coeff,
                        'reg_loss': {"lossfn": "loss.chfloss.V_Chf_reg", 'sample_step': sample_interval,
                          'boundary': {"crop_size": crop_size, "frame_interval": (strider,), "roi_together": with_roi,
                                       "dataset": dataset_name, "chf_step": chf_step, "chf_tik": chf_tik, "bandwidth": bandwidth,
                                       "img_size": dl_dict['img_size'] if 'img_size' in dl_dict.keys() else None}
                          }})

    if coeff > 0:
        return trainer_factory.Trainer_Img_Reg(logger, model, loss, opt, dl, train_epoch, save_path,
                                        sample_interval, set_category)
    else:
        return trainer_factory.Trainer_Img_Pure(logger, model, loss, opt, dl, train_epoch, save_path,
                                                sample_interval, set_category)


