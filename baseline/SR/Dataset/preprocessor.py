import numpy as np
import glob
import json
import os
import shutil
from scipy.io import loadmat
from os.path import join
from PIL import Image
from Dataset import dataprocessor as dp

class Prep_FDST:
    @staticmethod
    def basic_washing(new_root='Dataset/FDST', root='D:/Video_Counting/Dataset/raw/FDST'):
        '''
        :param new_root: the root you unzip the FDST dataset
        :param root: the root to the path of FDST dataset you download
        :return:  basically wash FDST dataset, remove ill data in raw data sets, and prepare npy gt points.
        '''
        original_train_folder = join(root, 'train_data')
        original_test_folder = join(root, 'test_data')

        train_folder = join(new_root, 'train_data')
        shutil.copytree(original_train_folder, train_folder)
        test_folder = join(new_root, 'test_data')
        shutil.copytree(original_test_folder, test_folder)

        for a in [train_folder, test_folder]:
            list = os.listdir(a)

            for t in list:
                for i, j, k in os.walk(join(a, t)):
                    for s in k:
                        if s.find('(') >= 0 or s.startswith('.'):
                            os.remove(join(join(a, t), s))
                            print(t + '/' + s)

        Prep_FDST.get_ndarray_gt(new_root)
        Prep_FDST.change_name_to_4_digits(new_root)

    @staticmethod
    def raw_data_check(root='Dataset/FDST'):
        '''
        :param root: the root to the path of FDST dataset you download
        :return:  check whether the raw data is correctly named and organized
        '''
        train_folder = join(root, 'train_data')
        test_folder = join(root, 'test_data')

        for a in [train_folder, test_folder]:
            list = os.listdir(a)

            for t in list:
                for i, j, k in os.walk(join(a, t)):
                    for s in k:
                        if s.endswith('.jpg'):
                            try:
                                int(s.split('.')[0])
                            except:
                                print(t + '/' + s)
                            assert len(s) == 7
                            assert os.path.exists(join(join(a, t), s.replace('.jpg', '.json')))
                        elif s.endswith('.json'):
                            try:
                                int(s.split('.')[0])
                            except:
                                print(t + '/' + s)
                            assert len(s) == 8
                            assert os.path.exists(join(join(a, t), s.replace('.json', '.jpg')))
        return True

    @staticmethod
    def get_ndarray_gt(root='Dataset/FDST'):
        train_folder = join(root, 'train_data')
        test_folder = join(root, 'test_data')
        path_sets = [join(train_folder, f) for f in os.listdir(train_folder) if
                     os.path.isdir(join(train_folder, f))] + [join(test_folder, f) for f in
                                                                      os.listdir(test_folder) if
                                                                      os.path.isdir(join(test_folder, f))]

        img_paths = []
        for path in path_sets:
            if not os.path.exists(join(path, 'gt_points')):
                os.makedirs(join(path, 'gt_points'))
            for img_path in glob.glob(join(path, '*.jpg')):
                img_paths.append(img_path)

        for img_path in img_paths:
            if not img_path.startswith('.'):
                print(img_path)
                gt_array = []
                gt_path = img_path.replace('.jpg', '.json')
                with open(gt_path, 'r') as f:
                    gt = json.load(f)
                anno_list = list(gt.values())[0]['regions']

                for i in range(0, len(anno_list)):
                    y_anno = anno_list[i]['shape_attributes']['y']
                    x_anno = anno_list[i]['shape_attributes']['x']
                    gt_array.append([x_anno, y_anno])

                gt_array = np.array(gt_array).astype(np.float32)
                cats = os.path.split(gt_path)
                np.save(join(join(cats[0], 'gt_points'), cats[1].replace('.json', '.npy')), gt_array)

    @staticmethod
    def change_name_to_4_digits(root='Dataset/FDST'):
        train_folder = join(root, 'train_data')
        test_folder = join(root, 'test_data')
        path_sets = [join(train_folder, f) for f in os.listdir(train_folder) if
                     os.path.isdir(join(train_folder, f))] + [join(test_folder, f) for f in
                                                                      os.listdir(test_folder) if
                                                                      os.path.isdir(join(test_folder, f))]

        img_paths = []
        for path in path_sets:
            for img_path in glob.glob(join(path, '*.jpg')):
                img_paths.append(img_path)

        for img_path in img_paths:
            if not img_path.startswith('.'):
                prefix = os.path.split(img_path)[0]
                no = str(int(os.path.split(img_path)[-1].split('.')[0])).zfill(4)
                shutil.move(img_path, join(prefix, no+'.jpg'))
                gt_path = img_path.replace('.jpg', '.json')
                shutil.move(gt_path, join(prefix, no+'.json'))

                origin_no = str(int(os.path.split(img_path)[-1].split('.')[0])).zfill(3)
                shutil.move(join(join(prefix, 'gt_points'), origin_no+'.npy'), join(join(prefix, 'gt_points'), no+'.npy'))

class Prep_UCSD:
    @staticmethod
    def basic_washing(new_root='Dataset/UCSD', root='D:/Video_Counting/Dataset/raw/UCSD'):
        '''
        :param new_root: where you put your data after washing, should be different from 'root'
        :param root: where your data store after the initial unzip.
        :return:
        '''

        if not os.path.exists(join(new_root, 'train_data')):
            os.makedirs(join(new_root, 'train_data'))
        if not os.path.exists(join(new_root, 'test_data')):
            os.makedirs(join(new_root, 'test_data'))

        dataset = {'train_data/':[3,4,5,6], 'test_data/':[0,1,2,7,8,9]}

        for k in list(dataset.keys()):
            for i in dataset[k]:
                des_folder = join(new_root, k+str(i))
                if not os.path.exists(des_folder):
                    shutil.copytree(join(root, 'ucsdpeds/vidf/vidf1_33_00'+str(i)+'.y'), des_folder)
                gt = loadmat(join(root,'vidf-cvpr/vidf1_33_00'+str(i)+'_frame_full.mat'))
                gt = gt[list(gt.keys())[-1]][0]
                gt_points_folder = join(des_folder,'gt_points')
                roi_folder = join(des_folder,'roi')
                if not os.path.exists(gt_points_folder):
                    os.makedirs(gt_points_folder)
                if not os.path.exists(roi_folder):
                    os.makedirs(roi_folder)

                for j in glob.glob(join(des_folder,'*.png')):
                    name = os.path.split(j)[-1]
                    if not len(name)==8:
                        no = name.split('.')[0].split('_')[-1][1:].zfill(4)
                        new_name = j.replace(name,no+'.png')
                        shutil.move(j,new_name)
                    else:
                        no = name.split('.')[0]
                    gt_anno = gt[int(no)-1][0][0][0]
                    assert (gt_anno[:,2] == int(no)).all
                    gt_points = gt_anno[:,:2].astype(np.float32)
                    np.save(join(gt_points_folder,no+'.npy'),gt_points)

                    roi = loadmat(join(root,'vidf-cvpr/vidf1_33_roi_mainwalkway.mat'))
                    roi = roi['roi'][0][0][2].astype(bool)
                    np.save(join(roi_folder,no+'.npy'),roi)
                    
class Prep_Venice:
    @staticmethod
    def basic_washing(new_root='Dataset/VENICE', root='D:/Video_Counting/Dataset/raw/VENICE'):
        '''
        :param new_root: where you put your data after washing, should be different from 'root'
        :param root: where your data store after the initial unzip.
        :return:
        '''

        if not os.path.exists(join(new_root, 'train_data')):
            os.makedirs(join(new_root, 'train_data'))
        if not os.path.exists(join(new_root, 'test_data')):
            os.makedirs(join(new_root, 'test_data'))

        ''' for train '''
        train_des_folder = join(new_root, 'train_data/1')
        if not os.path.exists(train_des_folder):
            shutil.copytree(join(root, 'venice/train_data/images'),train_des_folder)
        gt_points_folder = join(train_des_folder, 'gt_points')
        roi_folder = join(train_des_folder, 'roi')
        if not os.path.exists(gt_points_folder):
            os.makedirs(gt_points_folder)
        if not os.path.exists(roi_folder):
            os.makedirs(roi_folder)
        original_train_gt_folder = join(root,'venice/train_data/ground-truth')
        if not os.path.exists(gt_points_folder):
            os.makedirs(gt_points_folder)
        for j in glob.glob(join(train_des_folder, '*.jpg')):
            name = os.path.split(j)[-1]
            if not len(name) == 8:
                no = str(int(int(name.split('.')[0].split('_')[-1][-4:])/60)).zfill(4)
                new_name = j.replace(name, no + '.jpg')
                shutil.move(j, new_name)
            else:
                no = name.split('.')[0]
            gt_anno = loadmat(join(original_train_gt_folder,'4896_00'+str(int(int(no)*60)).zfill(4)+'.mat'))
            gt_points = gt_anno['annotation'].astype(np.float32)
            roi = gt_anno['roi'].astype(bool)
            np.save(join(gt_points_folder, no + '.npy'), gt_points)
            np.save(join(roi_folder, no + '.npy'), roi)

        '''for test'''
        test_data_cat = [(4895,1,5), (4895,8,20), (4895,26,30), (4898,2,28), (4901,1,37)]
        for q in range(len(test_data_cat)):
            test_des_folder = join(new_root, 'test_data/'+str(q+2))
            i = test_data_cat[q][0]
            if not os.path.exists(test_des_folder):
                os.makedirs(test_des_folder)
            gt_points_folder = join(test_des_folder, 'gt_points')
            roi_folder = join(test_des_folder, 'roi')
            if not os.path.exists(gt_points_folder):
                os.makedirs(gt_points_folder)
            if not os.path.exists(roi_folder):
                os.makedirs(roi_folder)
            original_test_gt_folder = join(root, 'venice/test_data/ground-truth')
            for j in glob.glob(join(root,'venice/test_data/images/*.jpg')):
                name = os.path.split(j)[-1]
                if name.startswith(str(i)):
                    number = int(int(name.split('.')[0].split('_')[-1][-4:])/60)
                    if number>=test_data_cat[q][1] and number <=test_data_cat[q][2]:
                        no = str(number).zfill(4)
                        shutil.copy(j,join(test_des_folder, no+'.jpg'))
                        gt_anno = loadmat(join(original_test_gt_folder, name.split('.')[0] + '.mat'))
                        gt_points = gt_anno['annotation'].astype(np.float32)
                        roi = gt_anno['roi'].astype(bool)
                        np.save(join(gt_points_folder, no + '.npy'), gt_points)
                        np.save(join(roi_folder, no + '.npy'), roi)

class Prep_Mall:
    @staticmethod
    def basic_washing(new_root='Dataset/MALL', root='D:/Video_Counting/Dataset/raw/MALL'):
        '''
        :param new_root: where you put your data after washing, should be different from 'root'
        :param root: where your data store after the initial unzip.
        :return:
        '''
        original_img_folder = join(root, 'mall_dataset/frames')
        gt = loadmat(join(root, 'mall_dataset/mall_gt.mat'))['frame'][0]

        roi = loadmat(join(root, 'mall_dataset/perspective_roi.mat'))['roi'][0,0][0].astype(np.float32)

        train_des_folder = join(new_root,'train_data/1')
        test_des_folder = join(new_root,'test_data/2')

        train_gt_points_folder = join(train_des_folder, 'gt_points')
        if not os.path.exists(train_gt_points_folder):
            os.makedirs(train_gt_points_folder)
        test_gt_points_folder = join(test_des_folder, 'gt_points')
        if not os.path.exists(test_gt_points_folder):
            os.makedirs(test_gt_points_folder)

        train_roi_folder = join(train_des_folder, 'roi')
        if not os.path.exists(train_roi_folder):
            os.makedirs(train_roi_folder)
        test_roi_folder = join(test_des_folder, 'roi')
        if not os.path.exists(test_roi_folder):
            os.makedirs(test_roi_folder)

        for i in range(1,801):
            no = str(i).zfill(4)
            img_name = join(original_img_folder,'seq_00'+no+'.jpg')
            shutil.copy(img_name, join(train_des_folder, no+'.jpg'))
            gt_points = gt[i-1][0,0][0].astype(np.float32)
            np.save(join(train_gt_points_folder,no+'.npy'),gt_points)
            np.save(join(train_roi_folder, no+'.npy'), roi)
        for i in range(801,2001):
            no = str(i).zfill(4)
            img_name = join(original_img_folder,'seq_00'+no+'.jpg')
            shutil.copy(img_name, join(test_des_folder, no+'.jpg'))
            gt_points = gt[i-1][0,0][0].astype(np.float32)
            np.save(join(test_gt_points_folder,no+'.npy'),gt_points)
            np.save(join(test_roi_folder, no+'.npy'), roi)

class Prep_FVisDrone:
    @staticmethod
    def basic_washing(new_root='Dataset/DRONECROWD', root='D:/Video_Counting/Dataset/raw/DRONECROWD'):
        '''
        :param new_root: where you put your data after washing, should be different from 'root'
        :param root: where your data store after the initial unzip.
        :param gt_test_root: the complete DroneCrowd Dataset, unzip it, find the /test_data/ground_truth, and offer the
                             complete path to it as the param here, e.g.,  './test_data/ground_truth'
        :return:
        '''
        train_vid = []
        with open(join(root,'full/DroneCrowd/trainlist.txt'), 'r') as f:
            b = f.readlines()
            for i in b:
                train_vid.append(i.replace('\n', ''))
        test_vid = []
        with open(join(root,'full/DroneCrowd/testlist.txt'), 'r') as f:
            b = f.readlines()
            for i in b:
                test_vid.append(i.replace('\n', ''))

        dir4 = join(root, 'full/train_data/')
        dir5 = join(root, 'full/test_data/')

        '''for train'''
        name_for_all_train_data = sorted(glob.glob(join(join(dir4,'images'),'*.jpg')))
        video = {int(j):[] for j in train_vid}
        for j in name_for_all_train_data:
            gt_name = join(join(dir4,'ground_truth'),'GT_'+os.path.split(j)[-1].split('.')[0]+'.mat')
            video_no = int(os.path.split(j)[-1].split('.')[0][3:6])
            frame_no = int(os.path.split(j)[-1].split('.')[0][6:])
            video[video_no].append([frame_no, j, gt_name])
        assert len(video) == 82
        for i in video.values():
            assert len(i) == 300

        dir1 = join(new_root, 'train_data')
        if not os.path.exists(dir1):
            os.makedirs(dir1)

        for i in train_vid:
            new_des_folder = join(dir1, i)
            new_gt_folder = join(new_des_folder, 'gt_points')
            if not os.path.exists(new_des_folder):
                os.makedirs(new_des_folder)
            if not os.path.exists(new_gt_folder):
                os.makedirs(new_gt_folder)
            for j in video[int(i)]:
                name = str(j[0]).zfill(4)
                shutil.copy(j[1], join(new_des_folder, name + '.jpg'))

                gt = loadmat(j[2])
                gt = gt[list(gt.keys())[-1]][0]
                gt_anno = gt[0][0][0][0]
                gt_points = gt_anno[:, :2].astype(np.float32)
                np.save(join(new_gt_folder, name + '.npy'), gt_points)




        '''for test'''
        name_for_all_test_data = sorted(glob.glob(join(join(dir5, 'images'), '*.jpg')))
        video = {int(j): [] for j in test_vid}
        for j in name_for_all_test_data:
            gt_name = join(join(dir5, 'ground_truth'), 'GT_' + os.path.split(j)[-1].split('.')[0] + '.mat')
            video_no = int(os.path.split(j)[-1].split('.')[0][3:6])
            frame_no = int(os.path.split(j)[-1].split('.')[0][6:])
            video[video_no].append([frame_no, j, gt_name])
        assert len(video) == 30
        for i in video.values():
            assert len(i) == 300

        dir1 = join(new_root, 'test_data')
        if not os.path.exists(dir1):
            os.makedirs(dir1)

        for i in test_vid:
            new_des_folder = join(dir1, i)
            new_gt_folder = join(new_des_folder, 'gt_points')
            if not os.path.exists(new_des_folder):
                os.makedirs(new_des_folder)
            if not os.path.exists(new_gt_folder):
                os.makedirs(new_gt_folder)
            for j in video[int(i)]:
                name = str(j[0]).zfill(4)
                shutil.copy(j[1], join(new_des_folder, name + '.jpg'))

                gt = loadmat(j[2])
                gt = gt[list(gt.keys())[-1]][0]
                gt_anno = gt[0][0][0][0]
                gt_points = gt_anno[:, :2].astype(np.float32)
                np.save(join(new_gt_folder, name + '.npy'), gt_points)


class Directory_path:
    @staticmethod
    def get_data(img_path, longer_threshold: list or tuple=(0,), longer_scales: list or tuple=(1,),
                 shorter_length_min=0, shorter_length_max=np.inf, size_division=1,
                 dotmap_together=True, roi_together=False,
                 is_gray=False):
        '''

        Args:
            dataset_name ():
            set ():  train, test or val
            img_no (int or str): the serial number of image, if it's str, please give complete '*' in '*.jpg' .
            min_side_length ():
            max_side_length ():  the shorter edge of image should in the range [min_side_length,max_side_lenght], if it
                                is not, then proportionally resize it to the range.

        Returns:

        '''

        if is_gray:
            img = Image.open(img_path).convert('L')
        else:
            img = Image.open(img_path).convert('RGB')

        w, h = img.size
        w_, h_ = dp.Data_Processing.shorter_longer_division_size_ratio(w, h, longer_threshold, longer_scales,
                                                                       shorter_length_min, shorter_length_max,
                                                                       size_division)
        if not (w == w_ and h == h_):
            size = np.array([w_, h_])
            img = img.resize(size)

        c = os.path.split(img_path)
        prefix = c[0]
        name = c[1]

        dot_ann = None
        roi = None

        if dotmap_together:
            dot_path = join(join(prefix, 'gt_points'), name.replace(c[1].split('.')[-1],'npy'))
            dot_ann = np.load(dot_path)
            if dot_ann.shape[0] > 0:
                if dot_ann.ndim == 1:
                    dot_ann = np.expand_dims(dot_ann[:2], axis=0)
                dot_ann = dot_ann[:, :2]
            else:
                dot_ann = dot_ann
            if not (w==w_ and h==h_):
                dot_ann[:, 0] = dot_ann[:, 0] * w_ / w
                dot_ann[:, 1] = dot_ann[:, 1] * h_ / h

        if roi_together:
            roi_path = join(join(prefix, 'roi'), name.replace(c[1].split('.')[-1],'npy'))
            roi = np.load(roi_path)
            if not (w==w_ and h==h_):
                roi = dp.Image_dotmap_processing.roi_resize(roi, [h_/h, w_/w])

        return img, dot_ann, roi

