from importlib import import_module
#from dataloader import MSDataLoader
from torch.utils.data import dataloader
from torch.utils.data import ConcatDataset
import scipy.io as scio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

# This is a simple wrapper function for ConcatDataset

def load_data(data, data2):
    images = data['image_clear']
    images_dirty = data2['image_dirty']

    images = torch.tensor(images, dtype=torch.float32).unsqueeze(1)
    images_dirty = torch.tensor(images_dirty, dtype=torch.float32).unsqueeze(1)

    dataset = TensorDataset(images_dirty, images)

    return dataset

def get_slice_with_batch(dataset, index):  ######INR 取切片  函数 ##########
    image = dataset[index:index + 1]  # [1,1,64,64]
    return image

class Data:
    def __init__(self, args):
        # -----------------clean_image 用的QIAO_FBP_GPU----------------
        # train ：clean: D:/Dr/pycharm/RED-CNN/train/train_data_clear.mat
        # train ：有限角：D:/Dr/pycharm/RED-CNN/train/train_data_dirty.mat
        # train ：有限且稀疏：D:/Dr/pycharm/RED-CNN/train/train_data_sparse_dirty.mat
        # valid : clean: D:/Dr/pycharm/RED-CNN/valid/val_data_clear.mat
        # valid : 有限角：D:/Dr/pycharm/RED-CNN/valid/val_data_dirty.mat
        # valid : 有限且稀疏：D:/Dr/pycharm/RED-CNN/valid/val_data_sparse_dirty.mat
        # -----------------clean_image 用的Chicago---------------------
        # train ：clean: D:/Dr/four/208/train/clean/image_clean_Chicago.mat
        # train ：有限且稀疏：D:/Dr/four/208/train/dirty/image_dirty_50views.mat
        # test  : clean: D:/Dr/four/208/test/clean/image_clean_Chicago.mat
        # test  : 有限且稀疏： D:/Dr/four/208/test/dirty/image_dirty_50views.mat
        # valid : clean: D:/Dr/four/208/valid/clean/image_clean_Chicago.mat
        # valid : 有限且稀疏：D:/Dr/four/208/valid/dirty/image_dirty_50views.mat
        # -----加载EPR数据-----
        if not args.test_only:

            train_dataFile = 'D:/Dr/five/data/train/train_data_clear.mat'
            train_data = scio.loadmat(train_dataFile)
            train_dataFile2 = 'D:/Dr/five/data/train/train_data_dirty_50views.mat'
            train_data2 = scio.loadmat(train_dataFile2)

            train_dataset = load_data(train_data, train_data2)

            self.loader_train = DataLoader(train_dataset, batch_size=16, shuffle=True, drop_last=True) # self.loader_train = DataLoader(train_dataset, batch_size=16, shuffle=True)


        test_dataFile = 'D:/Dr/five/data/test/test_data_clear.mat'
        test_data = scio.loadmat(test_dataFile)
        test_dataFile2 = 'D:/Dr/five/data/test/test_data_dirty_50views.mat'
        test_data2 = scio.loadmat(test_dataFile2)

        test_dataset = load_data(test_data, test_data2)

        self.loader_test = DataLoader(test_dataset, batch_size=16, shuffle=False, drop_last=True)


        valid_dataFile = 'D:/Dr/five/data/valid/val_data_clear.mat'
        valid_data = scio.loadmat(valid_dataFile)
        valid_dataFile2 = 'D:/Dr/five/data/valid/val_data_dirty_50views.mat'
        valid_data2 = scio.loadmat(valid_dataFile2)

        val_dataset = load_data(valid_data, valid_data2)

        self.loader_val = DataLoader(val_dataset, batch_size=16, shuffle=False, drop_last=True)

