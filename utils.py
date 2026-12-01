import os
import torch
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import time
from datetime import datetime

import numpy as np
from timm.data import ImageDataset
from torchvision.datasets import CIFAR100



def load_tinyimagenet(data_dir):
    """
    加载 Tiny ImageNet 数据集（需要预先按标准结构存放）
    假设 data_dir/train, data_dir/val 为 ImageFolder 格式
    不做 transform，由 timm create_loader 负责 resize / 增强 / 归一化
    返回 trainset, testset, num_classes=200
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    trainset = datasets.ImageFolder(train_dir)
    testset = datasets.ImageFolder(val_dir)
    return trainset, testset, 200

def create_dataset_STL_tiny(data_dir, data):
    """
    仅支持 STL-10 或 tiny-imagenet-200，图像统一 resize 到 224x224
    返回 (train_loader, test_loader, num_classes, image_size)
    """
    # data_dir = os.path.join(data_dir, data)  # 拼接完整路径

    if data == 'STL_10':
        num_classes = 10
        image_size = 224
        # transform_train = transforms.Compose([
        #     transforms.Resize(224),
        #     transforms.RandomHorizontalFlip(),
        #     transforms.ToTensor(),
        #     transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
        # ])
        # transform_test = transforms.Compose([
        #     transforms.Resize(224),
        #     transforms.ToTensor(),
        #     transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
        # ])

        trainset = datasets.STL10(root=data_dir, split='train',download=True)
        testset = datasets.STL10(root=data_dir, split='test',download=True)
        # train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
        #                           num_workers=4, pin_memory=True)
        # test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False,
        #                          num_workers=2, pin_memory=True)
        return trainset, testset, num_classes

    elif data == 'tiny-imagenet-200':
        num_classes = 200
        image_size = 224
        # transform 由 timm create_loader 处理
        trainset, testset, _ = load_tinyimagenet(data_dir)
        return trainset, testset, num_classes

    else:
        raise ValueError(f"Unsupported dataset: {data}. Only 'STL-10' and 'tiny-imagenet-200' are allowed.")\


class ImageNetInstanceSample(ImageDataset):
    """: Folder datasets which returns (img, label, index, contrast_index):
    """

    def __init__(self, root, name, class_map, load_bytes, is_sample=False, k=4096, **kwargs):
        super().__init__(root, parser=name, class_map=class_map, load_bytes=load_bytes, **kwargs)
        self.k = k
        self.is_sample = is_sample
        if self.is_sample:
            print('preparing contrastive data...')
            num_classes = 1000
            num_samples = len(self.parser)
            label = np.zeros(num_samples, dtype=np.int32)
            for i in range(num_samples):
                _, target = self.parser[i]
                label[i] = target

            self.cls_positive = [[] for _ in range(num_classes)]
            for i in range(num_samples):
                self.cls_positive[label[i]].append(i)

            self.cls_negative = [[] for _ in range(num_classes)]
            for i in range(num_classes):
                for j in range(num_classes):
                    if j == i:
                        continue
                    self.cls_negative[i].extend(self.cls_positive[j])

            self.cls_positive = [np.asarray(self.cls_positive[i], dtype=np.int32) for i in range(num_classes)]
            self.cls_negative = [np.asarray(self.cls_negative[i], dtype=np.int32) for i in range(num_classes)]
            print('done.')

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is class_index of the target class.
        """
        img, target = super().__getitem__(index)

        if self.is_sample:
            # sample contrastive examples
            pos_idx = index
            neg_idx = np.random.choice(self.cls_negative[target], self.k, replace=True)
            sample_idx = np.hstack((np.asarray([pos_idx]), neg_idx))
            return img, target, index, sample_idx
        else:
            return img, target, index


class CIFAR100InstanceSample(CIFAR100, ImageNetInstanceSample):
    """: Folder datasets which returns (img, label, index, contrast_index):
    """

    def __init__(self, root, train, is_sample=False, k=4096, **kwargs):
        CIFAR100.__init__(self, root, train, **kwargs)
        self.k = k
        self.is_sample = is_sample
        if self.is_sample:
            print('preparing contrastive data...')
            num_classes = 100
            num_samples = len(self.data)

            self.cls_positive = [[] for _ in range(num_classes)]
            for i in range(num_samples):
                self.cls_positive[self.targets[i]].append(i)

            self.cls_negative = [[] for _ in range(num_classes)]
            for i in range(num_classes):
                for j in range(num_classes):
                    if j == i:
                        continue
                    self.cls_negative[i].extend(self.cls_positive[j])

            self.cls_positive = [np.asarray(self.cls_positive[i], dtype=np.int32) for i in range(num_classes)]
            self.cls_negative = [np.asarray(self.cls_negative[i], dtype=np.int32) for i in range(num_classes)]
            print('done.')

    def __getitem__(self, index):
        img, target = CIFAR100.__getitem__(self, index)

        if self.is_sample:
            # sample contrastive examples
            pos_idx = index
            neg_idx = np.random.choice(self.cls_negative[target], self.k, replace=True)
            sample_idx = np.hstack((np.asarray([pos_idx]), neg_idx))
            return img, target, index, sample_idx
        else:
            return img, target, index


class TimePredictor:
    def __init__(self, steps, most_recent=30, drop_first=True):
        self.init_time = time.time()
        self.steps = steps
        self.most_recent = most_recent
        self.drop_first = drop_first  # drop iter 0

        self.time_list = []
        self.temp_time = self.init_time

    def update(self):
        time_interval = time.time() - self.temp_time
        self.time_list.append(time_interval)

        if self.drop_first and len(self.time_list) > 1:
            self.time_list = self.time_list[1:]
            self.drop_first = False

        self.time_list = self.time_list[-self.most_recent:]
        self.temp_time = time.time()

    def get_pred_text(self):
        single_step_time = np.mean(self.time_list)
        end_timestamp = self.init_time + single_step_time * self.steps
        return datetime.fromtimestamp(end_timestamp).strftime('%Y-%m-%d %H:%M:%S')

import logging
import os
def init_logger(args):
    logger = logging.getLogger()
    args.rank = 0
    if args.rank == 0:
        if not os.path.exists(args.exp_dir):
            os.makedirs(args.exp_dir)
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(os.path.join(args.exp_dir, f'log_{time.strftime("%Y%m%d_%H%M%S", time.localtime())}.txt'))
        fh.setFormatter(logging.Formatter(fmt='%(asctime)s %(levelname)s %(message)s',
                            datefmt='%y-%m-%d %H:%M:%S'))
        logger.addHandler(fh)
        logger.info(f'Experiment directory: {args.exp_dir}')

    else:
        logger.setLevel(logging.ERROR)


def adjust_learning_rate(optimizer, epoch, args):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    if epoch in args.schedule:
        args.lr = args.lr * args.decay_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = args.lr