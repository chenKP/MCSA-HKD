import argparse
import logging
import yaml


class ParseKwargs(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, dict())
        for value in values:
            key, value = value.split('=')
            getattr(namespace, self.dest)[key] = value
            

config_parser = argparse.ArgumentParser(description='Training Config', add_help=False)
config_parser.add_argument('-c', '--config', default='configs/cifar/cnn.yaml', type=str,
                    help='YAML config file specifying default arguments')


parser = argparse.ArgumentParser(description='ImageNet Training')

# parser.add_argument('--student_is_cnn', action='store_true', default=True,
#                     help='The student is cnn or other')
# # Dataset / Model parameters
# parser.add_argument('--use-ema-teacher', action='store_true')
# parser.add_argument('--dataset', default='CIFAR100', type=str, choices=['cifar10', 'cifar100', 'imagenet'],
#                     help='Dataset to use')
# parser.add_argument('--crd-k', default=16384, type=int)
# parser.add_argument('--num_class', type=int, default=100,
#                     help='model classes numbers (default: 100)')
# parser.add_argument('--num_classes', type=int, default=100,
#                     help='model classes numbers (default: 100)')
# parser.add_argument('--reprob', type=float, default=0., metavar='PCT',
#                     help='Random erase prob (default: 0.)')
# parser.add_argument('--recount', type=int, default=1,
#                     help='Random erase count (default: 1)')
# parser.add_argument('--gp', default=None, type=str, metavar='POOL',
#                     help='Global pool type, one of (fast, avg, max, avgmax, avgmaxc). Model default if None.')
# scripting_group = parser.add_mutually_exclusive_group()
# scripting_group.add_argument('--torchscript', dest='torchscript', action='store_true',
#                     help='torch.jit.script the full model')
# parser.add_argument('--resplit', action='store_true', default=False,
#                     help='Do not random erase first (clean) augmentation split')
# parser.add_argument('--scale', type=float, nargs='+', default=[0.08, 1.0], metavar='PCT',
#                     help='Random resize scale (default: 0.08 1.0)')
# parser.add_argument('--input-shape', type=float, nargs='+', default=[3, 224, 224],
#                     help='Random resize scale (default: 0.08 1.0)')
# parser.add_argument('--ratio', type=float, nargs='+', default=[3. / 4., 4. / 3.], metavar='RATIO',
#                     help='Random resize aspect ratio (default: 0.75 1.33)')
# parser.add_argument('--hflip', type=float, default=0.5,
#                     help='Horizontal flip training aug probability')
# parser.add_argument('--vflip', type=float, default=0.,
#                     help='Vertical flip training aug probability')
# parser.add_argument('--no-aug', action='store_true', default=False,
#                     help='Disable all training augmentation, override other train aug args')
# parser.add_argument('--worker-seeding', type=str, default='all',
#                     help='worker seed mode (default: all)')
# parser.add_argument('--data-path', default='data/cifar100', type=str,
#                     help='Path to load dataset')
# parser.add_argument('--model', default='nas_model', type=str,
#                     help='Name of model to train (default: "countception"')
# parser.add_argument('--model-config', type=str, default='',
#                     help='Path to net config. Used for NAS model.')
# parser.add_argument('--resume', default='', type=str,
#                     help='Resume the states of model, optimizer, etc. in a checkpoint file')
# parser.add_argument('-b', '--batch-size', type=int, default=32,
#                     help='input batch size for training (default: 32)')
# parser.add_argument('--val-batch-size-multiplier', type=float, default=1.0,
#                     help='batch size of validation data equals to (batch-size * val-batch-size-multiplier)')
# parser.add_argument('--auxiliary', action='store_true', default=False, help='use auxiliary tower')
# parser.add_argument('--auxiliary_weight', type=float, default=0.4, help='weight for auxiliary loss')
# parser.add_argument('--smoothing', default=0.1, type=float,
#                     help='Epsilon value of label smoothing')
                    
# parser.add_argument('--kd_loss', type=int,default=1,
#                     help=' Proposed method distillation  loss weight')

# parser.add_argument('--diff_loss', type=int,default=1,
#                     help=' Proposed method Diff  loss weight')

# parser.add_argument('--no-prefetcher', action='store_true', default=False,
#                     help='disable fast prefetcher')

# # Optimizer parameters
# parser.add_argument('--schedule', default=[60, 120, 150], type=int, nargs='+',help='decay epochs,use ciafar100 ')
# parser.add_argument('--opt', default='sgd', type=str,
#                     help='Optimizer (default: "sgd"')
# parser.add_argument('--opt-eps', default=1e-8, type=float,
#                     help='Optimizer Epsilon (default: 1e-8, use opt default)')
# parser.add_argument('--opt-no-filter', action='store_true', default=False,
#                     help='disable bias and bn filter of weight decay')
# parser.add_argument('--momentum', type=float, default=0.9,
#                     help='Optimizer momentum (default: 0.9)')
# parser.add_argument('--sgd-no-nesterov', action='store_true', default=False,
#                     help='set nesterov=False in SGD optimizer')
# parser.add_argument('--weight-decay', type=float, default=0.0001,
#                     help='weight decay (default: 0.0001)')
# parser.add_argument('--clip-grad-norm', action='store_true', default=False,
#                     help='clip gradients of network')
# parser.add_argument('--clip-grad-max-norm', type=float, default=5.,
#                     help='value of max_norm in clip_grad_norm')
# parser.add_argument('--amp', action='store_true', default=False,
#                     help='Use automatic mixed precision training (torch.cuda.amp)')
# parser.add_argument('--apex-amp', action='store_true', default=False,
#                     help='Use NVIDIA Apex AMP mixed precision')

# # Learning rate schedule parameters
# parser.add_argument('--sched', default='step', type=str, 
#                     help='LR scheduler (default: "step"')
# parser.add_argument('--decay-epochs', type=float, default=3, 
#                     help='epoch interval to decay LR')
# parser.add_argument('--lr', type=float, default=0.01,
#                     help='learning rate (default: 0.01)')
# parser.add_argument('--warmup-lr', type=float, default=0.0001,
#                     help='warmup learning rate (default: 0.0001)')
# parser.add_argument('--min-lr', type=float, default=1e-5, 
#                     help='minimal learning rate (default: 1e-5)')
# parser.add_argument('--epochs', type=int, default=200, 
#                     help='number of epochs to train (default: 2)')
# parser.add_argument('--warmup-epochs', type=int, default=3, 
#                     help='epochs to warmup LR, if scheduler supports')
# parser.add_argument('--decay-rate', '--dr', type=float, 
#                     help='LR decay rate')
# parser.add_argument('--decay_by_epoch', action='store_true', default=False,
#                     help='decay LR by epoch, valid only for cosine scheduler')

# # Augmentation & regularization parameters
# parser.add_argument('--image-mean', type=float, nargs=3, default=None,
#                     help='Mean values of image normalization')
# parser.add_argument('--image-std', type=float, nargs=3, default=None,
#                     help='Std values of image normalization')
# parser.add_argument('--interpolation', type=str, default='bilinear', choices=['bilinear', 'bicubic'],
#                     help='Interpolation mode in image resize')
# parser.add_argument('--color-jitter', type=float, default=0.,
#                     help='Color jitter factor (default: 0.)')
# parser.add_argument('--train-interpolation', type=str, default='random',
#                     help='Training interpolation (random, bilinear, bicubic default: "random")')
# parser.add_argument('--aug-repeats', type=float, default=0,
#                     help='Number of augmentation repetitions (distributed training only) (default: 0)')
# parser.add_argument('--pin-mem', action='store_true', default=False,
#                     help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
# parser.add_argument('--cutout-length', type=int, default=0,
#                     help='Cutout length. Only used in CIFAR transforms')
# parser.add_argument('--aa', type=str, default=None,
#                     help='Use AutoAugment policy. "v0" or "original". (default: None)')

# parser.add_argument('--remode', type=str, default='const',
#                     help='Random erase mode (default: "const")')
# parser.add_argument('--drop', type=float, default=0.0,
#                     help='Dropout rate (default: 0.)')
# parser.add_argument('--drop-path-rate', type=float, default=0., 
#                     help='Drop path rate, (default: 0.)')
# parser.add_argument('--drop-path-strategy', type=str, default='const', choices=['const', 'linear'],
#                     help='Drop path rate update strategy, default: const')

# # Mixup
# parser.add_argument('--mixup', type=float, default=0.,
#                     help='mixup alpha, mixup enabled if > 0. (default: 0.8)')
# parser.add_argument('--cutmix', type=float, default=0.,
#                     help='cutmix alpha, cutmix enabled if > 0. (default: 1.0)')
# parser.add_argument('--cutmix-minmax', type=float, nargs='+', default=None,
#                     help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
# parser.add_argument('--mixup-prob', type=float, default=1.0,
#                     help='Probability of performing mixup or cutmix when either/both is enabled')
# parser.add_argument('--mixup-switch-prob', type=float, default=0.5,
#                     help='Probability of switching to cutmix when both mixup and cutmix enabled')
# parser.add_argument('--mixup-mode', type=str, default='batch',
#                     help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

# # Model Exponential Moving Average
# parser.add_argument('--model-ema', action='store_true', default=False,
#                     help='Enable tracking moving average of model weights')
# parser.add_argument('--model-ema-decay', type=float, default=0.9998,
#                     help='decay factor for model weights moving average (default: 0.9998)')

# # Misc
# parser.add_argument('--seed', type=int, default=42,
#                     help='random seed (default: 42)')
# parser.add_argument('--log-interval', type=int, default=50,
#                     help='how many batches to wait before logging training status')
# parser.add_argument('-j', '--workers', type=int, default=4,
#                     help='how many training processes to use (default: 1)')
# parser.add_argument('--experiment', default='exp', type=str, 
#                     help='name of train experiment, name of sub-folder for output')
# parser.add_argument('--slurm', action='store_true', default=False,
#                     help='Use slurm')
# parser.add_argument('--local_rank', default=0, type=int,
#                     help='local rank of current process in distributed running')
# parser.add_argument('--dist_port', default='12345', type=str,
#                     help='port for distributed communication')

# # KD

# parser.add_argument('--eps', type=float, default=2,
#                     help='adaptive enhence classification information')

# parser.add_argument('--patch_group', type=float, default=8,
#                     help='adaptive enhence classification information')

# parser.add_argument('--kd', type=str, default='diffkd',
#                     help='Knowledge distillation method. Default: disable')
# parser.add_argument('--teacher-model', type=str, default='',
#                     help='teacher model name')
# parser.add_argument('--teacher-pretrained', action='store_true',
#                     help='load pretrained model of teacher')
# parser.add_argument('--teacher-no-pretrained', action='store_false', dest='teacher_pretrained')
# parser.set_defaults(teacher_pretrained=True)
# parser.add_argument('--teacher-ckpt', type=str, default='',
#                     help='path to the ckpt of teacher model')
# parser.add_argument('--kd-loss-weight', type=float, default=1., 
#                     help='weight of kd loss')
# parser.add_argument('--ori-loss-weight', type=float, default=1., 
#                     help='weight of original loss')
# parser.add_argument('--teacher-module', type=str, default='',
#                     help='name of the teacher module used in kd. Default (""): use the output of model.')
# parser.add_argument('--student-module', type=str, default='',
#                     help='name of the student module used in kd. Default (""): use the output of model.')
# parser.add_argument('--kd-loss-kwargs', nargs='*', action=ParseKwargs)
# parser.add_argument('--distiller', default='ofa', type=str)

# # DBB
# parser.add_argument('--dbb', action='store_true', default=False,
#                     help='Use DBB')

# # DyRep
# parser.add_argument('--dyrep', action='store_true', default=False,
#                     help='Use DyRep')
# parser.add_argument('--dyrep-adjust-interval', type=int, default=10,
#                     help='how many epochs to rep & dep the dyrep model')
# parser.add_argument('--dyrep-max-adjust-epochs', type=int, default=100,
#                     help='after how many epochs the dyrep model will be fixed.')
# parser.add_argument('--dyrep-recal-bn-iters', type=int, default=20,
#                     help='how many iterations for recalibrating the bn states in dyrep')
# parser.add_argument('--dyrep-recal-bn-every-epoch', action='store_true', default=False,
#                     help='Recal BN after every epoch in DyRep')

# # EdgeNN
# parser.add_argument('--edgenn-config', type=str, default='',
#                     help='path to edgenn config')



parser.add_argument('--model', default='resnet18', type=str)
parser.add_argument('--checkpoint', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--teacher', default='deit_tiny_patch16_224', type=str)
parser.add_argument('--teacher-pretrained', default='', type=str)
parser.add_argument('--use-ema-teacher', action='store_true')
parser.add_argument('--teacher-ckpt', type=str, default='',
                     help='path to the ckpt of teacher model')
parser.add_argument('--student_is_cnn', action='store_true', default=True,
                     help='The student is cnn or other')

parser.add_argument('--distiller', default='ofa', type=str)
parser.add_argument('--gt-loss-weight', default=1., type=float)
parser.add_argument('--kd-loss-weight', default=1., type=float)

# KD parameters
parser.add_argument('--kd-temperature', default=1, type=float)

# OFA parameters
parser.add_argument('--ofa-eps', default=[1], nargs='+', type=float)
parser.add_argument('--ofa-stage', default=[1, 2, 3, 4], nargs='+', type=int)
parser.add_argument('--ofa-loss-weight', default=1, type=float)
parser.add_argument('--ofa-temperature', default=1, type=float)

# DIST parameters
parser.add_argument('--dist-beta', default=1, type=float)
parser.add_argument('--dist-gamma', default=1, type=float)
parser.add_argument('--dist-tau', default=1, type=float)

# DKD parameters
parser.add_argument('--dkd-alpha', default=1, type=float)
parser.add_argument('--dkd-beta', default=2, type=float)
parser.add_argument('--dkd-temperature', default=1, type=float)

# Correlation parameters
parser.add_argument('--correlation-scale', default=0.02, type=float)
parser.add_argument('--correlation-feat-dim', default=128, type=int)

# CRD parameters
parser.add_argument('--crd-feat-dim', default=128, type=int)
parser.add_argument('--crd-k', default=16384, type=int)
parser.add_argument('--crd-momentum', default=0.5, type=float)
parser.add_argument('--crd-temperature', default=0.07, type=float)

# RKD parameters
parser.add_argument('--rkd-distance-weight', default=25, type=float)
parser.add_argument('--rkd-angle-weight', default=50, type=float)
parser.add_argument('--rkd-eps', default=1e-12, type=float)
parser.add_argument('--rkd-squared', action='store_true', default=False)

# FitNet parameters
parser.add_argument('--fitnet-stage', default=[1, 2, 3, 4], nargs='+', type=int)
parser.add_argument('--fitnet-loss-weight', default=1, type=float)

# Misc
parser.add_argument('--speedtest', action='store_true')

parser.add_argument('--eval-interval', default=1, type=int)  # eval every 1 epochs before epochs * eval_interval_end
parser.add_argument('--eval-interval-end', default=0.75, type=float)
# ---------------------------------------------------------------------------------------

# Dataset parameters
parser.add_argument('--data-dir', '--data_dir', default='data/cifar100', type=str,
                     help='path to dataset')
parser.add_argument('--dataset', default='CIFAR100', type=str, choices=['cifar10', 'cifar100', 'imagenet'], 
                    help='Dataset to use')
parser.add_argument('--train-split', metavar='NAME', default='train',
                    help='dataset train split (default: train)')
parser.add_argument('--val-split', metavar='NAME', default='validation',
                    help='dataset validation split (default: validation)')
parser.add_argument('--dataset-download', action='store_true', default=False,
                    help='Allow download of dataset for torch/ and tfds/ datasets that support it.')
parser.add_argument('--class-map', default='', type=str, metavar='FILENAME',
                    help='path to class to idx mapping file (default: "")')
# parser.add_argument('--data-path', default='data/cifar100', type=str,
#                      help='Path to load dataset')
parser.add_argument('--num_classes', type=int, default=100,
                    help='model classes numbers (default: 100)')

# Model parameters
parser.add_argument('--pretrained', action='store_true', default=False,
                    help='Start with pretrained version of specified network (if avail)')
parser.add_argument('--initial-checkpoint', default='', type=str, metavar='PATH',
                    help='Initialize model from this checkpoint (default: none)')
parser.add_argument('--num-classes', type=int, default=1000, metavar='N',
                    help='number of label classes (Model default if None)')
parser.add_argument('--gp', default=None, type=str, metavar='POOL',
                    help='Global pool type, one of (fast, avg, max, avgmax, avgmaxc). Model default if None.')
parser.add_argument('--img-size', type=int, default=None, metavar='N',
                    help='Image patch size (default: None => model default)')
parser.add_argument('--input-size', default=None, nargs=3, type=int,
                    metavar='N N N',
                    help='Input all image dimensions (d h w, e.g. --input-size 3 224 224), uses model default if empty')
parser.add_argument('--crop-pct', default=None, type=float,
                    metavar='N', help='Input image center crop percent (for validation only)')
parser.add_argument('--mean', type=float, nargs='+', default=None, metavar='MEAN',
                    help='Override mean pixel value of dataset')
parser.add_argument('--std', type=float, nargs='+', default=None, metavar='STD',
                    help='Override std deviation of dataset')
parser.add_argument('--interpolation', default='', type=str, metavar='NAME',
                    help='Image resize interpolation type (overrides model)')
parser.add_argument('-b', '--batch-size', type=int, default=128, metavar='N',
                    help='Input batch size for training (default: 128)')
parser.add_argument('-vb', '--validation-batch-size', type=int, default=None, metavar='N',
                    help='Validation batch size override (default: None)')

# Optimizer parameters
parser.add_argument('--opt', default='sgd', type=str, metavar='OPTIMIZER',
                    help='Optimizer (default: "sgd"')
parser.add_argument('--opt-eps', default=None, type=float, metavar='EPSILON',
                    help='Optimizer Epsilon (default: None, use opt default)')
parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA',
                    help='Optimizer Betas (default: None, use opt default)')
parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                    help='Optimizer momentum (default: 0.9)')
parser.add_argument('--weight-decay', type=float, default=2e-5,
                    help='weight decay (default: 2e-5)')
parser.add_argument('--clip-grad', type=float, default=None, metavar='NORM',
                    help='Clip gradient norm (default: None, no clipping)')
parser.add_argument('--clip-mode', type=str, default='norm',
                    help='Gradient clipping mode. One of ("norm", "value", "agc")')
parser.add_argument('--layer-decay', type=float, default=None,
                    help='layer-wise learning rate decay (default: None)')

# Learning rate schedule parameters
parser.add_argument('--schedule', default=[60, 120, 150], type=int, nargs='+',help='decay epochs,use ciafar100 ')
parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER',
                    help='LR scheduler (default: "step"')
parser.add_argument('--lr', type=float, default=0.05, metavar='LR',
                    help='learning rate (default: 0.05)')
parser.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct',
                    help='learning rate noise on/off epoch percentages')
parser.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT',
                    help='learning rate noise limit percent (default: 0.67)')
parser.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV',
                    help='learning rate noise std-dev (default: 1.0)')
parser.add_argument('--lr-cycle-mul', type=float, default=1.0, metavar='MULT',
                    help='learning rate cycle len multiplier (default: 1.0)')
parser.add_argument('--lr-cycle-decay', type=float, default=0.5, metavar='MULT',
                    help='amount to decay each learning rate cycle (default: 0.5)')
parser.add_argument('--lr-cycle-limit', type=int, default=1, metavar='N',
                    help='learning rate cycle limit, cycles enabled if > 1')
parser.add_argument('--lr-k-decay', type=float, default=1.0,
                    help='learning rate k-decay for cosine/poly (default: 1.0)')
parser.add_argument('--warmup-lr', type=float, default=0.0001, metavar='LR',
                    help='warmup learning rate (default: 0.0001)')
parser.add_argument('--min-lr', type=float, default=1e-6, metavar='LR',
                    help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')
parser.add_argument('--epochs', type=int, default=300, metavar='N',
                    help='number of epochs to train (default: 300)')
parser.add_argument('--epoch-repeats', type=float, default=0., metavar='N',
                    help='epoch repeat multiplier (number of times to repeat dataset epoch per train epoch).')
parser.add_argument('--start-epoch', default=None, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--decay-epochs', type=float, default=100, metavar='N',
                    help='epoch interval to decay LR')
parser.add_argument('--warmup-epochs', type=int, default=3, metavar='N',
                    help='epochs to warmup LR, if scheduler supports')
parser.add_argument('--cooldown-epochs', type=int, default=0, metavar='N',
                    help='epochs to cooldown LR at min_lr, after cyclic schedule ends')
parser.add_argument('--patience-epochs', type=int, default=10, metavar='N',
                    help='patience epochs for Plateau LR scheduler (default: 10')
parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE',
                    help='LR decay rate (default: 0.1)')
parser.add_argument('--decay_by_epoch', action='store_true', default=False,
                    help='decay LR by epoch, valid only for cosine scheduler')

# Augmentation & regularization parameters
parser.add_argument('--no-aug', action='store_true', default=False,
                    help='Disable all training augmentation, override other train aug args')
parser.add_argument('--scale', type=float, nargs='+', default=[0.08, 1.0], metavar='PCT',
                    help='Random resize scale (default: 0.08 1.0)')
parser.add_argument('--ratio', type=float, nargs='+', default=[3. / 4., 4. / 3.], metavar='RATIO',
                    help='Random resize aspect ratio (default: 0.75 1.33)')
parser.add_argument('--hflip', type=float, default=0.5,
                    help='Horizontal flip training aug probability')
parser.add_argument('--vflip', type=float, default=0.,
                    help='Vertical flip training aug probability')
parser.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT',
                    help='Color jitter factor (default: 0.4)')
parser.add_argument('--aa', type=str, default=None, metavar='NAME',
                    help='Use AutoAugment policy. "v0" or "original". (default: None)'),
parser.add_argument('--aug-repeats', type=float, default=0,
                    help='Number of augmentation repetitions (distributed training only) (default: 0)')
parser.add_argument('--aug-splits', type=int, default=0,
                    help='Number of augmentation splits (default: 0, valid: 0 or >=2)')
parser.add_argument('--jsd-loss', action='store_true', default=False,
                    help='Enable Jensen-Shannon Divergence + CE loss. Use with `--aug-splits`.')
parser.add_argument('--bce-loss', action='store_true', default=False,
                    help='Enable BCE loss w/ Mixup/CutMix use.')
parser.add_argument('--bce-target-thresh', type=float, default=None,
                    help='Threshold for binarizing softened BCE targets (default: None, disabled)')
parser.add_argument('--reprob', type=float, default=0., metavar='PCT',
                    help='Random erase prob (default: 0.)')
parser.add_argument('--remode', type=str, default='pixel',
                    help='Random erase mode (default: "pixel")')
parser.add_argument('--recount', type=int, default=1,
                    help='Random erase count (default: 1)')
parser.add_argument('--resplit', action='store_true', default=False,
                    help='Do not random erase first (clean) augmentation split')
parser.add_argument('--mixup', type=float, default=0.0,
                    help='mixup alpha, mixup enabled if > 0. (default: 0.)')
parser.add_argument('--cutmix', type=float, default=0.0,
                    help='cutmix alpha, cutmix enabled if > 0. (default: 0.)')
parser.add_argument('--cutmix-minmax', type=float, nargs='+', default=None,
                    help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
parser.add_argument('--mixup-prob', type=float, default=1.0,
                    help='Probability of performing mixup or cutmix when either/both is enabled')
parser.add_argument('--mixup-switch-prob', type=float, default=0.5,
                    help='Probability of switching to cutmix when both mixup and cutmix enabled')
parser.add_argument('--mixup-mode', type=str, default='batch',
                    help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')
parser.add_argument('--mixup-off-epoch', default=0, type=int, metavar='N',
                    help='Turn off mixup after this epoch, disabled if 0 (default: 0)')
parser.add_argument('--smoothing', type=float, default=0.1,
                    help='Label smoothing (default: 0.1)')
parser.add_argument('--train-interpolation', type=str, default='random',
                    help='Training interpolation (random, bilinear, bicubic default: "random")')
parser.add_argument('--drop', type=float, default=0.0, metavar='PCT',
                    help='Dropout rate (default: 0.)')
parser.add_argument('--drop-connect', type=float, default=None, metavar='PCT',
                    help='Drop connect rate, DEPRECATED, use drop-path (default: None)')
parser.add_argument('--drop-path', type=float, default=None, metavar='PCT',
                    help='Drop path rate (default: None)')
parser.add_argument('--drop-block', type=float, default=None, metavar='PCT',
                    help='Drop block rate (default: None)')

# Batch norm parameters (only works with gen_efficientnet based models currently)
parser.add_argument('--bn-momentum', type=float, default=None,
                    help='BatchNorm momentum override (if not None)')
parser.add_argument('--bn-eps', type=float, default=None,
                    help='BatchNorm epsilon override (if not None)')
parser.add_argument('--sync-bn', action='store_true',
                    help='Enable NVIDIA Apex or Torch synchronized BatchNorm.')
parser.add_argument('--dist-bn', type=str, default='reduce',
                    help='Distribute BatchNorm stats between nodes after each epoch ("broadcast", "reduce", or "")')
parser.add_argument('--split-bn', action='store_true',
                    help='Enable separate BN layers per augmentation split.')

# Model Exponential Moving Average
parser.add_argument('--model-ema', action='store_true', default=False,
                    help='Enable tracking moving average of model weights')
parser.add_argument('--model-ema-force-cpu', action='store_true', default=False,
                    help='Force ema to be tracked on CPU, rank=0 node only. Disables EMA validation.')
parser.add_argument('--model-ema-decay', type=float, default=[0.9998], nargs='+',
                    help='decay factor for model weights moving average (default: 0.9998)')

# Misc
parser.add_argument('--seed', type=int, default=42, metavar='S',
                    help='random seed (default: 42)')
parser.add_argument('--worker-seeding', type=str, default='all',
                    help='worker seed mode (default: all)')
parser.add_argument('--log-interval', type=int, default=200, metavar='N',
                    help='how many batches to wait before logging training status')
parser.add_argument('--recovery-interval', type=int, default=0, metavar='N',
                    help='how many batches to wait before writing recovery checkpoint')
parser.add_argument('--checkpoint-hist', type=int, default=10, metavar='N',
                    help='number of checkpoints to keep (default: 10)')
parser.add_argument('-j', '--workers', type=int, default=8, metavar='N',
                    help='how many training processes to use (default: 4)')
parser.add_argument('--save-images', action='store_true', default=False,
                    help='save images of input bathes every log interval for debugging')
parser.add_argument('--amp', action='store_true', default=False,
                    help='use NVIDIA Apex AMP or Native AMP for mixed precision training')
parser.add_argument('--apex-amp', action='store_true', default=False,
                    help='Use NVIDIA Apex AMP mixed precision')
parser.add_argument('--native-amp', action='store_true', default=False,
                    help='Use Native Torch AMP mixed precision')
parser.add_argument('--no-ddp-bb', action='store_true', default=False,
                    help='Force broadcast buffers for native DDP to off.')
parser.add_argument('--pin-mem', action='store_true', default=False,
                    help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
parser.add_argument('--no-prefetcher', action='store_true', default=False,
                    help='disable fast prefetcher')
parser.add_argument('--output', default='', type=str, metavar='PATH',
                    help='path to output folder (default: none, current dir)')
parser.add_argument('--experiment', default='', type=str, metavar='NAME',
                    help='name of train experiment, name of sub-folder for output')
parser.add_argument('--eval-metric', default='top1', type=str, metavar='EVAL_METRIC',
                    help='Best metric (default: "top1"')
parser.add_argument('--tta', type=int, default=0, metavar='N',
                    help='Test/inference time augmentation (oversampling) factor. 0=None (default: 0)')
parser.add_argument("--local_rank", default=0, type=int)
parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
parser.add_argument('--use-multi-epochs-loader', action='store_true', default=False,
                    help='use the multi-epochs-loader to save time at the beginning of every epoch')

def parse_args():
    # Do we have a config file to parse?
    args_config, remaining = config_parser.parse_known_args()
    if args_config.config:
        with open(args_config.config, 'r') as f:
            cfg = yaml.safe_load(f)
            parser.set_defaults(**cfg)

    # The main arg parser parses the rest of the args, the usual
    # defaults will have been overridden if config file specified.
    args = parser.parse_args(remaining)


    # Cache the args as a text string to save them in the output dir later
    args_text = yaml.safe_dump(args.__dict__, default_flow_style=False)
    return args, args_text


