#!/usr/bin/env python
import copy
import torch
import torch.nn as nn
import argparse
import os
import time
import random
import warnings
import numpy as np
import logging

from flcore.servers.serveravg import FedAvg

from flcore.unlearning import METHODS
from flcore.trainmodel.factory import build_model
from flcore.trainmodel.models import BaseHeadSplit

logger = logging.getLogger()
logger.setLevel(logging.ERROR)

warnings.simplefilter("ignore")
torch.manual_seed(0)

def run(args):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    import utils.unlearn_utils as _U
    _U.set_task(args.dataset)

    time_list = []
    model_str = args.model

    for i in range(args.prev, args.times):
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        args.model = model_str
        build_model(args)
        print(args.model)

        if args.algorithm == "FedAvg":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedAvg(args, i)

        elif args.algorithm in METHODS:
            if hasattr(args.model, "fc"):
                args.head = copy.deepcopy(args.model.fc)
                args.model.fc = nn.Identity()
                args.model = BaseHeadSplit(args.model, args.head)
            server = METHODS[args.algorithm](args, i)

        else:
            raise NotImplementedError

        server.train()

        time_list.append(time.time()-start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")
    

    print("All done!")

if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()

    general = parser.add_argument_group("general")
    general.add_argument('-go', "--goal", type=str, default="test",
                         help="The goal for this experiment")
    general.add_argument('-sd', "--seed", type=int, default=0,
                         help="Global random seed (torch/numpy/random) for reproducible multi-seed runs")
    general.add_argument('-dev', "--device", type=str, default="cuda",
                         choices=["cpu", "cuda"])
    general.add_argument('-did', "--device_id", type=str, default="0")
    general.add_argument('-t', "--times", type=int, default=1,
                         help="Running times")
    general.add_argument('-pv', "--prev", type=int, default=0,
                         help="Previous Running times")
    general.add_argument('-eg', "--eval_gap", type=int, default=1,
                         help="Rounds gap for evaluation")
    general.add_argument('-sfn', "--save_folder_name", type=str, default='items')

    data = parser.add_argument_group("data and model")
    data.add_argument('-data', "--dataset", type=str, default="MNIST")
    data.add_argument('-ncl', "--num_classes", type=int, default=10)
    data.add_argument('-m', "--model", type=str, default="CNN")

    fl = parser.add_argument_group("federated training")
    fl.add_argument('-algo', "--algorithm", type=str, default="FedAvg")
    fl.add_argument('-nc', "--num_clients", type=int, default=20,
                    help="Total number of clients")
    fl.add_argument('-gr', "--global_rounds", type=int, default=2000)
    fl.add_argument('-lbs', "--batch_size", type=int, default=10)
    fl.add_argument('-lr', "--local_learning_rate", type=float, default=0.005,
                    help="Local learning rate")
    fl.add_argument('-ld', "--learning_rate_decay", type=bool, default=False)
    fl.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)
    fl.add_argument('-ls', "--local_epochs", type=int, default=1, 
                    help="Multiple update steps in one local epoch.")
    fl.add_argument('-jr', "--join_ratio", type=float, default=1.0,
                    help="Ratio of clients per round")
    fl.add_argument('-rjr', "--random_join_ratio", type=bool, default=False,
                    help="Random ratio of clients per round")
    fl.add_argument('-tc', "--top_cnt", type=int, default=100, 
                    help="For auto_break")
    fl.add_argument('-ab', "--auto_break", type=bool, default=False)
    fl.add_argument('-nnc', "--num_new_clients", type=int, default=0)
    fl.add_argument('-ften', "--fine_tuning_epoch_new", type=int, default=0)
    fl.add_argument('-fs', "--few_shot", type=int, default=0)
    fl.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0,
                    help="Rate for clients that train but drop out")
    fl.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0,
                    help="The rate for slow clients when training locally")
    fl.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0,
                    help="The rate for slow clients when sending global model")
    fl.add_argument('-ts', "--time_select", type=bool, default=False,
                    help="Whether to group and select clients at each round according to time cost")
    fl.add_argument('-tth', "--time_threthold", type=float, default=10000,
                    help="The threthold for droping slow clients")

    req = parser.add_argument_group("forgetting request")
    req.add_argument('-ug', "--unlearn_granularity", type=str, default="client",
                     choices=["client", "class", "sample"],
                     help="Granularity of forgetting: client / class / sample")
    req.add_argument('-ufc', "--forget_clients", type=str, default="0",
                     help="Comma-separated client ids to forget (client/sample granularity)")
    req.add_argument('-ufcls', "--forget_classes", type=str, default="0",
                     help="Comma-separated class labels to forget (class granularity)")
    req.add_argument('-usr', "--forget_sample_ratio", type=float, default=0.1,
                     help="Fraction of in-scope clients' samples to forget (sample granularity)")
    req.add_argument('-useed', "--unlearn_seed", type=int, default=0,
                     help="Seed for the (reproducible) forget/retain split")
    req.add_argument('-seqc', "--sequential_clients", type=str, default="",
                     help="Comma-separated client ids to forget sequentially (e.g. 0,1,2)")

    proto = parser.add_argument_group("unlearning protocol and evaluation")
    proto.add_argument('-ptr', "--pretrain_rounds", type=int, default=0,
                       help="FL rounds before unlearning (0 => use global_rounds)")
    proto.add_argument('--no_pretrain_cache', dest='pretrain_cache', action='store_false',
                       help="Disable reusing a cached pretrained model across unlearning methods")
    proto.add_argument('-ue', "--unlearn_epochs", type=int, default=5,
                       help="Local epochs for the unlearning step (ascent/calibration)")
    proto.add_argument('-ulr', "--unlearn_lr", type=float, default=0.0,
                       help="LR for the unlearning step (0 => use local_learning_rate)")
    proto.add_argument('-rr', "--recovery_rounds", type=int, default=5,
                       help="FedAvg rounds on retain data to restore utility after unlearning")
    proto.add_argument('-crr', "--compute_retrain_reference", action="store_true",
                       help="Also retrain from scratch to report distance/speedup vs the gold standard")
    proto.add_argument('-rle', "--relearn_eval", action="store_true",
                       help="After unlearning, fine-tune on forget data to measure relearn-durability")
    proto.add_argument('-rlep', "--relearn_epochs", type=int, default=3,
                       help="Epochs for the relearn-durability probe")
    proto.add_argument('-savemodel', "--save_model_seg", action="store_true",
                       help="Save the unlearned (and pre-unlearn) model for segmentation case-study figures")

    hp = parser.add_argument_group("method hyperparameters")
    hp.add_argument('-pgar', "--pga_radius", type=float, default=10.0,
                    help="L2-ball radius for projected gradient ascent (FedUnlearnPGA)")
    hp.add_argument('-prr', "--prune_ratio", type=float, default=0.1,
                    help="Fraction of representation dims to prune (FedUnlearnPrune)")
    hp.add_argument('-pufe', "--puf_eta", type=float, default=1.0,
                    help="PUF: scale for the negated pseudo-gradient")
    hp.add_argument('-kdt', "--kd_temperature", type=float, default=4.0,
                    help="FedQUIT: KD temperature for the virtual-teacher distillation")
    hp.add_argument('-dnisig', "--dni_sigma", type=float, default=0.1,
                    help="FedDNI: diffusive-noise std (relative to each tensor's std)")
    hp.add_argument('-fusedl', "--fused_layers", type=int, default=2,
                    help="FUSED: number of critical layers to overwrite (base frozen)")
    hp.add_argument('-frsig', "--fr_sigma", type=float, default=0.01,
                    help="FedRecovery: DP Gaussian-noise std (relative to each tensor's std)")
    hp.add_argument('-bfubeta', "--bfu_beta", type=float, default=0.05,
                    help="BFU: KL-anchor (posterior) weight")
    hp.add_argument('-bfuur', "--bfu_unlearn_rate", type=float, default=0.05,
                    help="BFU: unlearn rate (forget-loss ascent strength; anchor brakes it)")
    hp.add_argument('-fucrtR', "--fucrt_rounds", type=int, default=20,
                    help="FUCRT: number of unlearning rounds")
    hp.add_argument('-fucrtl1', "--fucrt_lambda1", type=float, default=0.3,
                    help="FUCRT: weight of the cross-class fusion loss")
    hp.add_argument('-fucrtl2', "--fucrt_lambda2", type=float, default=0.3,
                    help="FUCRT: weight of the auxiliary prototype fusion loss")
    hp.add_argument('-fucrttau', "--fucrt_tau", type=float, default=0.07,
                    help="FUCRT: contrastive temperature")
    hp.add_argument('-fucrttp', "--fucrt_tp", type=float, default=0.5,
                    help="FUCRT: relative threshold on the summed probabilities for target selection")
    hp.add_argument('-fedaualpha', "--fedau_alpha", type=float, default=0.9,
                    help="FedAU: weight of the auxiliary head (client and sample level)")
    hp.add_argument('-fedaugamma', "--fedau_gamma", type=float, default=0.5,
                    help="FedAU: client-level mixing of the two heads")
    hp.add_argument('-fedaurec', "--fedau_recovery", action="store_true",
                    help="FedAU: append the shared recovery rounds on retained clients")

    bd = parser.add_argument_group("backdoor probe")
    bd.add_argument('-bd', "--backdoor", action="store_true",
                    help="Plant a backdoor in the forget client(s) during pre-training")
    bd.add_argument('-bdt', "--backdoor_target", type=int, default=0,
                    help="Backdoor target label")
    bd.add_argument('-bdr', "--backdoor_ratio", type=float, default=0.5,
                    help="Fraction of a forget client's batch to poison")
    bd.add_argument('-trv', "--trigger_value", type=float, default=2.0,
                    help="Pixel value of the backdoor trigger patch")
    bd.add_argument('-trs', "--trigger_size", type=int, default=3,
                    help="Side length (pixels) of the backdoor trigger patch")

    parser.set_defaults(pretrain_cache=True)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not avaiable.\n")
        args.device = "cpu"

    print("=" * 50)
    for arg in vars(args):
        print(arg, '=',getattr(args, arg))
    print("=" * 50)

    run(args)

    
