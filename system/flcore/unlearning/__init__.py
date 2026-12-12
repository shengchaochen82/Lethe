from flcore.unlearning.base import UnlearnServer
from flcore.unlearning.retrain import FedUnlearnRetrain, FedUnlearnFinetune
from flcore.unlearning.ascent import FedUnlearnGA, FedUnlearnPGA, FedUnlearnPUF
from flcore.unlearning.replay import FedEraser, FedUnlearnFedRecovery
from flcore.unlearning.distillation import FedUnlearnFedQUIT
from flcore.unlearning.pruning import FedUnlearnPrune
from flcore.unlearning.noise import FedUnlearnDNI, FedUnlearnBFU
from flcore.unlearning.overwriting import FedUnlearnNoT, FedUnlearnFUSED
from flcore.unlearning.projection import FedUnlearnFedCARE
from flcore.unlearning.fucrt import FedUnlearnFUCRT
from flcore.unlearning.fedau import FedUnlearnFedAU

METHODS = {cls.__name__: cls for cls in (
    FedUnlearnRetrain,
    FedUnlearnGA,
    FedUnlearnPGA,
    FedUnlearnPUF,
    FedEraser,
    FedUnlearnFedRecovery,
    FedUnlearnFedQUIT,
    FedUnlearnPrune,
    FedUnlearnDNI,
    FedUnlearnBFU,
    FedUnlearnNoT,
    FedUnlearnFUSED,
    FedUnlearnFedCARE,
    FedUnlearnFinetune,
    FedUnlearnFUCRT,
    FedUnlearnFedAU,
)}
