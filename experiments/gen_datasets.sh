#!/usr/bin/env bash
#
# Generates the MedMNIST partitions used by the classification blocks. Every
# other task family has its own generator -- see the Datasets section of README.md.
#
# MedMNIST downloads in-project, into dataset/<name>/rawdata/.
#
#   python generate_MedMNIST.py <iid|noniid> <balance|-> <pat|dir|-> <flag> [alpha] [hard_forget_class]
#
# The output folder encodes any non-default setting: alpha -> <flag>_a<alpha>,
# a hard-forget target -> <flag>_hf, FL_NUM_CLIENTS -> <flag>_nc<n>.
set -e
cd "$(dirname "$0")/../dataset"

SETS="bloodmnist organamnist pathmnist dermamnist octmnist"

echo "===== main comparison: alpha=0.1, 20 clients ====="
for s in $SETS; do
  python generate_MedMNIST.py noniid - dir "$s"
done

echo "===== heterogeneity sweep: alpha in {0.5, 1.0} ====="
for s in $SETS; do
  python generate_MedMNIST.py noniid - dir "$s" 0.5
  python generate_MedMNIST.py noniid - dir "$s" 1.0
done

echo "===== client-count scaling: 50 and 100 clients ====="
for s in bloodmnist organamnist; do
  FL_NUM_CLIENTS=50  python generate_MedMNIST.py noniid - dir "$s"
  FL_NUM_CLIENTS=100 python generate_MedMNIST.py noniid - dir "$s"
done

echo
echo "Done. Not covered here (each needs its own source; see README.md):"
echo "  3D           python generate_medmnist3d.py"
echo "  segmentation python generate_seg.py {kvasirseg|cvcseg|isicseg}"
echo "  localization python generate_detect.py"
echo "  restoration  python generate_ldctmayo.py"
echo "  synthesis    python generate_synth_ixi.py"
echo "  registration python generate_reg.py"
echo "  VQA          python generate_vqa[_vlm|_gen|_gen_vlm].py --name {vqarad|slake|pathvqa}"
echo "  real sites   python generate_Camelyon17.py noniid - -"
