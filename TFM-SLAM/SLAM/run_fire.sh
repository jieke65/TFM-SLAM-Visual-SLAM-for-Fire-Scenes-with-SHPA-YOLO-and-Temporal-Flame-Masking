#!/bin/bash

pathDatasetEuroc='/mnt/hgfs/BaiduNetdiskDownload/hl/EuRoC_fire'
saveDir='/home/l/Project/ORB_MASK_SLAM3/test/fire_euroc'

mkdir -p "$saveDir"

seq="MH01"
dataset="MH_01_easy"

echo "====================================="
echo "Launching Fire-EuRoC MH01"
echo "Dataset: $dataset"
echo "====================================="

cd ~/Project/ORB_SLAM3

./Examples/Stereo/stereo_euroc \
./Vocabulary/ORBvoc.txt \
./Examples/Stereo/EuRoC.yaml \
"$pathDatasetEuroc"/"$dataset" \
./Examples/Stereo/EuRoC_TimeStamps/"$seq".txt \
dataset-"$seq"_fire

echo "------------------------------------"
echo "Evaluation $seq"

python3 evaluation/evaluate_ate_scale.py \
evaluation/Ground_truth/EuRoC_left_cam/"$seq"_GT.txt \
f_dataset-"$seq"_fire.txt \
--verbose \
--plot "$saveDir"/"$seq"_fire.pdf

mv f_dataset-"$seq"_fire.txt "$saveDir"/
mv kf_dataset-"$seq"_fire.txt "$saveDir"/

echo "Finished."
echo "Trajectory: $saveDir"
