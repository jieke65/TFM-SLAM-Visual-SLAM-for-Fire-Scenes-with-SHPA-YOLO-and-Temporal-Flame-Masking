# TFM-SLAM-Visual-SLAM-for-Fire-Scenes-with-SHPA-YOLO-and-Temporal-Flame-Masking
This paper proposes TFM-SLAM, a flame-aware framework integrating SHPA-YOLO, temporally stabilized semantic masks, and the ORB-SLAM3 tracking frontend.Source code for the paper:TFM-SLAM: Visual SLAM for Fire Scenes with SHPA-YOLO and Temporal Flame Masking. Manuscript ID: IEEE LATAM Submission ID: 11468
## Author：
 - Lei Huang
 - Ying Xiang
## Affiliation:
 - Lei Huang and Ying Xiang are with the Guangdong University of Technology.
<img width="2003" height="1041" alt="Overall flowchart" src="https://github.com/user-attachments/assets/fbfa6904-04ed-43a0-9a06-c112b2971179" />
![Uploading Network.jpg…]()

## Project Structure
├── TFM-SLAM/SHPA-YOLO/train.py # Training script  
├── TFM-SLAM/Temporal mask processing # The code for performing temporal masking using Kalman filtering  
├── TFM-SLAM/SLAM # The part of the code that includes the mask channel
├── TFM-SLAM/SHPA-YOLO/models # YAML file containing various YOLO configurations and comparison experiments 
├── README.md # Project documentation  
## Dataset
Please download the dataset（FSD：For flame segmentation training）, and decompress it at the root folder of this repository. The dataset can be found [here](https://github.com/suyixuan123s/Fire-Segmentation-Dataset).
## Environment
a.Please run environment. yml while ensuring that the software system has Conda.
- python=3.10.15
- torch==2.5.1+cu121
- pip=24.2
```
conda env create -f environment.yml
```
b.Furthermore, the EuRoc_fire synthetic dataset used for SLAM verification can be found at the following link: https://pan.baidu.com/s/1qvEKoawIvjaUKYqc9GO38A
The extraction code is: FSD2
## Run
```
Run TFM-SLAM/SHPA-YOLO/train.py
```









