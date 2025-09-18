# ProxSE

## Requirements
```
pip install -r requirements.txt
```

## Train & Test
```
python Trainer_dis_logist.py fit \
  -c configs/our-net-dis-loss.yaml \
  -c configs/datasets/sms_wsj_plus_single_channel.yaml

python Trainer_dis_logist.py fit \
  -c logs/SpatialNet/version_110/config.yaml \
  --ckpt_path=logs/SpatialNet/version_110/checkpoints/epoch17_metric5.7316.ckpt

python Trainer_dis_logist.py test \
  -c logs/SpatialNet/version_110/config.yaml \
  --ckpt_path=logs/SpatialNet/version_110/checkpoints/epoch17_metric5.7316.ckpt

python Trainer_dis_logist.py predict \
  -c logs/SpatialNet/version_110/config.yaml \
  --ckpt_path=logs/SpatialNet/version_110/checkpoints/epoch17_metric5.7316.ckpt

```
