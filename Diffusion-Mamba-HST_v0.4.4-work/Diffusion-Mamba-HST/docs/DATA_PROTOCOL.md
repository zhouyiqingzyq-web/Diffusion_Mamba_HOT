# 数据接入协议

> v0.4.1 正式协议已改为 training 全量 train / validation 全量 OPE，禁止另划 dev/test。参见 [最新 Codex 任务](CODEX_SERVER_TASK_v041.md) 与 configs/hot_training_validation.example.yaml。下文旧三划分仅用于历史复现。

manifest 是 JSON，root 可相对 manifest 所在目录或绝对路径：

```json
{
  "root": "/data/HOT",
  "sequences": [
    {
      "id": "train/seq_001",
      "group_id": "recording_001",
      "split": "train",
      "domain": "VIS16",
      "frames_glob": "train/seq_001/cubes/*.npy",
      "gt": "train/seq_001/groundtruth_rect.txt",
      "layout": "HWC",
      "value_scale": 1.0,
      "box_format": "xywh"
    }
  ]
}
```

这是格式示例，不是官方 HOT 目录映射。正式 manifest 必须包括 train/dev/test 三个分组；至少每个要运行的组包含有效序列。

- id 全局唯一；group_id 为同源录制/目标视频标识，禁止跨 split。不存在 group_id 时仅按 id 检查。frames 可为显式路径列表，或者 frames_glob 按自然数字顺序匹配。严格一帧一行 GT，逗号、分号、空格均可。
- x,y 为左上角，w,h 为长度，使用重建后的同一坐标系，零基像素坐标。需在外部转换 1-based 或原始马赛克坐标。
- layout HWC/CHW 用于 npy、npz、mat、tiff；npz/mat 提供 array_key（MAT v7.3/HDF5 当前不支持，请转换）。mosaic 用于单通道像素马赛克，必须提供 mosaic_shape 与 band_order（每个 [row,col] 明确对应输出的第几个波段）。不得臆造排列；如果传感器转换涉及额外标定/去马赛克，请先用官方工具离线转换。
- value_scale 和可选 value_offset 按传感器固定设置，不能根据单帧或测试分布重新估计。波段数量小于 max_bands 时仅补零，valid_bands 提供可选的布尔列表。wavelengths_nm 按实际每通道顺序提供；缺失使用相对序号并显式标记未知物理波长，不能作为已知波长物理规律来解释。
- absence 为可选文本（一行一个 0/1；1 表示不可见、不参加计分），w/h<=0 也视为无效。严格要求初始帧有效。
- 训练随机过去模板、最近有效过去标注加位置/尺度扰动后裁剪当前搜索区域。搜索目标不进入条件，不通过当前 GT 重新居中；出界目标视为训练负例（非响应型对象没有独立 absence head，故仅对有效定位计算回归，box 模式另有候选分数）。
- 测试固定第一帧模板，始终围绕上一帧预测裁剪。不进行在线 GT 回退。裁剪采用正方形上下文及 padding、双线性重采样，解码回原图像单位。
- 审计原始内容和归一化解码内容的精确重复，不能替代近重复/同源审计。没有权威 split 或波段映射时停止正式训练，先手工确认。
- 跨域评估需明确 --allow-external；执行前对训练和外域评估序列的总清单再次审计防止交叉污染。
