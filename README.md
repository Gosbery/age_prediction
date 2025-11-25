# Age Prediction Web Service

年龄预测 Web 服务。  
基于 ResNet50 + 多任务学习，输入人脸图像，输出：

- 年龄均值预测（age, age_rounded）
- 年龄不确定性（age_sigma）
- 性别分支的第 0 类概率（gender_prob_index0）

模型在 UTKFace 等人脸数据集上离线训练（Keras/TensorFlow），导出为 ONNX，在推理阶段通过 Flask + ONNX Runtime 提供 HTTP API，并支持 Docker 部署。

---

## 1. 技术栈

**Model & Training**

- TensorFlow / Keras（ResNet50 作为 backbone）
- 多头输出：
  - `age_output`: `[mu, raw_var]`，使用高斯负对数似然作为年龄回归 loss
  - `gender_output`: 2-way softmax 性别分类
- 自定义损失与指标：
  - `gaussian_nll`（高斯 NLL，建模年龄预测的不确定性）
  - `age_mae`（基于 mu 的 MAE）

**Serving & Deployment**

- ONNX + ONNX Runtime（CPU 推理）
- Flask（RESTful API）
- Docker（基于 `python:3.10-slim` 的轻量镜像）
- Pillow、NumPy 等基础图像处理与数值计算库

---

## 2. 项目结构

```text
age_prediction/
├─ models/
│   ├─ resnet50.h5        # 训练好的 Keras 模型（离线产物）
│   └─ age_model.onnx     # 导出的 ONNX 模型（在线推理使用）
├─ src/
│   ├─ export_to_onnx.py  # Keras -> ONNX 导出脚本
│   ├─ test_onnx_inference.py  # 本地命令行 ONNX 推理测试
│   └─ app.py             # Flask Web API（/health, /predict）
├─ demo/
│   └─ sample_1.png       # 示例人脸图片，用于本地 / 容器测试
├─ requirements.txt       # 项目依赖（CPU 版本）
├─ Dockerfile             # Docker 构建配置
└─ .dockerignore          # Docker 构建上下文忽略文件
