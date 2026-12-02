# 手写数字分类课程设计

## 内容

- `experiment.py`：真实训练、测试与结果绘图。
- `verify_results.py`：独立核对数据划分、预测与指标，无需重新训练。
- `results/metrics.csv`：80 条结果，包含模型、随机种子、噪声强度、准确率、Macro-F1、时间等。
- `results/summary.json`：均值和样本标准差。
- `results/data_and_split.npz`、`predictions.npz`：实验数据、固定划分和预测记录。
- `results/*.pt`：15 个神经网络的验证集最佳权重。
- `results/histories.json`：每轮训练损失和验证准确率。
- Word 和 PDF：六页中文技术报告，个人信息待补。

## 复现

建议 Python 3.13。打开终端，进入本文件所在文件夹，执行：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python experiment.py
.venv\Scripts\python verify_results.py
```

`experiment.py` 默认使用 CPU 四线程，不依赖 GPU。重新运行会覆盖 results 中同名结果。本次实测约几十秒完成训练，首次安装依赖需要更久；训练时间会随机器变化。数据由 scikit-learn 自带，无需另外下载。

Word 报告由 `build_report.py` 从结果生成，需要 python-docx。它不属于分类实验所必需的依赖。训练结果变化后应重新生成报告，并检查文字解释是否仍然匹配结果。

## 提交前补充

1. 在 Word 首页填入真实姓名、学号。
2. GitHub 上传不是强制要求。若上传，将仓库链接写入首页；否则保留如实说明。不要将 .venv 或 qa 目录上传。
3. 阅读报告和代码；至少运行一次 verify_results.py，并能解释训练、验证、测试的区别。
4. 保留报告中的 AI 辅助说明，按本人实际复核情况修改文字，不能声称完成未做过的工作。
5. 导出 PDF，确认 4–6 页，重命名为“学号-姓名.pdf”。截止 2026-12-20。作业原文的提交邮箱为 3220496854@qq.com；本项目未发送邮件或上传 GitHub。

## 理解本实验

- 这是 8×8 的 Digits 数据，不是 MNIST。
- SVM、MLP 和 CNN 共用训练/验证/测试划分（1077/360/360）。
- SVM 按验证集从 C=1,10 中选择；神经网络按验证集保存检查点。
- 五次训练只改变神经网络随机种子，不重新划分数据；标准差不是置信区间。
- CNN+noise 与 CNN 的主要控制因素为训练时是否加标准差 0.2 的高斯噪声。
- 所有方法使用同一份配对测试噪声；未评估多次噪声抽样或跨书写者泛化。
- SVM 干净测试准确率 98.61%，CNN 五次均值 97.22%；不预设深度模型必然获胜。

## 来源与工具

数据：https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

SVM：https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html

卷积层：https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html

指标：https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html

实现基于 NumPy、scikit-learn、PyTorch 与 Matplotlib，未复制其他学生或论文的实验结果。代码、实验执行和初稿由 OpenAI Codex 辅助完成，所有报告数值来自本目录保存的实际运行。
