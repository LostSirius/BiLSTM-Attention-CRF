# 基于 BiLSTM-Attention-CRF 的中文分词系统

> **同济大学 · 2025–2026 学年第二学期 · 《中文信息处理》课程作业**

本项目实现字符级 **BiLSTM + Multi-Head Self-Attention + 手写 CRF** 的中文分词（BMES 标注），在 PKU（SIGHAN 2005）语料上训练与评估，并提供命令行与 GUI（CustomTkinter）两种使用方式。

**远程仓库：** [github.com/LostSirius/BiLSTM-Attention-CRF](https://github.com/LostSirius/BiLSTM-Attention-CRF)

## 目录结构

| 文件夹 | 说明 |
|:---|:---|
| `1-源代码/` | Python 源码、`requirements.txt`、模型权重与训练数据 |
| `3-测试样例/` | PKU 测试集与[内置测试说明](3-测试样例/测试样例说明.md) |
| `4-实验报告/` | [中文分词系统实验报告（PDF）](4-实验报告/中文分词系统实验报告.pdf) |
| `5-其他相关文件/` | 课程相关参考资料（课件等） |

## 环境要求

- Python 3.10+（推荐 3.12）
- 依赖见 `1-源代码/requirements.txt`

## 快速开始

仓库已包含模型权重和词表，可以直接分词。建议先创建并激活虚拟环境。从仓库根目录执行以下命令，后续示例均在 `1-源代码` 目录下运行。

```bash
cd 1-源代码
python -m pip install -r requirements.txt

# 预期输出为 今天/天气/真/好
python predict.py sentence "今天天气真好"

# 按行分词，输入与输出必须是不同文件
python predict.py file ../3-测试样例/pku_test.utf8 output.txt

# 对比歧义和未登录词样例
python predict.py test

# 启动图形界面
python gui_app.py
```

## 复核分词表现

```bash
python predict.py --device cpu evaluate data/pku_test_gold.utf8
python -m unittest -v
```

第一条命令按词的起止位置统计全语料的精确率、召回率和 F1。第二条运行回归测试，覆盖 BMES 转换、跨越第 200 字的词、空语料和文件保护等情况。

[GitHub Actions](.github/workflows/ci.yml) 在推送和拉取请求时检查 Python 语法并运行单元测试，跳过训练和完整语料评估。仅运行这些检查时，可在 Linux 的 Python 3.12 虚拟环境中只安装 CPU 版 PyTorch。

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m compileall -q *.py
python -m unittest -v
```

使用仓库自带权重在 Python 3.12.7、PyTorch 2.7.0、CPU 上复核，两个口径使用相同模型和相同的 1,944 个非空句子。

| 评估范围 | 字符数 | 精确率 | 召回率 | F1 |
|:---|---:|---:|---:|---:|
| 完整 PKU 测试集 | 172,733 | 0.9324 | 0.9165 | 0.9244 |
| 旧版每句最多 200 字 | 156,596 | 0.9315 | 0.9151 | 0.9232 |

原有 192 句超过 200 字，截断会漏掉 16,137 字，还可能截断词。现在命令行、GUI 和训练后的独立测试都按完整句子评估。比较历史实验时请先核对评估范围，分数差异来自统计范围变化。

## 自行训练

```bash
python train.py --train_file data/pku_training.utf8 --test_file data/pku_test_gold.utf8 --epochs 10 --batch_size 128 --seed 42 --model_dir runs/pku
python predict.py --model_dir runs/pku sentence "今天天气真好"
```

- 训练默认写入 `runs/default`，预测和 GUI 默认读取随仓库提供的 `checkpoints`。重复训练会覆盖同一输出目录的模型和词表，请为需要保留的实验分别指定目录。
- 省略 `--train_file` 会使用 50 句内置演示语料。显式指定的语料文件必须存在。训练集和验证集的长度上限由 `--max_len` 控制，默认 200 字。
- `--seed` 控制随机划分和模型初始化。跨设备或 PyTorch 版本运行时，结果可能有所不同。

## 关于可执行文件

`2-可执行文件/ChineseSegmenter.exe` 体积超过 GitHub 单文件上限（100MB），**默认不提交到本仓库**。若需分发，可自行用 PyInstaller 从 `gui_app.py` 打包，或通过 GitHub **Releases** 上传附件。

## 学术诚信

本仓库内容仅用于课程作业展示与学习交流，转载请注明出处与课程信息。

## 许可证

本项目采用 **MIT License** 开源许可，详见仓库根目录 [`LICENSE`](LICENSE) 文件。
