# 基于 BiLSTM-Attention-CRF 的中文分词系统

> **同济大学 · 2025–2026 学年第二学期 · 《中文信息处理》课程作业**

本项目实现字符级 **BiLSTM + Multi-Head Self-Attention + 手写 CRF** 的中文分词（BMES 标注），在 PKU（SIGHAN 2005）语料上训练与评估，并提供命令行与 GUI（CustomTkinter）两种使用方式。

## 目录结构

| 文件夹 | 说明 |
|:---|:---|
| `1-源代码/` | Python 源码、`requirements.txt`、模型权重与训练数据 |
| `2-可执行文件/` | Windows 独立程序（体积较大，未纳入 Git，见下方说明） |
| `3-测试样例/` | PKU 测试集与内置测试说明 |
| `4-实验报告/` | `report.md` 与配图 |
| `5-其他相关文件/` | 课程相关参考资料（课件等） |

## 环境要求

- Python 3.10+（推荐 3.12）
- 依赖见 `1-源代码/requirements.txt`

## 快速开始

```bash
cd 1-源代码
pip install -r requirements.txt

# 训练（示例）
python train.py --train_file data/pku_training.utf8 \
                --test_file data/pku_test_gold.utf8 \
                --epochs 10 --batch_size 128

# 单句分词
python predict.py sentence "今天天气真好"

# 内置歧义 / OOV 测试
python predict.py test

# GUI
python gui_app.py
```

详细说明见 `4-实验报告/report.md` 第 4.6 节。

## 关于可执行文件

`2-可执行文件/ChineseSegmenter.exe` 体积超过 GitHub 单文件上限（100MB），**默认不提交到本仓库**。若需分发，可自行用 PyInstaller 从 `gui_app.py` 打包，或通过 GitHub **Releases** 上传附件。

## 学术诚信

本仓库内容仅用于课程作业展示与学习交流，转载请注明出处与课程信息。

## 许可证

本项目采用 **MIT License** 开源许可，详见仓库根目录 [`LICENSE`](LICENSE) 文件。

## 推送到 GitHub

1. 在 GitHub 新建仓库，名称可填 **「基于 BiLSTM-Attention-CRF 的中文分词系统」**（或英文如 `BiLSTM-Attention-CRF-Chinese-Segmentation`）。
2. 在本项目根目录执行（将 `YOUR_USERNAME` 与仓库名换成你的）：

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

若 GitHub 默认分支为 `master`，可先执行 `git branch -M main` 再推送。
