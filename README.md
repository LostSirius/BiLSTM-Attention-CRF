# 中文分词 · BiLSTM-Attention-CRF

[![CPU 回归测试](https://github.com/LostSirius/BiLSTM-Attention-CRF/actions/workflows/ci.yml/badge.svg)](https://github.com/LostSirius/BiLSTM-Attention-CRF/actions/workflows/ci.yml)

用 PyTorch 为中文句子划分词边界。仓库附带模型和词表，安装 PyTorch 后即可离线使用。随附模型在完整 PKU 测试集上的词级 **F1 为 0.9244**。

```text
我们在同济大学学习中文信息处理。
我们 / 在 / 同济大学 / 学习 / 中文 / 信息 / 处理 / 。
```

[快速开始](#快速开始) · [Python 接口](#python-接口) · [完整评估](#复核分词表现) · [自行训练](#自行训练) · [实验报告 PDF](4-实验报告/中文分词系统实验报告.pdf)

同济大学 2025–2026 学年第二学期《中文信息处理》课程作业。模型使用字符级 BiLSTM、多头自注意力和手写 CRF 预测 BMES 标签，再把字符合并成词。

## 快速开始

建议使用 Python 3.12 的独立虚拟环境，源码要求 Python 3.10 或更高版本。在 Windows 或 Linux 上用 CPU 运行示例，可以执行以下命令。

```bash
git clone https://github.com/LostSirius/BiLSTM-Attention-CRF.git
cd BiLSTM-Attention-CRF/1-源代码
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python predict.py --device cpu sentence "我们在同济大学学习中文信息处理。"
```

预期输出的最后一行是 `分词结果: 我们/在/同济大学/学习/中文/信息/处理/。`。已有适用的 PyTorch 环境时，可直接执行最后一条命令。下文示例都在 `1-源代码` 目录中运行。

## Python 接口

在交互式 Python 或自己的脚本中初始化一次，即可处理多个句子。程序默认在 `predict.py` 同级的 `checkpoints/` 中寻找模型和词表。

```python
from predict import Segmenter

seg = Segmenter(device="cpu")
print(seg.cut("研究生命的起源"))
# ['研究', '生命', '的', '起源']

for words in seg.cut_many(["今天天气真好", "", "研究生命的起源"]):
    print(words)
# ['今天', '天气', '真', '好']
# []
# ['研究', '生命', '的', '起源']
```

- `cut` 直接返回词列表，输入中原有的斜杠也会保留。首尾空白会去掉，空句返回 `[]`。
- `cut_many` 接受字符串序列或逐行读取的文件对象。它默认每批处理 16 句，按原顺序逐句返回词列表。若句子较长，可将 `batch_size` 调小以节省内存。
- 使用自己的模型时，传入 `Segmenter(model_dir="runs/pku", device="cpu")`。省略 `device` 时，有 CUDA 就使用 CUDA，否则使用 CPU。

### 按原文位置高亮分词

要给原文加标注，可以直接用每个词的起止位置切片。即使同一个词出现多次，也能分别定位。

```python
text = "  研究生命的起源"
spans = seg.cut_with_offsets(text)
print(spans[0])  # {'text': '研究', 'start': 2, 'end': 4}
assert all(text[s["start"]:s["end"]] == s["text"] for s in spans)
```

`start` 从 0 开始，`end` 不包含在词内。索引按 Python 字符串的 Unicode 码点计算，前导空格计入位置。首尾空白不生成词，内部空白保留。转给 JavaScript 等使用 UTF-16 索引的程序时，请先换算含 emoji 等字符的偏移量。

## 文件处理与图形界面

输入文件使用 UTF-8 编码，每行一句，可带 BOM。输出保留空行，输入与输出必须是不同文件。程序会先在输出目录写入临时文件，全部处理成功后再替换目标文件。若输入编码错误或中途推理失败，之前的结果会保留。

```bash
python predict.py file ../3-测试样例/pku_test.utf8 output.txt --batch-size 16

# 将结果继续交给程序处理，保留原文中的斜杠
python predict.py sentence "输入/输出" --json
python predict.py file ../3-测试样例/pku_test.utf8 tokens.jsonl --jsonl

# 同时保留词和原文位置
python predict.py sentence "  研究生命的起源" --offsets
python predict.py file ../3-测试样例/pku_test.utf8 spans.jsonl --offsets

# 逐句输入，或查看歧义和未登录词样例
python predict.py interactive
python predict.py test

# 安装完整依赖后启动图形界面
python -m pip install -r requirements.txt
python gui_app.py
```

`sentence --json` 只向标准输出写一个 JSON 词列表。`file --jsonl` 在文件中每行写一个词列表，空行写成 `[]`。可直接对每行调用 `json.loads(line)`，无需猜测斜杠是词边界还是原文内容。

`--offsets` 单独使用。单句输出 JSON 数组，文件输出 JSON Lines，每行的位置都从 0 重新计算，文件起始的 BOM 和行尾换行符不计入位置，空行输出 `[]`。两种模式的词对象都含 `text`、`start`、`end` 三个字段。

文件模式按长度相近的句子组批，在写入前还原行序。默认每次只看 256 行，最多看 512 行。`cut_many` 仍按传入的批大小读取，适合需要尽快拿到第一批结果的场景。长句会减小实际批量，单句保留全文。普通推理调用 PyTorch 的缩放点积注意力，训练和图形界面保留显式权重计算，便于检查各个注意力头。

## 复核分词表现

```bash
python predict.py --device cpu evaluate data/pku_test_gold.utf8
python predict.py --device cpu evaluate data/pku_test_gold.utf8 --json
```

两条命令任选其一。评估要求每行一句、词间用空白分隔。程序逐句比较词的起止位置，汇总全语料的命中数后计算精确率、召回率和 F1。加 `--json` 后，标准输出只含 JSON，另附语料文件名、模型目录名、设备、批大小以及 Python 和 PyTorch 版本，便于保存并比较实验。

下表使用随附权重和 PKU（SIGHAN 2005）测试集，在 Python 3.12.7、PyTorch 2.7.0 和 CPU 上复核。两个口径使用相同的 1,944 个非空句子。

| 评估范围 | 字符数 | 精确率 | 召回率 | F1 |
|:---|---:|---:|---:|---:|
| 完整 PKU 测试集 | 172,733 | 0.9324 | 0.9165 | 0.9244 |
| 旧版每句最多 200 字 | 156,596 | 0.9315 | 0.9151 | 0.9232 |

原有 192 句超过 200 字，截断会漏掉 16,137 字，还可能截断词。现在命令行、GUI 和训练后的独立测试都按完整句子评估。比较历史实验时请先核对评估范围，分数差异来自统计范围变化。

运行 `python -m unittest -v` 可复核 BMES 转换、跨越第 200 字的词、分批预测、Unicode 字符区间、JSON 输出及文件保护。测试还会穷举短序列的所有路径核对 Viterbi 得分，并对照训练和推理两种注意力计算。[GitHub Actions](.github/workflows/ci.yml) 在推送和拉取请求时检查 Python 语法并运行这些测试，跳过训练和完整语料评估。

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

## 课程资料

| 目录 | 内容 |
| --- | --- |
| [1-源代码](1-源代码/) | [模型实现](1-源代码/model.py)、[分词入口](1-源代码/predict.py)、[训练脚本](1-源代码/train.py)、词表、权重与语料 |
| [3-测试样例](3-测试样例/) | PKU 测试集与[内置测试说明](3-测试样例/测试样例说明.md) |
| [4-实验报告](4-实验报告/) | [中文分词系统实验报告（PDF）](4-实验报告/中文分词系统实验报告.pdf) |
| [5-其他相关文件](5-其他相关文件/) | 课程相关参考资料 |

## 学术诚信

本仓库内容仅用于课程作业展示与学习交流，转载请注明出处与课程信息。

## 许可证

本项目采用 **MIT License** 开源许可，详见仓库根目录 [`LICENSE`](LICENSE) 文件。
