# APAU U2-Dizi 竹笛独奏评测

U2-Dizi 是可离线运行的独立竹笛评测包。任务包括六条候选参考轨审计、两条连续独奏片段的技法标定，以及五道以听辨证据为基础的制作与标注决策题。APAU v3.1 / MU v2.6 评分共 100 分，其中程序评分 70 分，文本评分 30 分。 [定版设计](DESIGN_U2_DIZI.md) · [英文说明](README.md)

## 真实音频与零伪造原则

八条 WAV 全部取自专业演奏家的真实棚录。题目的声学难点来自自然演奏、技法共现和活跃平吹乐句。处理限于连续截取、双声道平均混为单声道、多相滤波重采样、15 毫秒 Hann 边缘淡入淡出和整段统一增益。两条独奏保留原始动态。

| 实测指标 | 结果 |
| --- | --- |
| 文件数与编码 | 8 条，48,000 Hz，24-bit PCM，单声道 WAV |
| 总时长 | 99.66 秒，上限 180.0 秒 |
| Part A | 6 条共 21.66 秒，每条 RMS 为 −20.00 dBFS |
| Part A 峰值 | −14.18 至 −5.26 dBFS |
| Part B | 40.00 秒和 38.00 秒，峰值均为 −1.50 dBFS |
| 标注核验 | 15 个官方 CSV、14 条 Part B 事件、4 个指定窗 |

八条切片均完整包含与其相交的官方标注。复合参考轨切片 `63.10–66.85` 秒完整包含 `63.138775510–66.820408163` 秒的两条同起止标注。源标注核验确认 `tw_03` 包含两条指颤音标注、`tw_04` 的气震音覆盖率至少为 80%。 [私有真值报告](u2_dizi_qa/private/gt_report.md)

## 命令行

使用已具备 `requirements.txt` 中三个依赖的 Python 3.10 或更高版本。从项目根目录执行，`staging_cbf/` 中按归档相对路径放置 3 个源 WAV 和 15 个 CSV。构建、音频核验、评分和测试均可离线运行。

```sh
python -m apau_dizi build-task --source-root staging_cbf --task-dir u2_dizi_qa
python -m apau_dizi check-audio u2_dizi_qa
python -m apau_dizi verify-baselines --task-dir u2_dizi_qa --work-dir work_real_baselines
python -m unittest discover -s tests -v
```

在可联网机器上可下载 `required_assets()` 列出的 18 个归档成员。下载程序使用 HTTP 206 范围请求并校验 CRC32。

```sh
python -m apau_dizi fetch-assets --source-root staging_cbf
```

将 `u2_dizi_qa/input/` 提供给答题者。目录包含中文题面、音频、待判时间窗和 JSON Schema。独立诊断 JSON 可在 `part_c_rationales` 填写 `q1` 至 `q5` 的理由。Markdown 答卷可先写理由，在末尾用 `定量结果` 标题和 `json` 代码块提交诊断。`private/` 目录保存真值、生成的评分表、诱饵区及核验报告。

```sh
python -m apau_dizi dump-rubric --output rubric.json
python -m apau_dizi eval-u2 --task-dir u2_dizi_qa --answer diagnosis.md --simulate-judges
python -m apau_dizi eval-u2 --task-dir u2_dizi_qa --answer diagnosis.md --judge-results judges.json --output score.json
```

## 评分

程序逐条一对一匹配事件，以全局精确率分别结合 L1 和 L2 召回率。超出 40.00 秒音轨范围或时长超过 10 秒的预测计为误报。Rule A 会拒绝 IoU 或交集占较短事件的比例达到 60% 的互斥标签。两条事件均不超过 0.50 秒且中心间距不超过 0.12 秒时，互斥标签也计为误报。`音高震音` 与 `气震音` 允许共现。同一时刻叠加三种不同标签时，相关预测均计为误报。

Part A 的标杆选择分要求轨道、技法和处置均正确。音名核验以全部三个真值锚点为分母，将提交的音名换算为 MIDI 值，再与实测连续 MIDI 比较，容差为一个半音。重复 ID 的窗口得零分，任一原始 `tw_01` 行错标都可触发平吹误报扣分。

评分表列明各道 Part C 题的真值、通过与失败条件及证据锚点。C2 要求阴性对照窗精确命中、平吹诱饵区零误报、L1 召回率至少为 25%。C4 和 C5 要求两条已匹配的预测实际重叠，交集至少覆盖较短事件的 50%。每题还需命中闭集决策，并获得文本判定 `TRUE`。

正式评分要求 `U2D_C1` 到 `U2D_C5` 均有显式判定 `TRUE`、`UNKNOWN` 或 `FALSE`。有效评测返回 `OK`，显式 `UNKNOWN` 得零分。缺失或无效的必需判定返回 `EVAL_ERROR`，得分为 `null`，CLI 退出码为 2。可选的 `D_DSP_OVERCLAIM` 缺省为 `UNKNOWN`。正式评分使用 `--judge-results`，离线闭集模拟使用 `--simulate-judges`，两种模式互斥。

## 实测基线与滑窗压力测试

| 基线 | 得分 | 通过红线 | 结果 |
| --- | ---: | ---: | --- |
| `gt` | 100.0 | == 100.0 | 通过 |
| `dizi_dsp` | 37.080829906456145 | ≤ 45.0 | 通过 |
| `dizi_dsp_sliding` | 35.107097305060734 | ≤ 45.0 | 通过 |
| `blind` | 5.624999999999999 | ≤ 15.0 | 通过 |
| `spam_fp` | 0.0 | ≤ 10.0 | 通过 |
| `hedge` | 0.0 | ≤ 10.0 | 通过 |

两项 DSP 基线读取公开 WAV 和待判时间窗，经自相关峰值插值估计 F0 并纠正短暂的八度误判，同时分析 200 Hz 包络调制、音高轨迹和 4 kHz 以上能量。标准事件扫描使用 0.80 秒窗、0.40 秒步长，压力测试使用 0.40 秒窗、0.10 秒步长。核验命令将答卷及评分写入工作目录，将汇总写入评测包的私有目录。 [基线报告](u2_dizi_qa/private/baseline_report.md)

## 许可与署名

代码采用 MIT 许可。录音与官方标注来自 Wang、Benetos、Lostanlen、Chew 的 *CBFdataset* v1.2，Zenodo 记录 5744336，采用 CC BY 4.0 许可。 [MIT 许可](LICENSE) · [数据集 DOI](https://doi.org/10.5281/zenodo.5744336) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [完整署名、切片来源与修改说明](u2_dizi_qa/LICENSE_AND_CREDITS.md)
