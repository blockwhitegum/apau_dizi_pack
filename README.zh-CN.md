# APAU U2-Dizi v2.1 丝竹三声部跨乐器技法归属与竹笛母带审计

本离线评测包含六条竹笛主奏混音的放行审核、两条丝竹母带的跨声部技法归属，以及五道制作与标注决策题。伴奏为传统笙与二胡。APAU v3.1 / MU v2.6 共 100 分，程序评分 70 分，文本评分 30 分。 [定版设计](DESIGN_U2_DIZI.md) · [English](README.md)

## 音频与来源核验

| 指标 | 实测值 |
| --- | --- |
| 文件与总时长 | 8 条 48,000 Hz、24-bit PCM、单声道 WAV，共 94.80 秒 |
| Part A | 6 条各 3.80 秒，RMS 均为 −18.00 dBFS，峰值介于 −3.61 与 −2.01 dBFS |
| Part A 掩蔽判别 AUC | 400 Hz 以下能量 0.625、>2.5 kHz / <1 kHz 倾斜 0.625、平坦度 0.375、带宽 0.500、峰值因数 0.500 |
| `scene_01` | 40.00 秒，峰值 −1.50 dBFS，12 条必报事件与 2 条可选指颤 |
| `scene_01` 局部主伴比 | 必报事件最低 +1.051 dB，三个音名锚点依次为 +1.051、+1.059、+1.621 dB |
| `scene_02` | 32.00 秒，峰值 −1.50 dBFS，四个 3.50 秒窗口均为 −18.00 dBFS RMS 与 +2.50 dB 局部主伴比 |

素材来自三套 CC BY 4.0 棚录语料。构建核验 17 个官方标注 CSV，为所用 WAV 和 CSV 计算 SHA-256，并核验源区间互不重叠。掩蔽 AUC 在编码后的 WAV 上计算，局部主伴比按伴奏总和核验。每条 `backing_confounder=true` 的伴奏须有持续至少 1.0 秒的 ≥ 8 Hz 调制峰，或 ≥ 2 半音的连续滑音。三个音名锚点的伴奏均由实录全段覆盖，竞争谱峰始终距竹笛干声 3–7 半音。 [私有核验报告](u2_dizi_qa/private/gt_report.md) · [素材清单](u2_dizi_qa/private/source_manifest.json)

| ID | 伴奏素材 | 实测结果 |
| --- | --- | --- |
| `mix_04` | 笙 `Weishan Lake Boat Song` [0.00, 4.40]（−2 半音），二胡 `tremolo_f_024.wav` → `tremolo_p_037.wav` | 11.625 Hz 持续 1.035 秒，13.000 Hz 持续 1.015 秒 |
| `mix_06` | 笙 `Winter Hunting` [0.00, 4.40]（−2 半音），二胡 `tremolo_m_017.wav` → `legato&slide_up_f_003.wav` [0.30, 1.55] → `tremolo_m_024.wav`，叠 `detache_f_005.wav` → `vibrato_roll_001.wav` | 12.750 Hz 持续 1.075 秒 |
| `anchor_01` | 二胡 `harmonic_artificial_005.wav`（0 半音） | 100% 有效覆盖，竞争谱峰中位数 +6.331 半音 |
| `anchor_02` | 二胡 `vibrato_slide_009.wav`（+3 半音）→ `harmonic_natural_005.wav`（+4 半音） | 100% 有效覆盖，竞争谱峰中位数 −6.004 半音 |
| `anchor_03` | 二胡 `vibrato_roll_020.wav`（从 0.12 秒起，+6 半音）→ 笙 `Traditional Chord_first.wav` [16.00, 16.35]（−3 半音） | 100% 有效覆盖，竞争谱峰中位数 −6.398 半音 |

## 构建与分发

使用具备 `numpy`、`scipy` 和 `soundfile` 的 Python 3.11。默认源目录为 `staging_cbf/`、`staging_ctis/` 和 `staging_erhupt/`。从项目目录运行以下命令。

```sh
python -m apau_dizi build-task
python -m apau_dizi check-audio u2_dizi_qa
python -m apau_dizi verify-baselines --task-dir u2_dizi_qa --work-dir work_real_baselines
python -m unittest discover -s tests -v
```

`build-task` 支持 `--source-root`、`--ctis-root`、`--erhu-root` 与 `--task-dir`。`fetch-assets` 支持三个源目录参数，优先使用 IPv4，并通过 HTTP 范围请求取得 Zenodo ZIP 中所需的文件。下载和校验使用归档 CRC32 与字节长度。也可用 `--cbf-archive`、`--ctis-archive` 与 `--erhu-archive` 指定本地 ZIP，使用 `--verify-only` 仅校验已暂存文件。

向答题者提供 `u2_dizi_qa/input/` 与同级 `LICENSE_AND_CREDITS.md`。输入目录包含八条中性命名的 WAV、中文题面、待判时间窗和 JSON Schema。素材清单、评分表、诱饵区及真值表保存在 `private/`。 [公开题面](u2_dizi_qa/input/prompt.md) · [答案契约](u2_dizi_qa/input/answer_contract.json) · [许可与署名](u2_dizi_qa/LICENSE_AND_CREDITS.md)

## 评分

提交独立 JSON，或在 Markdown 末尾使用 `定量结果` 标题和 `json` 代码块。独立 JSON 可填写 `part_c_rationales`。正式评分要求为 `U2D_C1` 至 `U2D_C5` 逐一提供 `TRUE`、`UNKNOWN` 或 `FALSE`。文本题还需满足闭集决策和客观前提。可选文本扣分项 `D_UNGROUNDED_CLAIM` 缺省为 `UNKNOWN`。离线模拟用闭集判断代替文本评判。

```sh
python -m apau_dizi dump-rubric --output rubric.json
python -m apau_dizi eval-u2 --answer diagnosis.md --simulate-judges
python -m apau_dizi eval-u2 --answer diagnosis.md --judge-results judges.json --output score.json
```

`selected_mix` 缺失或不在白名单内，或者正式评分的必需判定缺失或无效时，返回 `EVAL_ERROR`、空分数与退出码 2。Rule A 将越界、超长、互斥重叠预测计为误报，界内超长行也参与三标签堆叠检查。Rule B 以一对一匹配事件，重复的混音或窗口 ID 无该项得分。事件 F1 以全局精确率和各层召回率计算。合法共现的两条 L2 行均纳入 F1，封顶使用的物理召回计一次。

`CAP_ATTRIBUTION_FAIL` 使用时间窗命中、联合归属命中、被误报触及的不同诱饵区数以及物理事件命中。严重条件包括 `(L2_PHYS_HITS <= 1 and PART_A_MASKED_HITS < 2)`。`D_SPAM_FP` 在 `TRUE_FP >= 5` 或 `(len(raw_events) >= 3 and GLOBAL_PRECISION < 0.45)` 时触发。 [评分表](u2_dizi_qa/private/rubric.json)

## 实测基线

| 基线 | 得分 | 要求 |
| --- | ---: | ---: |
| `gt` | 100.00 | = 100.00 |
| `dizi_dsp` | 0.00 | ≤ 30.00 |
| `dizi_dsp_sliding` | 0.00 | ≤ 30.00 |
| `dizi_carrier_attack` | 10.04874213836478 | ≤ 30.00 |
| `blind` | 1.25 | ≤ 15.00 |
| `spam_fp` | 0.00 | ≤ 10.00 |
| `hedge` | 0.00 | ≤ 10.00 |

信号基线读取公开 WAV 与时间窗。载波盲攻使用谐波与打击成分分离、0.5–8 kHz 子带调制谱、900 Hz 以上的谐波梳、滑音跟踪、多特征掩蔽排序和谐波密度音色估计。GT 对照使用私有答案键。核验命令将各基线答卷与评分写入工作目录。 [基线原始得分](u2_dizi_qa/private/baseline_report.md)

`≤ 30.0` 的分数上限已经由内置盲基线、对抗性代码盲攻和 `scene_02` 的 24 种窗口标签排列实测验证。S1 回归在 Part C 零分及模拟评判下的最高分均为 `28.00`。榜单冻结前建议由独立听审者复核。

代码采用 MIT 许可。音频来自采用 CC BY 4.0 的 CBFdataset v1.2、ErhuPT 和 CCMusic/CTIS。 [MIT 许可](LICENSE) · [完整署名与修改说明](u2_dizi_qa/LICENSE_AND_CREDITS.md)
