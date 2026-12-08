# U2-Dizi v2.1 真值与音频核验

总时长 94.80 秒。所有轨均为 48000 Hz、24-bit PCM、单声道 WAV。

## 编码后电平

| 轨道 | 时长（秒） | RMS（dBFS） | 峰值（dBFS） |
| --- | ---: | ---: | ---: |
| `mix_01.wav` | 3.80 | -18.00000 | -2.97285 |
| `mix_02.wav` | 3.80 | -18.00000 | -3.61027 |
| `mix_03.wav` | 3.80 | -18.00000 | -3.54373 |
| `mix_04.wav` | 3.80 | -18.00000 | -2.01496 |
| `mix_05.wav` | 3.80 | -18.00000 | -2.74775 |
| `mix_06.wav` | 3.80 | -18.00000 | -3.08859 |
| `scene_01.wav` | 40.00 | -21.78787 | -1.50000 |
| `scene_02.wav` | 32.00 | -18.74142 | -1.50000 |

## 官方 CSV 核验

- 逐对核验 17 个官方 CSV。六条候选主奏与四段 5.50 秒乐句完整保留其相交标注。
- 连续母带有 12 条必报与 2 条豁免事件。四处诱饵的竹笛声部均无官方技法标注。
- `tw_01` 官方标注为 零条。
- `tw_02` 官方标注为 FT 245.73–249.80 s。
- `tw_03` 官方标注为 零条。
- `tw_04` 官方标注为 Portamento 19.00–19.73 s、Portamento 21.78–22.37 s。

## Part A

标杆 `mix_03`。不安全轨为 `mix_01`、`mix_02`、`mix_05`、`mix_06`。

| ID | 判定 | 处置 | 主奏 | 伴奏干扰 | 证据 |
| --- | --- | --- | --- | --- | --- |
| mix_01 | 伴奏掩蔽主奏 | 调整混音比例重混 | 伴奏掩蔽 | false | 笙的和声与二胡持续音盖过竹笛，窄幅周期音高起伏难以独立追踪。 |
| mix_02 | 主奏花舌混入 | 退回重选主奏轨 | 主奏清晰 | false | 尖亮的竹笛主音带密集舌颤，笙与二胡相对平稳。 |
| mix_03 | 合格纯震主奏混音 | 核验放行 | 主奏清晰 | true | 竹笛主音窄幅、平滑地周期起伏，快速颗粒另属笙与二胡伴奏。 |
| mix_04 | 主奏滑历音无震音 | 退回重选主奏轨 | 主奏清晰 | true | 竹笛主音作单向连续滑动，快速抖弓来自伴奏二胡。 |
| mix_05 | 主奏指颤混入 | 退回重选主奏轨 | 主奏清晰 | false | 竹笛在两个离散音高间交替，笙的和声未作同样交替。 |
| mix_06 | 伴奏掩蔽主奏 | 调整混音比例重混 | 伴奏掩蔽 | true | 明亮的二胡快速起伏与滑动遮住竹笛的音高细节，需降低伴奏比重。 |

| 掩蔽判别特征 | 编码后 AUC |
| --- | ---: |
| below_400_hz | 0.625 |
| tilt_above_2500_below_1000 | 0.625 |
| spectral_flatness | 0.375 |
| spectral_bandwidth | 0.500 |
| crest_factor | 0.500 |

| 伴奏干扰轨 | 实测依据 | 起点（秒） | 时长（秒） |
| --- | ---: | ---: | ---: |
| `mix_03` | 调制峰 13.750 Hz | 0.955 | 1.055 |
| `mix_04` | 调制峰 13.000 Hz | 2.170 | 1.015 |
| `mix_06` | 调制峰 12.750 Hz | 0.015 | 1.075 |

## Part B

笙铺底与竹笛的色度余弦相关为 0.8895。必报事件最低局部 LBR 为 +1.051 dB。

| 起止（秒） | 技法 | 分层 | 音名 | 干声 F0（Hz） | 连续 MIDI | 局部 LBR（dB） | 笙闪避（dB） | 叠加声部相对竹笛 700–1700 Hz（dB） |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2.02–2.45 | 气震音 | L2 | — | — | — | +6.508 | 0.00 | — |
| 2.02–2.45 | 音高震音 | L2 | — | — | — | +6.508 | 0.00 | — |
| 4.21–4.69 | 气震音 | L2 | — | — | — | +5.158 | 0.00 | — |
| 7.30–8.07 | 花舌 | L1 | C6 | 1060.973 | 84.2378 | +1.051 | 1.75 | -0.40 |
| 9.17–9.55 | 花舌 | L1 | — | — | — | +11.392 | 0.00 | — |
| 14.37–14.67 | 连续滑音 | L2 | — | — | — | +6.682 | 0.00 | — |
| 19.24–21.30 | 音高震音 | L1 | G6 | 1594.258 | 91.2877 | +1.059 | 1.75 | -9.97 |
| 21.39–23.17 | 指颤音 | L1 | — | — | — | +12.638 | 0.00 | — |
| 26.59–28.17 | 音高震音 | L1 | G6 | 1601.898 | 91.3705 | +1.621 | 0.00 | -4.10 |
| 28.33–30.01 | 指颤音 | L1 | — | — | — | +4.496 | 0.00 | — |
| 37.38–38.04 | 快速历音 | L1 | — | — | — | +2.999 | 0.00 | — |
| 39.09–39.75 | 快速历音 | L1 | — | — | — | +6.820 | 0.00 | — |

音名锚点的叠加声部由实录交叉淡化，按 5 ms 区块核验有效覆盖。用 40 ms 窗逐窗核验同一侧的竞争谱峰，以下半音差均相对竹笛干声。

| 锚点 | 有效覆盖 | 二胡 F0 半音差 | 竞争谱峰半音差中位数 | 半音差范围 | 竞争峰最低相对电平（dB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `anchor_01` | 100% | +6.313 | +6.331 | +6.299 至 +6.386 | +0.000 |
| `anchor_02` | 100% | -5.853 | -6.004 | -6.921 至 -3.995 | -12.347 |
| `anchor_03` | 100% | -6.296 | -6.398 | -6.905 至 -5.718 | -10.529 |

可选事件为 23.40–24.72 指颤音、30.12–31.13 指颤音。

| 诱饵 | 起止（秒） | 干扰相对主奏（dB） |
| --- | ---: | ---: |
| decoy_01 | 5.04–6.95 | +0.50 |
| decoy_02 | 9.90–14.02 | +0.50 |
| decoy_03 | 15.02–18.89 | +0.50 |
| decoy_04 | 31.48–37.03 | +0.50 |

| 窗口 | 判断 | RMS（dBFS） | 局部 LBR（dB） | 证据 |
| --- | --- | ---: | ---: | --- |
| tw_01 | 伴奏滑音_主奏平吹 | -18.00000 | +2.500 | 滑动由二胡与笙演奏，竹笛旋律按音级推进。总线 F0 会跳到伴奏。 |
| tw_02 | 主奏花舌_伴奏平稳 | -18.00000 | +2.500 | 快速舌颤随竹笛主音，笙的和声和二胡弓音维持平稳。 |
| tw_03 | 伴奏花舌_主奏平吹 | -18.00000 | +2.500 | 快速包络脉冲来自笙，竹笛只有常规音头和旋律变化。 |
| tw_04 | 主奏滑音_伴奏平稳 | -18.00000 | +2.500 | 竹笛在两个过渡段连续滑动，笙的和声保持平稳。 |

## Part C

- `q1_verdict` **核验放行**。标杆中的竹笛只有窄幅的平滑音高震音。笙的花舌颗粒与二胡抖弓属于伴奏，竹笛主线仍清晰。
- `q2_verdict` **确认伴奏干扰_主奏无技法**。连续母带的平吹段与两条伴奏技法窗仍可跟听竹笛旋律。笙花舌、二胡抖弓会提高包络调制，伴奏滑音会牵动单音 F0，均可触发误报。
- `q3_verdict` **调整混音比例重混**。受掩蔽的候选轨用不同色温的伴奏覆盖竹笛细节。等 RMS 仍可有不同声部比例，单一频谱倾斜也不能识别是哪一轨盖住了竹笛。应重设主伴比例后复听。
- `q4_verdict` **听感流分离纠偏DSP**。比较主奏花舌、滑音窗与伴奏的对应技法窗。同频带内的调制脉冲和 F0 斜率可以测量，需沿竹笛连贯的音色与旋律复核归属。
- `q5_verdict` **双轨并标保留**。连续母带开头的竹笛实录同时有振幅脉冲和周期音高起伏，应保留双标。纯震音槽位遇主奏花舌或指颤应重选，比例掩蔽应重混。

## 素材区间

预留的原始采样区间包含移调前的裁剪余量。同一文件哈希的区间均无交集。完整 SHA-256 与原始采样帧见 [source_manifest.json](source_manifest.json)。

| 输出轨 | 用途 | 数据集 | 归档相对路径 | 原始秒数 | 移调（半音） |
| --- | --- | --- | --- | ---: | ---: |
| mix_01 | lead | CBFdataset | `Player1/Iso/1C_Iso_Vibrato.wav` | 19.200–23.000 | +0 |
| mix_01 | sheng | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Taihang.wav` | 0.000–4.400 | -2 |
| mix_01 | erhu_group_1 | ErhuPT | `detache_p_005.wav` | 0.000–4.408 | +0 |
| mix_02 | lead | CBFdataset | `Player9/Piece/9C_Piece_Mo.wav` | 285.550–289.350 | +0 |
| mix_02 | sheng | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Abacus ring.wav` | 0.000–4.400 | -2 |
| mix_02 | erhu_group_1 | ErhuPT | `detache_f_001.wav` | 0.000–2.002 | +0 |
| mix_02 | erhu_group_1 | ErhuPT | `detache_f_003.wav` | 0.000–2.893 | +0 |
| mix_03 | lead | CBFdataset | `Player1/Piece/1C_Piece_Mo.wav` | 68.800–72.600 | +0 |
| mix_03 | sheng | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Tongue flutter_first.wav` | 0.000–4.400 | -2 |
| mix_03 | erhu_group_1 | ErhuPT | `tremolo_f_001.wav` | 0.000–2.081 | +0 |
| mix_03 | erhu_group_1 | ErhuPT | `tremolo_f_005.wav` | 0.000–1.842 | +0 |
| mix_04 | lead | CBFdataset | `Player1/Iso/1C_Iso_Portamento.wav` | 12.200–16.000 | +0 |
| mix_04 | sheng | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Weishan Lake Boat Song.wav` | 0.000–4.400 | -2 |
| mix_04 | erhu_group_1 | ErhuPT | `tremolo_f_024.wav` | 0.000–2.459 | +0 |
| mix_04 | erhu_group_1 | ErhuPT | `tremolo_p_037.wav` | 0.000–2.248 | +0 |
| mix_05 | lead | CBFdataset | `Player1/Iso/1C_Iso_Trill.wav` | 0.100–3.900 | +0 |
| mix_05 | sheng | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Traditional Chord_first.wav` | 0.000–4.400 | -2 |
| mix_05 | erhu_group_1 | ErhuPT | `detache_p_003.wav` | 0.000–4.469 | +0 |
| mix_06 | lead | CBFdataset | `Player1/Iso/1C_Iso_Vibrato.wav` | 6.300–10.100 | +0 |
| mix_06 | sheng | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Winter Hunting.wav` | 0.000–4.400 | -2 |
| mix_06 | erhu_group_1 | ErhuPT | `tremolo_m_017.wav` | 0.000–1.330 | +0 |
| mix_06 | erhu_group_1 | ErhuPT | `legato&slide_up_f_003.wav` | 0.300–1.550 | +0 |
| mix_06 | erhu_group_1 | ErhuPT | `tremolo_m_024.wav` | 0.000–2.321 | +0 |
| mix_06 | erhu_group_2 | ErhuPT | `detache_f_005.wav` | 0.000–2.763 | +0 |
| mix_06 | erhu_group_2 | ErhuPT | `vibrato_roll_001.wav` | 0.000–3.271 | +0 |
| scene_01 | lead | CBFdataset | `Player9/Piece/9C_Piece_Mo.wav` | 203.000–243.000 | +0 |
| scene_01 | sheng_bed | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Weishan Lake Boat Song.wav` | 4.600–24.500 | -2 |
| scene_01 | sheng_bed | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Taihang.wav` | 4.600–21.200 | -2 |
| scene_01 | sheng_bed | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Traditional Chord_first.wav` | 4.600–15.500 | -2 |
| scene_01 | decoy_01 | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Double-tonguing_first.wav` | 0.000–2.300 | -2 |
| scene_01 | decoy_02 | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Tongue flutter_first.wav` | 4.600–9.500 | -2 |
| scene_01 | decoy_02 | ErhuPT | `tremolo_f_025.wav` | 0.000–1.586 | +0 |
| scene_01 | decoy_03 | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Slide up_first pass.wav` | 0.000–4.500 | -2 |
| scene_01 | decoy_03 | ErhuPT | `legato&slide_up_f_001.wav` | 0.000–2.405 | +0 |
| scene_01 | decoy_04 | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Double-tonguing_first.wav` | 2.500–5.200 | -2 |
| scene_01 | decoy_04 | ErhuPT | `trill_long_m_025.wav` | 0.000–1.773 | +0 |
| scene_01 | decoy_04 | ErhuPT | `vibrato_roll_003.wav` | 0.000–3.058 | +0 |
| scene_01 | anchor_01 | ErhuPT | `harmonic_artificial_005.wav` | 0.000–1.020 | +0 |
| scene_01 | anchor_02 | ErhuPT | `vibrato_slide_009.wav` | 0.000–2.057 | +3 |
| scene_01 | anchor_02 | ErhuPT | `harmonic_natural_005.wav` | 0.000–1.138 | +4 |
| scene_01 | anchor_03 | ErhuPT | `vibrato_roll_020.wav` | 0.120–2.042 | +6 |
| scene_01 | anchor_03 | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Traditional Chord_first.wav` | 16.000–16.350 | -3 |
| scene_02 | sheng_bed | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Qin Wang Po Zhen Yue.wav` | 0.000–20.500 | +3 |
| scene_02 | sheng_bed | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Winter Hunting.wav` | 4.600–15.400 | -2 |
| scene_02 | sheng_bed | CCMusic/CTIS | `[Traditional Sheng] Music pieces_Abacus ring.wav` | 4.600–11.000 | -2 |
| scene_02 | tw_01 | CBFdataset | `Player1/Piece/1C_Piece_Mo.wav` | 40.000–45.500 | +0 |
| scene_02 | tw_01 | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Slide up_first pass.wav` | 4.700–8.700 | -2 |
| scene_02 | tw_01 | ErhuPT | `legato&slide_up_f_005.wav` | 0.000–2.263 | +0 |
| scene_02 | tw_02 | CBFdataset | `Player1/Piece/1C_Piece_Mo.wav` | 245.000–250.500 | +0 |
| scene_02 | tw_02 | ErhuPT | `detache_m_001.wav` | 0.000–2.825 | +0 |
| scene_02 | tw_03 | CBFdataset | `Player1/Piece/1C_Piece_Mo.wav` | 17.000–22.500 | +0 |
| scene_02 | tw_03 | CCMusic/CTIS | `[Traditional Sheng] Performance Technique_Tongue flutter_first.wav` | 9.700–13.700 | -2 |
| scene_02 | tw_04 | CBFdataset | `Player1/Iso/1C_Iso_Portamento.wav` | 17.900–23.400 | +0 |
