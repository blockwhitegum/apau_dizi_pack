# License and credits

Wang, C., Benetos, E., Lostanlen, V., & Chew, E. *CBFdataset* (v1.2) [Data set]. Zenodo, record 5744336. [DOI 10.5281/zenodo.5744336](https://doi.org/10.5281/zenodo.5744336) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The source recordings and official technique annotations are distributed under CC BY 4.0. The project code is licensed under MIT. The dataset credits QMUL Centre for Digital Music, IRCAM, and the China Conservatory of Music.

| Task file | Archive-relative source | Source interval (s) |
| --- | --- | ---: |
| `ref_01.wav` | `Player9/Piece/9C_Piece_Mo.wav` | 289.70–293.18 |
| `ref_02.wav` | `Player1/Iso/1C_Iso_Portamento.wav` | 4.27–8.90 |
| `ref_03.wav` | `Player9/Piece/9C_Piece_Mo.wav` | 63.10–66.85 |
| `ref_04.wav` | `Player1/Piece/1C_Piece_Mo.wav` | 215.15–217.20 |
| `ref_05.wav` | `Player1/Piece/1C_Piece_Mo.wav` | 68.95–72.25 |
| `ref_06.wav` | `Player9/Piece/9C_Piece_Mo.wav` | 257.10–261.55 |
| `piece_01.wav` | `Player9/Piece/9C_Piece_Mo.wav` | 203.00–243.00 |
| `piece_02.wav` | `Player1/Piece/1C_Piece_Mo.wav` | 232.00–270.00 |

Each WAV is a continuous excerpt. Processing consists of stereo-to-mono averaging, polyphase resampling to 48 kHz, 15 ms Hann fades, one gain per slice, and 24-bit PCM encoding. We used RMS gain for references and peak gain for the two pieces. The annotations were translated into the task vocabulary and rebased to the clips. Benchmark difficulty strata, audition windows, decoy zones, and measured pitch notes are benchmark additions.
