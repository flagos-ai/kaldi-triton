# Kaldi recipe 与语料索引

[功能验证](../../docs/testing-guide.md#kaldi-recipes) · [分项错误率](../../README.md#分项错误率) · [English results](../../README_EN.md#comparison-with-cuda)

## 复测范围

2026-12-17 的汇总覆盖 19 个不同的 recipe，按数据划分、模型或评分方式拆分成 30 项错误率和 1 项训练样本文件检查。点击路径打开官方入口。在对应目录运行脚本，先核对开头的语料、配置、作业调度和阶段选项。

| 官方入口 | 对照项 |
|---|---|
| [`egs/aishell/s5/run.sh`](../../egs/aishell/s5/run.sh) | test CER / WER |
| [`egs/aishell/v1/run.sh`](../../egs/aishell/v1/run.sh) | 说话人验证 EER |
| [`egs/an4/s5/run.sh`](../../egs/an4/s5/run.sh) | tri3 WER |
| [`egs/casia_hwdb/v1/run.sh`](../../egs/casia_hwdb/v1/run.sh) | 手写识别 WER / CER |
| [`egs/cifar/v1/run.sh`](../../egs/cifar/v1/run.sh) | 训练样本文件一致性 |
| [`egs/iban/s5/run.sh`](../../egs/iban/s5/run.sh) | dev WER |
| [`egs/mgb2_arabic/s5/run.sh`](../../egs/mgb2_arabic/s5/run.sh) | 跨语料 test WER |
| [`egs/mini_librispeech/s5/run.sh`](../../egs/mini_librispeech/s5/run.sh) | tgsmall / tgmed / tglarge WER |
| [`egs/spanish_dimex100/s5/run.sh`](../../egs/spanish_dimex100/s5/run.sh) | test WER |
| [`egs/sprakbanken/s5/run.sh`](../../egs/sprakbanken/s5/run.sh) | dev / test WER |
| [`egs/thchs30/s5/run.sh`](../../egs/thchs30/s5/run.sh) | 词和音素 WER |
| [`egs/voxforge/online_demo/run.sh`](../../egs/voxforge/online_demo/run.sh) | 样例 WER |
| [`egs/yesno/s5/run.sh`](../../egs/yesno/s5/run.sh) | test WER |
| [`egs/chime5/s5b/run.sh`](../../egs/chime5/s5b/run.sh) | dev / eval WER |
| [`egs/chime6/s5_track1/run.sh`](../../egs/chime6/s5_track1/run.sh) | dev / eval WER |
| [`egs/chime6/s5_track2/run.sh`](../../egs/chime6/s5_track2/run.sh) | dev / eval WER |
| [`egs/chime6/s5b_track1/run.sh`](../../egs/chime6/s5b_track1/run.sh) | dev / eval WER |
| [`egs/chime6/s5b_track2/run.sh`](../../egs/chime6/s5b_track2/run.sh) | dev / eval WER |
| [`egs/chime6/s5c_track2/run.sh`](../../egs/chime6/s5c_track2/run.sh) | dev / eval WER |

有现成的模型、图和特征时，可按原流程只执行解码和评分。仅做 PLDA 评分时需保留训练与测试划分、试验对及模型来源。CIFAR 比较生成的训练样本。CPU 上运行的 GMM 流程验证脚本和评分兼容性。

### MGB2 评分说明

历史对照使用 MGB2 阿拉伯语模型与 FLEURS 阿拉伯语测试集，跨语料原始评分曾得到 1951.74% WER。12 月表格保留这一数值，未注明相同的文本归一化方法。请仅用该行检查记录的一致性，评价模型质量需使用标准测试划分和一致的文本处理。

## 语料与资源调查

以下 126 项来自早期语料调查，供定位依赖。每行列出部分资源名。所需文件、获取方式和授权条件以对应 recipe 及数据提供方为准。部分任务依赖受限数据，清单不表示已完成验证或语料可公开分发。

<details>
<summary>展开 126 个候选 recipe 的资源索引</summary>

| 路径 | 任务 | 资源示例 |
|---|---|---|
| `egs/aidatatang_200zh/s5` | 语音识别（ASR）训练与解码测试 | `aidatatang_200zh`、`words.txt`、`words-en.txt` |
| `egs/aishell/s5` | 语音识别（ASR）训练与解码测试 | `data_aishell`、`resource_aishell`、`lexicon.txt` |
| `egs/aishell/v1` | 语音识别（ASR）训练与解码测试 | `data_aishell`、`resource_aishell`、`README.txt` |
| `egs/aishell2/s5` | 语音识别（ASR）训练与解码测试 | `README.txt`、`lexicon.txt`、`word_seg_vocab.txt` |
| `egs/ami/s5b` | 会议场景语音识别/解码测试 | `LDC2004T19`、`LDC2005T19`、`annot.zip` |
| `egs/ami/s5c` | 会议场景语音识别/解码测试 | `LDC2004T19`、`LDC2005T19`、`0012_diarization_v1.tar.gz` |
| `egs/an4/s5` | 语音识别（ASR）训练与解码测试 | `fi`、`an4_sphere.tar.gz`、`lexicon.txt` |
| `egs/aspire/s5` | 语音识别（ASR）训练与解码测试 | `LDC2017S21`、`LDC2004T19`、`LDC2005T19` |
| `egs/aurora4/s5` | 语音识别（ASR）训练与解码测试 | `lexicon.txt`、`extra_questions.txt`、`nonsilence_phones.txt` |
| `egs/bn_music_speech/v1` | 音乐/语音二分类与检测测试 | `README.txt`、`merge_vad_map.txt` |
| `egs/callhome_diarization/v1` | 说话人日志/分离（diarization）测试 | `LDC2001S97`、`LDC2006S44`、`LDC2011S01` |
| `egs/callhome_diarization/v2` | 说话人日志/分离（diarization）测试 | `LDC2001S97`、`LDC2002S06`、`LDC2001S13` |
| `egs/callhome_egyptian/s5` | 语音识别（ASR）训练与解码测试 | `LDC2002S37`、`LDC2002T38`、`LDC2002S22` |
| `egs/casia_hwdb/v1` | 手写/OCR识别训练与解码测试 | `3gram_unpruned.arpa.gz`、`lexicon.txt`、`cj5-cc.txt` |
| `egs/chime1/s5` | 噪声/远场语音识别训练与解码测试 | `PCCdata16kHz_train_reverberated.tar.gz`、`PCCdata16kHz_devel_isolated.tar.gz`、`PCCdata16kHz_test_isolated.tar.gz` |
| `egs/chime2/s5` | 噪声/远场语音识别训练与解码测试 | `words.txt`、`lexicon.txt`、`extra_questions.txt` |
| `egs/chime3/s5` | 噪声/远场语音识别训练与解码测试 | `lexicon.txt`、`extra_questions.txt`、`nonsilence_phones.txt` |
| `egs/chime4/s5_1ch` | 噪声/远场语音识别训练与解码测试 | `PESQ.zip`、`lexicon.txt`、`extra_questions.txt` |
| `egs/chime4/s5_2ch` | 噪声/远场语音识别训练与解码测试 | `PESQ.zip`、`lexicon.txt`、`extra_questions.txt` |
| `egs/chime4/s5_6ch` | 噪声/远场语音识别训练与解码测试 | `PESQ.zip`、`lexicon.txt`、`extra_questions.txt` |
| `egs/chime5/s5` | 噪声/远场语音识别训练与解码测试 | `words.txt`、`best_3gram.gz`、`lexicon.txt` |
| `egs/chime5/s5b` | 噪声/远场语音识别训练与解码测试 | `words.txt`、`best_3gram.gz`、`lexicon.txt` |
| `egs/chime6/s5_track1` | 噪声/远场语音识别训练与解码测试 | `words.txt`、`best_3gram.gz`、`lexicon.txt` |
| `egs/chime6/s5_track2` | 噪声/远场语音识别训练与解码测试 | `words.txt`、`best_3gram.gz`、`lexicon.txt` |
| `egs/chime6/s5b_track1` | 噪声/远场语音识别训练与解码测试 | `words.txt`、`chime6.json`、`best_3gram.gz` |
| `egs/chime6/s5b_track2` | 噪声/远场语音识别训练与解码测试 | `0012_sad_v1.tar.gz`、`0012_diarization_v2.tar.gz`、`0012_asr_v2.tar.gz` |
| `egs/chime6/s5c_track2` | 噪声/远场语音识别训练与解码测试 | `words.txt`、`best_3gram.gz`、`lexicon.txt` |
| `egs/cifar/v1` | 图像分类神经网络训练/评测 | `cifar-10-binary.tar.gz`、`cifar-100-binary.tar.gz`、`batches.meta.txt` |
| `egs/cl_english/v1` | 语音识别（ASR）训练与解码测试 | `lm.gz`、`phones.txt`、`words.txt` |
| `egs/cmu_cslu_kids/s5` | 语音识别（ASR）训练与解码测试 | `LDC2007S18`、`lm_tglarge.arpa.gz`、`lm_fglarge.arpa.gz` |
| `egs/cnceleb/v1` | 说话人识别/验证测试 | `cnceleb local corpus` |
| `egs/cnceleb/v2` | 说话人识别/验证测试 | `README.txt`、`rirs_noises.zip` |
| `egs/commonvoice/s5` | 语音识别（ASR）训练与解码测试 | `cv_corpus_v1.tar.gz`、`lm.gz`、`lexicon.txt` |
| `egs/csj/s5` | Kaldi recipe 训练/评测流程测试 | `00README.txt`、`lexicon.txt`、`csj.o3g.kn.gz` |
| `egs/dihard_2018/v1` | 说话人日志/分离（diarization）测试 | `LDC2018E31`、`README.txt`、`DER_threshold.txt` |
| `egs/dihard_2018/v2` | 说话人日志/分离（diarization）测试 | `LDC2018E31`、`README.txt`、`rirs_noises.zip` |
| `egs/fame/s5` | 语音识别（ASR）训练与解码测试 | `fame.tar.gz`、`LM.gz`、`lexicon.txt` |
| `egs/fame/v1` | 语音识别（ASR）训练与解码测试 | `README.txt`、`fame.tar.gz`、`LM.gz` |
| `egs/fame/v2` | 语音识别（ASR）训练与解码测试 | `README.txt`、`fame.tar.gz`、`LM.gz` |
| `egs/farsdat/s5` | 语音识别（ASR）训练与解码测试 | `lexicon.txt`、`extra_questions.txt`、`nonsilence_phones.txt` |
| `egs/fisher_callhome_spanish/s5` | 语音识别（ASR）训练与解码测试 | `LDC2010T04`、`LDC2010S01`、`es_wordlist.json` |
| `egs/fisher_english/s5` | 语音识别（ASR）训练与解码测试 | `LDC2004S13`、`LDC2005S13`、`LDC2004T19` |
| `egs/fisher_swbd/s5` | 语音识别（ASR）训练与解码测试 | `LDC2004T19`、`LDC2005T19`、`LDC2004S13` |
| `egs/formosa/s5` | 语音识别（ASR）训练与解码测试 | `lexicon.txt`、`silence_phones.txt`、`nonsilence_phones.txt` |
| `egs/gale_arabic/s5` | 语音识别（ASR）训练与解码测试 | `LDC2013S02`、`LDC2013S07`、`LDC2013T17` |
| `egs/gale_arabic/s5b` | 语音识别（ASR）训练与解码测试 | `LDC2013S02`、`LDC2013S07`、`LDC2013T17` |
| `egs/gale_arabic/s5c` | 语音识别（ASR）训练与解码测试 | `LDC2013S02`、`LDC2013S07`、`LDC2013T17` |
| `egs/gale_arabic/s5d` | 语音识别（ASR）训练与解码测试 | `LDC2013S02`、`LDC2013S07`、`LDC2013T17` |
| `egs/gale_mandarin/s5` | 语音识别（ASR）训练与解码测试 | `LDC2013S08`、`LDC2013T20`、`LDC2013S04` |
| `egs/gigaspeech/s5` | 语音识别（ASR）训练与解码测试 | `corpus.txt`、`gram.arpa.gz`、`lexicon.txt` |
| `egs/gop_speechocean762/s5` | 发音质量评估（GOP）测试 | `fi`、`lexicon.txt`、`phones.txt` |
| `egs/gp/s1` | 语音识别（ASR）训练与解码测试 | `lang_codes.txt`、`GPDict.txt`、`phones.txt` |
| `egs/gp/s5` | 语音识别（ASR）训练与解码测试 | `lang_codes.txt`、`GPDict.txt`、`lexicon_nosil.txt` |
| `egs/heroico/s5` | 语音识别（ASR）训练与解码测试 | `LDC2006S37`、`LDC2006S37.tar.gz`、`santiago.tar.gz` |
| `egs/hi_mia/v1` | 说话人识别/验证测试 | `set.tar.gz`、`rirs_noises.zip`、`aidatatang_200_zh_transcript.txt` |
| `egs/hkust/s5` | 语音识别（ASR）训练与解码测试 | `LDC2005S15`、`LDC2005T32`、`words.txt` |
| `egs/hub4_english/s5` | 语音识别（ASR）训练与解码测试 | `LDC2002S11`、`LDC2000S86`、`LDC2000S88` |
| `egs/hub4_spanish/s5` | 语音识别（ASR）训练与解码测试 | `LDC2001S91`、`lm.gz`、`lexicon.txt` |
| `egs/iam/v1` | 手写/OCR识别训练与解码测试 | `allowed_lengths.txt`、`phones.txt`、`3gram_big.arpa.gz` |
| `egs/iban/s5` | 语音识别（ASR）训练与解码测试 | `iban-bp-2012.txt`、`iban-lm-o3.arpa`、`lexicon.txt` |
| `egs/icsi/s5` | 会议场景语音识别/解码测试 | `LDC2004S02`、`LDC2004T04`、`README.txt` |
| `egs/ifnenit/v1` | 手写/OCR识别训练与解码测试 | `words.txt`、`lexicon.txt`、`nonsilence_phones.txt` |
| `egs/libri_css/s5_css` | 噪声/远场语音识别训练与解码测试 | `dev-clean`、`test-clean`、`dev-other` |
| `egs/libri_css/s5_mono` | 噪声/远场语音识别训练与解码测试 | `dev-clean`、`test-clean`、`dev-other` |
| `egs/librispeech/s5` | 语音识别（ASR）训练与解码测试 | `train-clean-360`、`train-other-500`、`dev-clean` |
| `egs/lre/v1` | 语言识别测试 | `LDC2011S05`、`LDC2006S31`、`LDC2008S05` |
| `egs/lre07/v1` | 语言识别测试 | `LDC2011S05`、`LDC2006S31`、`LDC2008S05` |
| `egs/lre07/v2` | 语言识别测试 | `LDC2011S05`、`LDC2006S31`、`LDC2008S05` |
| `egs/madcat_ar/v1` | 手写/OCR识别训练与解码测试 | `LDC2012T15`、`LDC2013T09`、`LDC2013T15` |
| `egs/madcat_zh/v1` | 手写/OCR识别训练与解码测试 | `LDC2014T13`、`LDC2012T15`、`LDC2013T09` |
| `egs/malach/s5` | 语音识别（ASR）训练与解码测试 | `LDC2019S11`、`lexicon.txt`、`silence_phones.txt` |
| `egs/mandarin_bn_bc/s5` | 语音识别（ASR）训练与解码测试 | `LDC2013S08`、`LDC2013S04`、`LDC2014S09` |
| `egs/material/s5` | 语音识别（ASR）训练与解码测试 | `words.txt`、`lm.gz`、`lexiconp.txt` |
| `egs/mgb2_arabic/s5` | 语音识别（ASR）训练与解码测试 | `4gram_small.arpa.gz`、`4gram_big.arpa.gz`、`train.tar.gz` |
| `egs/mgb5/s5` | 语音识别（ASR）训练与解码测试 | `dev.tar.gz`、`train.tar.gz`、`x.txt` |
| `egs/mini_librispeech/s5` | 语音识别（ASR）训练与解码测试 | `dev-clean-2`、`test-clean-5`、`dev-other` |
| `egs/mobvoi/v1` | 关键词唤醒/热词检测测试 | `words.txt`、`fst.txt`、`rirs_noises.zip` |
| `egs/mobvoihotwords/v1` | 关键词唤醒/热词检测测试 | `folder.json`、`words.txt`、`fst.txt` |
| `egs/multi_cn/s5` | 多语种语音识别训练与解码测试 | `lexicon.txt`、`lm_interp.gz`、`words.txt` |
| `egs/multi_en/s5` | 多语种语音识别训练与解码测试 | `LDC2004T19`、`LDC2005T19`、`LDC2004S13` |
| `egs/nsc/s5` | 语音识别（ASR）训练与解码测试 | `ABOUT.txt`、`LEXICON.txt`、`HISTORY.txt` |
| `egs/opensat20/s5` | 语音识别（ASR）训练与解码测试 | `LDC2020E10`、`LDC2020E09`、`LDC2019E37` |
| `egs/ptb/s5` | 语言模型（RNNLM）训练/评测 | `ptb.train.txt`、`ptb.valid.txt`、`ptb.test.txt` |
| `egs/reverb/s5` | 噪声/远场语音识别训练与解码测试 | `PESQ.zip`、`REVERB-SPEENHA.Release04Oct.zip`、`REVERB_scores.zip` |
| `egs/rm/s5` | 语音识别（ASR）训练与解码测试 | `phones.txt`、`all_info.sorted.txt`、`lexicon.txt` |
| `egs/sad_rats/s5` | 语音活动检测（SAD/VAD）测试 | `LDC2015S02`、`README.txt`、`fld.txt` |
| `egs/sitw/v1` | 说话人识别/验证测试 | `README.txt`、`voxceleb1_sitw_overlap.txt`、`rirs_noises.zip` |
| `egs/sitw/v2` | 说话人识别/验证测试 | `README.txt`、`voxceleb1_sitw_overlap.txt`、`rirs_noises.zip` |
| `egs/snips/v1` | 关键词唤醒/热词检测测试 | `folder.json`、`test.json`、`words.txt` |
| `egs/spanish_dimex100/s5` | 语音识别（ASR）训练与解码测试 | `DVDCorpusDimex100.zip`、`sentence_id.txt`、`lexicon.txt` |
| `egs/spgispeech/s5` | 语音识别（ASR）训练与解码测试 | `RESULTS.txt`、`spgispeech_recordings_val.jsonl.gz`、`spgispeech_supervisions_val.jsonl.gz` |
| `egs/sprakbanken/s5` | 语音识别（ASR）训练与解码测试 | `wlist.txt`、`transcripts.txt`、`espeakdir.zip` |
| `egs/sprakbanken_swe/s5` | 语音识别（ASR）训练与解码测试 | `sve.16khz.0467-1.tar.gz`、`sve.16khz.0467-2.tar.gz`、`sve.16khz.0467-3.tar.gz` |
| `egs/sre08/v1` | 说话人识别/验证测试 | `LDC2011S05`、`LDC2011S08`、`LDC2004S13` |
| `egs/sre10/v1` | 说话人识别/验证测试 | `LDC2002S06`、`LDC2001S13`、`LDC2004S07` |
| `egs/sre10/v2` | 说话人识别/验证测试 | `LDC2002S06`、`LDC2001S13`、`LDC2004S07` |
| `egs/sre16/v1` | 说话人识别/验证测试 | `LDC2002S06`、`LDC2001S13`、`LDC2004S07` |
| `egs/sre16/v2` | 说话人识别/验证测试 | `LDC2002S06`、`LDC2001S13`、`LDC2004S07` |
| `egs/svhn/v1` | 图像分类神经网络训练/评测 | `classes.txt`、`labels.txt` |
| `egs/swahili/s5` | 语音识别（ASR）训练与解码测试 | `00-LM_SWH-CORPUS.txt`、`01-CLN4-TRN.txt.zip`、`02-CLN4-DEV.txt` |
| `egs/swbd/s5` | 语音识别（ASR）训练与解码测试 | `LDC2002S09`、`LDC2002T43`、`LDC2007S10` |
| `egs/swbd/s5b` | 语音识别（ASR）训练与解码测试 | `LDC2002S09`、`LDC2002T43`、`LDC2007S10` |
| `egs/swbd/s5c` | 语音识别（ASR）训练与解码测试 | `LDC2002S09`、`LDC2002T43`、`LDC2007S10` |
| `egs/tedlium/s5` | 语音识别（ASR）训练与解码测试 | `pron_counts_nowb.txt`、`sil_counts_nowb.txt`、`pron_bigram_counts_nowb.txt` |
| `egs/tedlium/s5_r2` | 语音识别（ASR）训练与解码测试 | `pron_counts_nowb.txt`、`sil_counts_nowb.txt`、`pron_bigram_counts_nowb.txt` |
| `egs/tedlium/s5_r2_wsj` | 语音识别（ASR）训练与解码测试 | `TEDLIUM_release2.tar.gz`、`lexicon.txt`、`extra_questions.txt` |
| `egs/tedlium/s5_r3` | 语音识别（ASR）训练与解码测试 | `pron_counts_nowb.txt`、`sil_counts_nowb.txt`、`pron_bigram_counts_nowb.txt` |
| `egs/thchs30/s5` | 语音识别（ASR）训练与解码测试 | `extra_questions.txt`、`nonsilence_phones.txt`、`optional_silence.txt` |
| `egs/tidigits/s5` | 语音识别（ASR）训练与解码测试 | `words.txt`、`lexicon.txt`、`phones.txt` |
| `egs/timit/s5` | 语音识别（ASR）训练与解码测试 | `lexicon.txt`、`extra_questions.txt`、`nonsilence_phones.txt` |
| `egs/tunisian_msa/s5` | 语音识别（ASR）训练与解码测试 | `Tunisian_MSA.tar.gz`、`ar-ar_lexicon_2014-03-17.txt.bz2`、`OpenSubtitles2018.ar.gz` |
| `egs/uw3/v1` | 手写/OCR识别训练与解码测试 | `3gram_unpruned.arpa.gz`、`lexicon.txt`、`unk_fst.txt` |
| `egs/voxceleb/v1` | 说话人识别/验证测试 | `README.txt` |
| `egs/voxceleb/v2` | 说话人识别/验证测试 | `README.txt`、`rirs_noises.zip` |
| `egs/voxforge/online_demo` | 语音识别（ASR）训练与解码测试 | `online-data.tar.bz2`、`tar.bz2`、`words.txt` |
| `egs/voxforge/s5` | 语音识别（ASR）训练与解码测试 | `phones.txt`、`cmudict-plain.txt`、`vocab-full.txt` |
| `egs/vystadial_cz/s5` | 语音识别（ASR）训练与解码测试 | `words.txt`、`LM.arpa`、`vocabulary.txt` |
| `egs/vystadial_cz/s5b` | 语音识别（ASR）训练与解码测试 | `words.txt`、`LM.arpa`、`vocabulary.txt` |
| `egs/vystadial_en/s5` | 语音识别（ASR）训练与解码测试 | `words.txt`、`LM.arpa`、`vocabulary.txt` |
| `egs/wenetspeech/s5` | 语音识别（ASR）训练与解码测试 | `lexicon.txt`、`gram.arpa.gz`、`WenetSpeech.json` |
| `egs/wsj/s5` | 语音识别（ASR）训练与解码测试 | `lexiconp.txt`、`words.txt`、`pron_counts_nowb.txt` |
| `egs/xbmu_amdo31/s5` | 语音识别（ASR）训练与解码测试 | `data_aishell`、`resource_aishell`、`lexicon.txt` |
| `egs/yesno/s5` | 语音识别（ASR）训练与解码测试 | `waves_yesno.tar.gz`、`lm_tg.arpa`、`x.txt` |
| `egs/yomdle_fa/v1` | 手写/OCR识别训练与解码测试 | `extra_lm.txt`、`3gram_unpruned.arpa.gz`、`lexicon.txt` |
| `egs/yomdle_zh/v1` | 手写/OCR识别训练与解码测试 | `extra_lm.txt`、`phones.txt`、`3gram_unpruned.arpa.gz` |
| `egs/zeroth_korean/s5` | 语音识别（ASR）训练与解码测试 | `if`、`zeroth.lm.tg.arpa.gz`、`zeroth.lm.fg.arpa.gz` |

</details>
