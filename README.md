# EyeCLIP / BioMedCLIP：Image-to-Kanski Rule Retrieval

这是图文双编码器检索工程，无11分类头。全部 **5057** 条保留规则始终参与检索；训练使用全库中所有已获得Judge支持的图–规则关系。原始规则、Judge、疾病映射和图片均只读。

当前审计和实际运行结果见 [outputs/experiment_summary.md](outputs/experiment_summary.md)，原始统计见 [outputs/data_statistics.json](outputs/data_statistics.json)。不要将Smoke结果解释为完成正式训练。

## 环境和模型

已经检查服务器6张RTX3090，CUDA驱动12.4。使用现有独立环境，不升级共享依赖：

```bash
cd /data/zhaoly/classify/image_rule_retrieval
export PYTHON_BIN=/data/zhaoly/anaconda3/envs/biomedclip/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
$PYTHON_BIN -m scripts.audit_environment
```

默认Python环境缺torch且Pillow有系统libstdc++冲突，不应拿它直接运行本项目。测试版本在`outputs/environment.json`。`requirements.txt`仅用于另建环境方案，未在已有环境执行安装。需要新环境时可新建`eye-rule-retrieval` Python3.10环境，按PyTorch官方cu121安装torch2.5.1/torchvision0.20.1，再安装其余依赖；不要覆盖现有环境。

EyeCLIP使用[官方仓库](https://github.com/Michi-3000/EyeCLIP)的专用模型结构和77-token BPE；官方2026-02修复了旧检查点文本塔。本次经用户授权下载新版权重到`weights/eyeclip_official_202602.pt`，来源和SHA256在`weights/eyeclip_provenance.json`。加载全部406个参数/缓冲区并严格核验，不使用本地旧分类模型或OpenAI CLIP替代。

BioMedCLIP使用[官方模型](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)的固定本地快照、PubMedBERT tokenizer和256-token窗口。全部训练参数严格加载；旧transformers持久化的position_ids先验证等于当前确定性buffer再移除，无随机学习参数漏载。两个模型均输出512维归一化特征。

所有模型路径见`config/models.yaml`；加载默认完全离线。显式下载入口（不覆盖已存在文件）：

```bash
$PYTHON_BIN scripts/download_eyeclip.py --confirm-download
```

## Phase 1：数据审计与构建

```bash
bash scripts/prepare_data.sh
```

或分别执行：

```bash
$PYTHON_BIN -m data.build_rule_texts
$PYTHON_BIN -m data.build_training_pairs
$PYTHON_BIN -m data.build_negative_pairs
$PYTHON_BIN -m data.split_dataset
$PYTHON_BIN -m data.build_external_manifest
$PYTHON_BIN -m scripts.summarize
```

数据路径和质量阈值见`config/data.yaml`。逐行解析`judge.results`顶层decision，保留raw_decision；实际文件使用下划线，规范值显式转换为空格。不会访问model_original.decision。原始7013 Strong/15718 Weak等统计必须精确复现，否则构建报错。

Oph图路径优先根目录+orig_path；PubMed orig_path是合成ID，使用实际`_raw_csv_row.absolute_path`。图片逐张解码，文件SHA256和EXIF校正RGB像素哈希均保留。全部8484图片引用可读，8070个独立像素图片；同图多Caption与同Caption多规则都保留。

规则通过kept_rule_refs恢复，保持原始rule_id和全文。Judge使用旧ID，identity优先核验ID，再用完整source/target/finding/anatomy/modality/polarity精确交叉验证；不做模糊匹配。Judge fingerprint含旧检索metadata，不能凭空重算为规则本体指纹；保存经唯一身份核验的fingerprint crosswalk。歧义/不一致写identity_issues，不猜选。

输出位于`outputs/prepared/`：

- 原始关系与版本：all_positive_pairs、strong_pairs、weak_pairs、dataset_A/B/C.csv。
- 可追溯清单：caption_inventory、image_inventory、rule_inventory、missing_images、duplicate_images、duplicate_pairs.csv；judge_records.jsonl保存质量及组件证据，source_line/byte_offset/result_index回溯原JSONL。
- 规则文本：all_5057_rule_texts.jsonl、rule_text_inventory.csv、rule_text_validation.json。
- 负例：contradictory_pairs、hard_negative_pairs、negative_exclusions.csv、negative_quality_report.json。
- 固定划分：image_splits.csv及A/B/C各split清单、unreliable_grouping.csv、split_report.json。
- 独立外测：external_test_manifest.csv、external_exclusions.csv、external_manifest_template.csv。

A=Strong且免审核/医学决定有效/引用有效；B=Strong+Weak同质量筛选；C=全部有效身份/可读图片支持关系，review乘0.25，Weak初值0.5。C并不意味着经过人工验证。重复pair保留来源并采用保守质量合并。图片去重不等于患者去重。

## 负例稀缺与损失函数：必须先了解

889条Contradictory只有2条满足严格质量要求。Related中的missing/partial不能证明规则为假，当前困难负例为0。A/B训练图没有可靠的同图负例；C训练图仅1张有。

因此默认`loss: hybrid_pu`是**明确选择的PU训练目标**：多正样本质量加权余弦对齐 + 特征方差防塌缩正则 + 仅已审核负例驱动的masked multi-positive contrastive项。A/B上最后一项为零。这不是具有充足负监督的标准CLIP InfoNCE，不应声称验证了困难负例收益。方差正则不把未知图–规则对标为负例。

`loss: masked_contrastive`实现严格多正对比，每个正例只与同图已审核负例竞争，其他正例不竞争，未知pair对分母及梯度贡献为零；如果整个训练集没有有效负例，明确报错。不允许用其他图片的规则自动充当批内负例。

E1=A+Contradictory；E2=B+Contradictory；E3=B+Contradictory+Hard；E4=C+加权+两类负例。当前E2/E3负例池相同，是数据限制。未来补充经审阅的负例后可切换masked_contrastive，而不是放松质量要求制造负例。

## Phase 2：小批量检查和零样本完整检索

```bash
$PYTHON_BIN -m scripts.probe_models --model eyeclip
$PYTHON_BIN -m scripts.probe_models --model biomedclip
$PYTHON_BIN -m retrieval.search --model eyeclip --limit 8 --output outputs/eyeclip_zeroshot_probe
$PYTHON_BIN -m retrieval.search --model biomedclip --limit 8 --output outputs/biomedclip_zeroshot_probe
```

`--limit`只限制查询图片，不限制规则数。默认模板B。模板A仅finding/anatomy；B加真实存在的视觉限定字段；C是原始规则视觉字段全集的序列化，原始完整JSON在metadata，不把章节/病因/疾病背景拼入文本。缺失字段不编造；finding中的医学词保留。每次检索输出`rule_token_audit.csv`，明确77/256窗口截断情况。

完整内部测试：

```bash
$PYTHON_BIN -m retrieval.search --model eyeclip --output outputs/eyeclip_zeroshot_internal --batch-size 32
$PYTHON_BIN -m evaluation.evaluate_retrieval --run outputs/eyeclip_zeroshot_internal
$PYTHON_BIN -m retrieval.search --model biomedclip --output outputs/biomedclip_zeroshot_internal --batch-size 32
$PYTHON_BIN -m evaluation.evaluate_retrieval --run outputs/biomedclip_zeroshot_internal
```

完整外部测试（已有真实11411张、11病种、2数据集）：

```bash
$PYTHON_BIN -m retrieval.search --model eyeclip --manifest outputs/prepared/external_test_manifest.csv --output outputs/eyeclip_zeroshot_external --rule-cache outputs/eyeclip_zeroshot_internal/rule_embeddings.pt --batch-size 32
$PYTHON_BIN -m evaluation.evaluate_external --run outputs/eyeclip_zeroshot_external
$PYTHON_BIN -m retrieval.search --model biomedclip --manifest outputs/prepared/external_test_manifest.csv --output outputs/biomedclip_zeroshot_external --rule-cache outputs/biomedclip_zeroshot_internal/rule_embeddings.pt --batch-size 32
$PYTHON_BIN -m evaluation.evaluate_external --run outputs/biomedclip_zeroshot_external
```

单图和独立规则向量缓存：

```bash
$PYTHON_BIN -m retrieval.encode_rules --model eyeclip --output outputs/eyeclip_rules.pt
$PYTHON_BIN -m retrieval.search --model eyeclip --image /absolute/path/to/image.jpg --rule-cache outputs/eyeclip_rules.pt --output outputs/single_query
```

输出完整5057维scores.npy、图片/规则embedding、Top20明细；Top1/5/10即Top20前缀。缓存检查规则顺序/文本SHA/模型SHA/微调checkpoint SHA，拒绝旧缓存。真实疾病标签不会传给模型，也不筛选候选。

## Phase 3：Smoke、完整训练和Resume

先跑4个小规模工程检查，不启动完整训练：

```bash
bash scripts/run_experiments.sh --smoke
```

每个模型E1/E2各8步，固定真实训练batch，检验loss下降、梯度、checkpoint恢复；验证仍检索5057规则。Smoke不是正式性能。以下才是完整训练命令，本次没有自动执行：

```bash
bash scripts/train_eyeclip.sh --experiment E1 --device cuda:0
bash scripts/train_eyeclip.sh --experiment E2 --device cuda:0
bash scripts/train_biomedclip.sh --experiment E1 --device cuda:0
bash scripts/train_biomedclip.sh --experiment E2 --device cuda:0
# 可选：--experiment E3 或 E4
```

默认冻结两个预训练编码器，仅训练两个零初始化残差线性Adapter；零样本时严格恒等。小学习率、AMP、梯度累积、遇OOM减小batch。所有正规则进入batch，不截断每图正例集合；同规则多图允许同时出现。可显式`--unfreeze-last 1`解冻两塔末层，记录到checkpoint，恢复时必须一致。不从零训练。

```bash
bash scripts/train_eyeclip.sh --experiment E1 --resume outputs/eyeclip_E1_finetuned/last.pt
# 短检查继续运行的示例：
bash scripts/train_eyeclip.sh --experiment E1 --smoke --steps 2 --resume outputs/eyeclip_E1_smoke/last.pt
```

检查点保存可训练权重、基座SHA、优化器、AMP scaler、随机状态、epoch/cursor/step，均在优化器更新边界保存。中途停止不会跳过剩余图片。每轮保存验证结果及日志；默认验证64张固定验证图片，`validation_limit: 0`改为全部。改变输入/种子导致split不同会报错，使用新output_dir保留旧实验，而非覆盖固定划分。

微调后检索必须使用同一checkpoint，并重新编码规则：

```bash
$PYTHON_BIN -m retrieval.search --model eyeclip --checkpoint outputs/eyeclip_E1_finetuned/last.pt --output outputs/eyeclip_E1_internal
$PYTHON_BIN -m evaluation.evaluate_retrieval --run outputs/eyeclip_E1_internal
```

## Phase 4：评价与词表审核

内部指标`JudgeSupportedRuleHit@K`是TopK包含已知支持rule_id，分别统计全支持/免审核支持；不是独立图像视觉真值。内部没有可靠疾病标签，因此不从支持规则病名推导图像疾病。

外部`RuleHit@K`是任务指定的target疾病代理指标：与真实疾病映射命中，不证明规则全部形态可见。`DiseaseHit@K`对规范疾病的完整规则分数取max；未映射的target组仍保留为竞争者。Strict/Hierarchical、每病种、Macro均输出。数据未包含的疾病不假定健康或负例。

现有映射99条中，36 exact + 4 synonym没有审核标记，59 subtype仍要求人工审核。默认不启用这些未批准层级关系，Hierarchical因此可能等于Strict。每个外测运行输出`mapping_approval_template.csv`，填写approved/reviewer/evidence之后通过`--mapping-approvals path.csv`显式使用。不用模糊匹配，不执行旧build_mapping.py，也不修改原映射项目。

疾病映射限制会使某些外测病种在Strict下无可匹配rule，这会正常计为0而不是删除该类别。重复/跨标签冲突检查并不替代患者级或近重复审核，无法排除预训练语料已见过部分公开图像。

## 测试及汇总

```bash
$PYTHON_BIN -m unittest discover -s tests -v
$PYTHON_BIN -m scripts.summarize
```

最后生成：experiment_summary.md、data_statistics.json、model_comparison.csv、per_disease_metrics.csv、retrieval_examples.csv。所有统计对应实际成功的运行，不生成伪造指标。不能把零样本、8步Smoke与正式微调混为一谈。
