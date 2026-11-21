# 无水印均匀抽帧基准

此文件夹独立运行均匀抽帧基准，不导入 Agentic/STRIVE 实现。默认均匀抽取至多 32 帧，`--n-frames` 可改为 16 或 8；短视频上传所有帧，不加水印。题目逐个执行，每题单次回答。结果和看板数据写入本目录 `result/`。

数据集从 `dataset` 下的文件硬链接读取共享的 `../dataset`。运行前配置 VLM 环境变量：

```powershell
python -m pip install -r requirements.txt
python launch.py run_uniform32.py --run-id uniform32_experiment_name
```

中断续跑：

```powershell
python launch.py run_uniform32.py --run-id uniform32_experiment_name --resume
```

输出上限默认为 256 token，可用 `--max-tokens` 设置为 1–1024。同一个 RUN_ID 续跑时必须保持帧数、输出上限和来源相同。CSV 和 Excel 保存 `MaxTokens`、`CompletionTokens`、`FinishReason`，`length` 表示生成触及输出上限；没有有效答案时记为失败并移出活动队列。

仅对旧实验的失败题增加输出预算，必须另开补充实验。例如在本目录运行：

```powershell
$SourceCsv = '.\result\Qwen_Qwen2.5-VL-7B-Instruct_original_run_output.csv'
python launch.py run_uniform32.py --n-frames 16 --max-tokens 1024 --run-id original_run_retry1024 --retry-from $SourceCsv
```

原 CSV 只读，补跑文件仅包含失败题并保留原题号，`SourceRunID` 标明来源。中断后重复同一命令并加 `--resume`。补充结果不属于统一 256 token 的原基准，论文中应单独报告；若展示合并统计，需注明使用了不同输出预算。

生成报表（原实验与补充实验分别导出）：

```powershell
python launch.py eval.py '.\result\Qwen_Qwen2.5-VL-7B-Instruct_original_run_retry1024_output.csv'
```

验证：`python launch.py -m unittest discover -s tests -v`。
