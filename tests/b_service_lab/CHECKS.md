# 检查证据与边界

最终机制代码：results/check_v4/checks.json，真实检查约97秒。

- 新框架单元测试14项通过。
- 原traffic_suite单元测试41项通过（2项环境门控跳过）。
- 真实SUMO：2个Worker、150秒、2次PPO更新、验证、保存全部通过。
- 分段1+1与连续2轮：模型、优化器、根/Worker随机数、日志边界一致；选模数值一致。
  study各自checkpoint哈希包含归档元数据，因此仅比较选模语义而非要求不同artifact哈希相等。
- 私有Ray与本地CPU采样/更新模型完全一致；不连接或停止其他Ray集群。
- 再运行同一已完成目标不增加更新。
- 600秒验证推理产生76辆完成车辆及有效ATT；这只是运行检查。
- 6Worker、239×150节点、完整3600秒更新尺寸：有限损失且新增路径梯度非零。
  使用重复真实短轨迹构造，内存内一轮优化，不保存正式训练模型。
- 独立最终评测入口已用短测final模型跑通；分析入口跑通。
- 源文件/正式项目与原B保持不变。CPU初始化不消耗基线随机数；CUDA重设问题已修复并通过mock回归检查。
- 独立只读审查未留Important/Critical问题。

## 全仓历史测试的既有失败

另执行了顶层unittest discover，91项，4失败、10错误、1跳过；未宣称全仓全绿。
完整输出：results/root_regression_artifacts/root_tests.log。
失败涉及已删除的AES参考源码、DisPPO历史before_commit.txt/轨迹/模型、已清理的评测目录，
以及旧测试仍期待固定旧Critic源码/ild.out和旧验证种子非法配置。它们不导入新框架；
为遵守用户要求，没有修改正式代码/配置来迎合旧断言，也没有重新训练历史算法补齐数据。
全仓测试新写的历史日志已还原，其他生成物收回本目录results。

具体失败/错误名称：

- ERROR: test_01_reference_formula_and_state_resume (test_aes_integration.AESChecks)
- ERROR: test_01_baseline_initialization_and_update_exact (test_disppo_integration.DisPPOChecks)
- ERROR: test_02_author_dgae_and_quantile_loss (test_disppo_integration.DisPPOChecks)
- ERROR: test_03_variants_and_all_clipping_modes (test_disppo_integration.DisPPOChecks)
- ERROR: test_04_configurable_head_and_checkpoint_architecture (test_disppo_integration.DisPPOChecks)
- ERROR: test_06_quantile_head_does_not_shift_initial_actor_sampling (test_disppo_integration.DisPPOChecks)
- ERROR: test_07_shared_normalization_math_and_driver_inputs (test_disppo_integration.DisPPOChecks)
- ERROR: test_08_phase_sum_mean_and_zero_mean_offsets (test_disppo_integration.DisPPOChecks)
- ERROR: test_09_heterolight_only_changes_requested_normalization (test_disppo_integration.DisPPOChecks)
- ERROR: test_historical_csv_only_command_preserves_data (test_evaluation_metrics.RealMetricTests)
- FAIL: test_invalid_validation_seed_counts_have_no_fallback (test_config.ConfigTests) (validation={'interval': 50, 'num_seeds': 10, 'seeds': [2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2900], 'policy_seed': 2026, 'max_steps': 3600, 'metric': 'ATT'})
- FAIL: test_real_evaluation_matches_prior_outputs_and_reference (test_evaluation_metrics.RealMetricTests)
- FAIL: test_critic_update_is_unchanged (test_run_outputs.RunOutputTests)
- FAIL: test_training_and_all_evaluation_entrypoints (test_run_outputs.RunOutputTests)
