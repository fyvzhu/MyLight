# Unicorn与A–C轻量结果包

- [comparison.md](comparison.md)：正式评测对比、协议、限制。
- comparison.json：完整汇总指标、方向明确的配对比较。
- per_seed.csv：4组×10个最终评测种子，共40行。
- validation_per_seed.csv：4组×30次验证×10种子，共1200行。
- development_report.md/json：原分析脚本生成的验证开发报告；不能当最终测试成绩。
- raw/：原样复制的每组最终指标、120份验证指标、40份全网需求诊断、模型身份记录。
- protocol.json、manifest.json：协议、源文件位置与SHA256校验和。

模型本体已另在原study路径提供，见[MODELS.md](MODELS.md)；指标小包不重复复制模型。
优化器、逐秒轨迹、原始仿真CSV和日志继续留在本机。
raw交通诊断中嵌套traffic_seed可能保留默认值；以文件名和evaluation_identity中的种子顺序为准。
报告由已有训练和评测输出整理，没有新增训练或评测。
