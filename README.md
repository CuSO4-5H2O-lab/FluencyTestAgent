# FluencyTestAgent

基于 Agent 的视频卡顿/掉帧智能检测系统。

## 功能

输入一个视频文件，自动：
1. 检测丢帧、卡顿段、画面冻结
2. 定位异常时间点
3. 由 LLM（GLM）给出根因分析

## 环境要求

- Python 3.12
- FFmpeg（需在 PATH 中）
- uv 包管理器

## 安装

```powershell
uv sync