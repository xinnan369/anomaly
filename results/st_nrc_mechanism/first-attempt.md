# 首次执行异常

运行目标为 `audit`，启动提交 `68939732ad2c139c2deab9f470b23439096a564a`。Bird 完整 SHA 与 fit 扫描步骤耗时 14.13 秒。进程退出码 1，第一次资源读数失败。以下为退出时的关键日志。

```text
Bird verified 14.13s
  File "tools/attribution/st_nrc_run.py", line 98, in gate
    if time.monotonic() - start > WALL_LIMIT or resource() > WORKING_SET_LIMIT:
  File "tools/attribution/st_nrc_run.py", line 88, in resource
    ensure(
ValueError: could not query process memory
```

Windows 64 位进程句柄原先采用 ctypes 的默认返回类型。补充明确的指针宽度及调用签名后，独立调用能读取 31,981,568 字节的峰值工作集，8 项虚拟测试复验通过。在新目录重复完整核查。代码修正仅涉及资源探针，冻结配置、数学、置换及原始缓存保持原样。
