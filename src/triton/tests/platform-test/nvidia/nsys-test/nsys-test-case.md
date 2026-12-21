# Kaldi Triton `nsys` 平台依赖验证规范

## 定位

`nsys` 测试用于验证运行时调用链，不用于替代单元测试或集成测试。

它回答两类问题：

- Triton Dispatch 是否在真实 C++ 入口中被命中
- 目标模块是否已经摆脱 `cuBLAS` / `cuSOLVER` / `cuSPARSE` 等 vendor library 的业务依赖

## 执行前提

- 待测模块已有单元测试与集成测试结果
- 采集命令可重复执行
- 输出目录使用 `profiles/verify_<YYYYMMDD>_<module>/`

## 必须归档的文件

- `app-command.txt`
- `.nsys-rep`
- `.sqlite`
- `*_nvtxsum.csv`
- `*_cudaapisum.csv`
- `*_gpukernsum.csv`
- `README.md` 或 `report.md`

如有输入工件或截图，一并放入对应目录的 `artifacts/` 或同级目录。

## README 必须包含的内容

- 日期
- 执行命令
- 环境变量
- 输出文件清单
- Verdict
- Evidence
- Vendor-library check
- Conclusion

## PASS / FAIL 判据

`PASS`：

- 目标运行链路命中预期 `Dispatch::triton_*`
- 目标 Triton kernel 出现在 GPU kernel 汇总中
- 未观察到业务路径上的 `cublas*` / `cusolver*` / `cusparse*` runtime 调用

`FAIL`：

- 未命中目标 Dispatch
- GPU kernel 汇总未出现目标 kernel
- 业务路径出现 vendor-library runtime 调用

`PENDING`：

- 无 GPU 环境，或 probe 尚未稳定复现

## 命名规范

- 单次采集目录：`verify_<YYYYMMDD>_<module>`
- rerun：`verify_<YYYYMMDD>_<module>_rerun`
- 汇总报告：`nsys-test-report-<YYYYMMDD>.md`
