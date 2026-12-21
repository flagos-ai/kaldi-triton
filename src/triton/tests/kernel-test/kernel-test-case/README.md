# Kernel Test Cases

本目录保存新框架下的 kernel 算子测试正式清单。

当前内容：

- `smoke.yaml`：共享 smoke 清单
- `kernel-test.yaml`：共享全量 kernel 清单

约定：

- 清单里的 `backend` 表示实现路线，不表示设备平台。
- 平台差异只能通过 `runtime_device` 与环境 bootstrap 进入共享路径。
- 不再保留平台专用 kernel case 目录。
- `cuda_decoder_native` 是仅 NVIDIA 的独立 C++ harness，不属于共享清单；
  `cuda_decoder` 的 replay 会校验其随 CUDA baseline 提交的 tensor bundle，
  非 NVIDIA 平台不编译或执行该 harness。
