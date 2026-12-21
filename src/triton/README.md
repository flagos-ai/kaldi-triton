# Kaldi Triton 技术说明

[项目首页](../../README.md) · [多平台构建](../../docs/multi-platform.md) · [功能验证](../../docs/testing-guide.md)

## 从 Kaldi 调用到设备执行

以矩阵归约为例，先在 [共享 kernel](kernels/cudamatrix/reduction.py) 中定位运算，再沿目标平台的 [AOT 编译入口](compile_all.sh) 查找对应产物。Kaldi 的 [cudamatrix 构建规则](../makefiles/triton_cudamatrix.mk) 根据后端和已生成的库决定启用哪些调用分支。编译时缺少库，运行时再设置环境变量也无法补上该入口。

| 目录 | 职责 | 修改后如何检查 |
|---|---|---|
| [kernels/](kernels/) | 共享矩阵、声学特征、chain HMM 和批量解码实现 | 用相同输入和 CUDA 参考数据检查数值、填充、边界与索引 |
| [aot/](aot/) | 按设备生成代码、C ABI、头文件和元数据 | 检查入口符号、架构、参数类型和共享内存要求 |
| [include/](include/) | Kaldi 侧公共声明 | 对照调用点与启动器中的参数顺序、类型和流 |
| `generated/` | 当前设备生成的产物，按子系统分类 | 在目标机重新生成，检查动态依赖和可见符号 |
| [tests/](tests/) | 各层功能测试及输入清单 | 先验证模块，再执行完整清单和实际任务 |

## 平台适配

| 平台 | 编译与调用路径 | 说明 |
|---|---|---|
| NVIDIA | CUDA 后端、PTX 和 Driver API | [算子映射](PROGRESS_NVIDIA.md) |
| 昇腾 | CANN、npubin 和原生 npu_rt C ABI | [设备与流](PROGRESS_ASCEND.md) |
| 寒武纪 | MLU 目标文件、CNRT | [动态库与清单](PROGRESS_CAMBRICON.md) |
| 海光 | HSACO 和 HIP launcher | [架构与工具链](PROGRESS_HYGON.md) |
| 摩尔线程 | mubin 和 MUSA Driver API | [驱动与兼容头](PROGRESS_MTT.md) |
| 平头哥 | cubin 和 PPU CUDA 兼容接口 | [SDK 与构建](PROGRESS_T-HEAD.md) |

平台键决定编译工具链，`KALDI_KERNEL_BACKEND` 选择计算路径，运行时设备名由平台提供。部分推理操作支持[原生库分支](aot/NATIVE_INFERENCE.md)。确认单个 kernel 是否执行时，应结合设备记录与调度测试，不能只看导出符号的名称。

## 接口约定

- 保持原有参数顺序、数据类型、步长和流语义。将嵌套结构或指针数组展平时，验证字段偏移、空指针、对齐方式及输出回写。
- 同一批次中，设备缓冲区在异步任务结束前必须保持有效。主机读取和跨流复用前处理同步，详见[驻留操作说明](tests/async-resident/README.md)。
- 同一算子可按数据类型和常量参数生成多个 C ABI 入口。算子数、导出符号数、测试用例数应分别统计。测试构建器的[目标注册表](tests/kernel-test/kernel-test-script/builders/aot_registry.py)记录平台脚本和对应产物。
- 新增算子时，先更新共享实现，再补平台编译、Kaldi 调用、数值参考和调度检查。明确写出不支持的类型和回退条件。

## 版本和示例

仓库根目录运行 `bash src/triton/tools/get_version.sh`。[VERSION](VERSION) 维护本项目发布号。Kaldi 基线来自 `src/.version` 和检出历史。构建版本不包含未提交改动。

- [批量特征复制](BATCH_COPY.md)
- [ASR 模型和语料](PROGRESS_ASR_TEST_ALL.md)
- [官方 recipe 及评分方式](PROGRESS_RECIPE_TEST_ALL.md)
