# 通用 WASM + FHE 服务 v2.1（Retina 示例）

WASM 和 FHE 服务提供通用接口；`examples/retina/` 是十样本、split=0.9、输入与参数均公钥加密的接线示例。其他模型须符合现有算子、布局和资源预算，替换模型、可信处理脚本及示例校验逻辑即可接入。

## 包内容与材料归属

```text
wasm/WASM-0.2.0.zip                通用浏览器运行时、接口类型
image/fhe-service-v2.1.tar.gz       通用 FHE 服务镜像
web/serve.py                      静态资源辅助服务
web/batch-workflow.mjs             通用批次接线示例
examples/retina/
  model-owner/
    model.onnx                    模型方：原始完整模型
    compile-config.json           模型方：编译配置
    preprocess.js                 模型方提供、数据方审核使用的预处理
    postprocess.js                模型方：解密后的指标计算
  data-provider/dataset/
    images/  disk/  lesion/       数据方：十份原图及对应掩码
    risk_factor_5.xlsx            数据方：原始临床指标
    label.csv                     示例验收标签；仅算指标时需要
  index.html  workflow.mjs         Retina 验收页面及接线
start.sh  README.md  manifest.json  SHA256SUMS  LICENSE
```

脚本只存一份，不嵌入通用 WASM ZIP。本包不含 prepared、预生成密钥、加密参数或结果密文。
示例包汇集双方材料，网页在同一浏览器中演示两种角色；目录划分不是权限隔离。
正式接入时完整 ONNX、suffix 明文参数和私钥只留模型方；数据方获得独立 prefix、可信预处理脚本、公开输入/任务元数据和仅公钥上下文。标签按实际业务授权交接。

## 启动与十样本验收

需要 Linux x86_64、Docker、NVIDIA 驱动/Container Toolkit 和桌面 Chromium。
本镜像 CUDA 架构 89，实测 RTX 5880 Ada 48 GiB；其他硬件需验证兼容性。
建议主存至少 48 GiB、可用磁盘至少 20 GiB。无需宿主 CUDA、Python 或 Node。

1. 解压，运行 `bash start.sh`。已有同名容器时先停止并删除。
2. 打开 `http://localhost:8000/`，依次选择交付根目录和脚本提示的服务数据目录。
3. 点击开始。示例从原图实际执行完整链路，新生成一次密钥，并与原始完整 ONNX 的浏览器参考输出比较；全部 20 个 logits 最大绝对误差必须 `<0.1`。页面可下载报告。

预/后处理、setup、provision、输入加密和解密默认各 4 Worker。依赖均在包内，无 CDN。
私钥留在模型方浏览器 OPFS；容器 `/data` 仅含公开评估材料、加密参数及输入/结果密文。
每个 GPU 任务独立进程执行，同批样本复用一次上下文加载，任务退出后回收 native/Go/GPU 资源。

## 模型方与数据方的逐步流程

1. **准备材料**：模型方提供完整 ONNX、编译配置和可信预/后处理脚本；数据方准备原始图像、掩码、指标等。双方约定输入名称、dtype、shape 和样本 ID。切分还需一份经授权的代表样本，先用同一预处理生成其张量及 inputs manifest。
2. **模型方切分**：`prepareSplit({source, ratio:'0.9'})` 使用代表样本的具名输入确定形状、观察边界并验证切分。ONNX 的输入名称来自模型，首个样本提供具体绑定，不把运行样本数固定为十个。
3. **模型方导出 prefix**：`exportPrefix({split})` 生成独立标准 ONNX、仅其引用的权重和 prefix manifest。数据方只获得此 prefix 产物，不获得完整模型或 suffix 明文参数。
4. **模型方准备 Runner**：依次调用 `compileHighLevel()`、`generateLowLevel()`；`setup()` 新建密钥或 `restore()` 恢复兼容密钥；`provisionRunner()` 加密 suffix 参数并产生公开 Runner 包。`setup()` 的公共评估上下文按 `profileId/keyIdentity` 只部署一次，Runner 通过引用复用它，私钥不交给服务。
5. **模型方导出仅公钥材料**：`exportPublicContext()` 生成 `public_context.bin`，只含 CKKS 参数和公钥，不含评估密钥或私钥；连同 prefix 和公开输入/任务元数据交给数据方。
6. **数据方选择批次**：授权网页读取原始批次，例如十张原图、对应掩码和 XLSX。这里使用本地文件句柄；跨机器传输由现有 TAA 平台负责，不新增 FHE HTTP 上传接口。
7. **数据方预处理**：通过 `runProcessingBatch({moduleURL: preprocessURL, ...})` 调用可信 `preprocess.js`。Retina 示例生成 `input_0`、`input_1`、`input_2` 的原始张量 `.bin` 及批量 `inputs.json`；其他任务由自己的脚本定义输入。
8. **数据方运行独立 prefix**：`runPrefix({prefix, inputDirectory, inputsManifest})` 逐 case 推理并生成 crossing `.bin`、逐样本 manifest 和批次 run manifest。默认不生成 CSV；旧格式可显式选择 `outputFormat:'csv'`。
9. **数据方导入公钥**：在仅持有公开任务元数据的数据方客户端调用 `importPublicContext({inputFile})`，导入步骤 5 的文件。该客户端不具备解密能力；输入与参数默认使用模型方同一公钥加密。
10. **数据方加密批次**：`encryptBatch({mode:'server', run})` 验证 prefix 绑定并逐份加密，生成批次输入密文 ZIP 及本地 manifest。运算使用有界 Worker，ZIP 顺序流式写入。
11. **提交并执行 FHE**：将公开 Runner 和输入密文 ZIP 通过授权目录有界落盘，或交由 TAA 传输至服务 `/data/tasks/<taskId>/`；调用现有 `POST /api/v1/tasks`。服务读取 ZIP 条目与任务输入契约建立 case 列表，加载共享评估上下文，GPU `runtime_lazy` Runner 串行处理多个 case；不依赖浏览器 OPFS 中的本地 batch manifest。
12. **获取真实结果**：等待任务完成且结果 API 的 `download_url` 就绪，下载由 `<case_id>.result.bin` 组成的 ZIP。每个文件是对应 case 的结果密文。
13. **模型方解密批次**：持有私钥的客户端调用 `decryptBatch({mode:'server', outputName, inputFile, inputBatch})`，校验 case 集合并输出逐样本 float64 `.bin` 和 manifest。CSV 仅按需导出。
14. **模型方后处理**：通过 `runProcessingBatch()` 调用可信 `postprocess.js`。Retina 示例结合已授权标签计算 accuracy、AUC 等；这些指标不能替代全部 logits 的误差验收。

上述是分角色集成顺序。自动演示为了直接使用首个样本切分，会先预处理所选批次，再调用切分和编译；同批模型/密钥/参数工作各一次。最后另用模型方完整 ONNX 调用通用 `runModel()` 做数值验收，这不是 FHE 服务的业务推理步骤。

## 接入与校验

通用 WASM 接口见内层包 `dist/index.d.ts`；处理脚本由 `runProcessingBatch({moduleURL, ...})` 指定。
通用接线见 `web/batch-workflow.mjs`；`examples/retina/workflow.mjs` 包含 Retina 路径、十样本和输出几何检查，应由其他模型自己的接线替换。
公开评估目录为 `/data/keys/<profileId>/<keyIdentity>/`，任务持有 `evaluation_context.json` 引用。
现有 FHE 任务、进度/SSE、取消和结果 API 保持不变，不提供 HTTP 上传接口。

`LATTI_SERVICE_DATA`、`LATTI_CONTAINER_NAME`、`LATTI_API_PORT`、`LATTI_WEB_PORT` 可覆盖启动值。
端口仅绑定本机，生产部署沿用平台鉴权。停止：`docker stop latti-fhe-v21`。
校验：`sha256sum -c SHA256SUMS`。运行生成的数据不属于发布包。
