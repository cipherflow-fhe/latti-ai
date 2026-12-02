# Latti 浏览器 WASM 0.2.0

提供 ONNX 切分、明文前缀推理、两级 FHE 编译、密钥生成/恢复、输入或参数加密，以及结果解密接口。可集成到普通桌面 Chromium 网页，**用户无需安装插件或手动安装 ONNX、Python、Go、Node.js、CUDA**；所需浏览器运行时与依赖已随包提供。

## 网页集成

1. 将完整 `dist/` 部署为网站静态目录，保留内部相对路径。建议与页面同源，正确提供 JS/WASM MIME 类型（WASM 为 `application/wasm`）。
2. 页面导入 `dist/index.js`，为按钮接入接口、文件选择、进度和错误提示。
3. 用户访问页面后，浏览器按接口调用自动下载资源、启动 Worker 并加载 WASM，计算在用户设备上执行。首次加载需要等待；用户只需选择文件并授权目录读写。
4. 原生 FHE 后缀推理由独立部署的 Server/Runner 执行。独立 WASM 包不含服务器；下述组合交付包另含 FHE 容器镜像，通过用户授权的本地挂载目录或已有 TAA 传输接入现有任务 API。

| 访问方式 | 条件 |
| --- | --- |
| `https://你的域名/…` | 可从其他设备访问，需有效安全连接。 |
| `http://localhost:端口/…` 或 `http://127.0.0.1:端口/…` | 当前用户设备上必须已有静态服务；`localhost` 指用户自己的设备。 |
| 远程普通 HTTP 或 `file://` | 不作为支持的运行入口。 |

浏览器需支持 WebAssembly、模块 Worker、OPFS（含 `SyncAccessHandle`）、Web Locks，以及目录选择所需的 File System Access API。较大任务需要足够内存和磁盘配额。

`openBrowserClient()` 启动加解密 Worker；模型工具首次执行操作时才加载 Pyodide/ONNX/ORT。Worker 由浏览器管理，无需用户启动系统进程，页面关闭后不会继续作为独立服务运行。用完调用 `close()`。

包内 `dist/example.html` 提供密钥、任务绑定和 CSV 加解密示例。ONNX 切分、编译等完整按钮流程需由项目接入。离线缓存需项目另行配置；密钥和任务不会自动跨设备或网站地址同步。

## 核心接口

| 接口 | 用途 |
| --- | --- |
| `openBrowserModelTools()` | 创建模型工具，支持进度回调与超时设置。 |
| `prepareSplit({source, ratio, workerStages?})` | 从 ONNX 和具名张量（`.bin + manifest` 或旧 CSV）切分模型；默认单 Worker，`workerStages:2` 在观察推理后重建，`'isolated'` 保留逐 checkpoint 隔离。`ratio: '0'` 不生成 prefix，suffix 保留完整原始 ONNX。 |
| `exportPrefix({split, outputDirectory?})` | 从已验证的 split 流式导出独立 prefix 图、必要权重和公共接口。 |
| `runPrefix({prefix, inputDirectory, inputsManifest, executionProvider?, sessionMode?, outputFormat?})` | 只读取独立 prefix 和数据方张量，默认生成原始二进制边界张量及样本绑定；`outputFormat:'csv'` 保留旧输出。 |
| `runModel({source,inputDirectory,inputsManifest})` | 批量运行原始完整 ONNX，复用一个 ORT/WASM 会话，生成全部输出的 bin+manifest，供独立参考比较。 |
| `compileHighLevel({split, deploymentMode, compileConfig?})` | 编译高层任务；也可用 `source` 替代 `split`。 |
| `generateLowLevel({task})` | 生成 MegaAG、签名及密钥需求。 |
| `openBrowserClient({clientDirectory, keyDirectory})` | 打开任务客户端；通过 `setup()` 生成密钥或 `restore()` 恢复。 |
| `exportPublicContext()` / `importPublicContext({inputFile})` | 流式交接仅含参数和公钥的上下文；导入会清除私钥及解密能力。 |
| `encrypt()` / `encryptBatch()` | 用模型方公钥加密输入文件或批次，包括参数加密模式。 |
| `decrypt()` / `decryptBatch()` | 默认解密为 float64 `.bin`；`outputFormat:'csv'` 显式输出 CSV。批次校验输入和结果样本集合一致。 |
| `exportTensorCSV({inputFile,tensor,outputFile})` | 将已有原始张量有界转换为 CSV，供按需下载或外部工具使用。 |
| `uploadProcessingScripts()` | 将可信操作方选择的预处理/后处理 JS 上传到所选静态资源目录，生成 SHA-256 manifest。 |
| `provisionRunner({task, parameterDirectory})` | 逐密文加密参数，生成公开 Runner 包。 |
| `decryptOutputs({task, outputFile, run?})` | 校验并解密原生返回的全部输出。 |
| `cancel(requestId?)` / `close()` | 取消当前操作或关闭会话。 |

`ratio: '0'` 时没有 prefix，原始具名 CSV 仍须经公钥加密后送入默认 Runner；后续编译、密钥生成/恢复、参数 provision 和输出解密接口不变。suffix 与原始 ONNX 及外部权重逐字节一致。完整大模型验收使用 `openBrowserModelTools({timeoutMs: 7200000})`；参数生成器的 30 分钟限制按单次请求刷新，持续进行的 provision 可以超过 30 分钟。

High-level 编译在同一个 Worker 内先将权重外置，再仅对图元数据做 shape inference；卷积/矩阵权重按最多 1 MiB 的输出分片转换到 H5，完成后删除编译临时权重。`compileHighLevel({...options, profileMemory: true})` 可启用各子步骤的 Python 分配峰值测量，结果写入 `browser_compile.json` 的 `stages`，并通过 `high-*` progress 事件返回。该选项有计时开销；Python 分配峰值、WASM 容量与浏览器 RSS 是不同口径。

Provision 按当前 slot 向量需要的索引读取 H5，每次最多读取 32768 个值；密文偏移索引和参数 manifest 随密文生成流式写入，Runner 文件 manifest 也逐项写入。参数签名、布局、密文容器和 native Runner 接口保持兼容。

完整参数与返回类型见 `dist/index.d.ts`。模型产物返回 `{directory, manifest}` 文件句柄；可选 `outputDirectory` 指定输出父目录，操作会创建独立子目录。

## 密钥恢复与流式写入性能

`restore()` 默认只读取并校验私有 `full_context.bin`、恢复 SK/PK 和密钥身份，不访问评估上下文。返回 `evaluationContextValidation: 'deferred'`，以及 `timings.manifestMs`、`fullContextHashMs`、`restoreKeysMs`、`keyIdentityMs`、`evaluationContextValidationMs` 和 `totalMs`。缺少评估文件不影响仅需 SK/PK 的输入加密、参数编码加密和结果解密能力；`provisionRunner()` 仅绑定部署引用，不读取评估文件；实际可用性由 native Runner 加载时验证。

`restore({evaluationContext: 'verify'})` 同时完整校验评估文件并单独记录耗时；已恢复会话也可调用 `validateEvaluationContext()` 显式检查。验证读取当前文件快照，对比 profile、密钥身份、大小和完整 SHA-256；不依据文件名、mtime 或之前的成功记录跳过校验。默认恢复的 deferred 表示尚未验证该文件，不表示评估上下文可用。

`setup()` 将密钥直接流式写入最终目录，一边写入一边计算完整文件 SHA-256，不再复制临时密钥文件或重新遍历文件计算哈希。密钥 envelope 使用准确的前置长度，不修改 native wire 格式，不通过减少密钥或改变参数来加速；仍逐键生成、有界写入、最后提交 manifest。异常时删除未提交文件，清理失败保留 pending 标记以便下次恢复清理。

`setup()` 返回的 `evaluationContext: {directory, manifest}` 是独立公共部署产物，位于 `keys/<profileId>/public/`：仅含 `eval_context.bin` 和公开 `manifest.json`，后者绑定 `profileId`、`keyIdentity`、字节数（十进制字符串）及 SHA-256。评估上下文直接生成在此目录，不额外复制；`fullContext` 仍在独立 secret 目录，不向 Runner 交付。部署目录由调用方持久保存/上传一次，同一 profile 和同一密钥身份的多个任务可复用。

`provisionRunner()` 直接写参数密文和参数 manifest，同步计算 SHA-256。Runner 包包含小文件 `evaluation_context.json`，从受校验的密钥 manifest 绑定已部署的评估上下文，**不包含 eval_context.bin，不打开或遍历它**。返回 `evaluationContext` 引用及 `timings.evaluationContextReferenceMs`、`parameterEncryptionWriteHashMs`、`totalMs`；兼容字段 `evaluationContextCopyValidationMs` 恒为 0。引用提交成功不表示部署文件当前完整，不能据此开始可信计算。

native `InferenceRunner(taskDirectory, useGPU, device, evaluationDirectory)` 显式接收公共部署目录；命令行使用 `--evaluation-directory /shared/evaluation-directory`。Runner 对比任务引用和部署 manifest 的 profile/身份/大小/哈希，读取文件进入原有反序列化缓冲区的同时增量计算 SHA-256；哈希失败立即拒绝，成功后反序列化并核对实际公钥身份，再允许推理。不会为校验额外读盘一遍；后续样本复用已加载 context。新的引用包必须提供部署目录，旧的自包含 native 包仍可读取。独立部署必须先完整接收并提交，再对外提供；权限、传输和可信 manifest 发布由集成方管理。

setup 返回 `timings.preparationMs`（目录/预检）、`generationWriteHashMs`、`finalizationMs`（收尾/manifest提交）和 `totalMs`。以上组合计时包含写入和同步哈希，不声称是纯密码计算时间。

参数加密生产路径只做 Encode → 公钥 Encrypt → 序列化，不执行逐密文解密、Decode 或全部 slot 比较，也不提供自校验开关。参数 manifest 不再生成 `verified_count`、`encoding_max_abs_error`，计时不再生成 `verifyMs`。独立单元测试仍用测试私钥验证参数数值；端到端验收仍比较全部模型输出，要求最大绝对误差 `<0.1`。模型方持有的私钥仅用于最终结果解密，不传给参数计算 Worker。

## setup 的 residual/bootstrapping Galois-key 并行

`setup({setupWorkers: 1 | 2 | 4})` 默认为 4，支持对 residual 和 bootstrapping Galois keys 使用 2/4 个独立 Go WASM 生成 Worker。该选项与 `provisionRunner().parameterWorkers` 独立，参数加密默认仍为 4。

协调 Worker 只生成一套模型方 SK/PK 和一套 bootstrapping 临时密钥。residual 和 bootstrapping Galois keys 依次交给同一个 Worker 池，阶段切换时重新导入对应参数与秘密，避免同时保留两组 Worker。residual 阶段共享模型方 SK，bootstrapping 阶段共享同一临时秘密；Worker 使用独立 KeyGenerator 和随机源，不能分别重采样不同秘密后拼接。residual 重线性化键及 ring-swap/dense/sparse 切换键保留串行与分项计时。bootstrap 池在共同 skN2 确定后、切换键生成前启动，同时生成 bootstrap 重线性化键与首批 Galois keys；随后按原 wire 顺序写入。提前启动不额外创建 Worker，重线性化键与 Galois keys 共享同一 skN2，密钥数量、格式和 profile 保持不变。生成 Worker 需要秘密材料，这一点与仅持公钥的参数加密 Worker 不同；秘密不写临时文件、不进入公开部署、不记日志，结束/失败/取消时终止 Worker。

每个生成 Worker 同时最多保留一把压缩键，返回不超过 1MiB 的 transferable 分块，由协调 Worker 按原 key plan 顺序写同一个 eval 文件。协调 Worker 在写入中同步计算完整 SHA-256，写盘与哈希均完成后才提交 manifest。生成 Worker 不重复计算逐键哈希，不汇集整个 key set 或另写完整临时 eval。待写键/分块窗口受 Worker 数限制；原压缩格式、前置长度、profile、完整评估键计划与 native reader 保持兼容。

`setup().timings.detail.pool` 记录 Worker 数、初始化耗时、各 Worker 完成键数、生成/打包累计耗时、峰值在途键数和分块大小；`pool.phases.residual/bootstrap` 分别统计两个阶段；bootstrap 的完成数包含重线性化键，`crypto.relinearizationGenerationMs` 单列它的生成工作时间。`bootstrapRelinearizationCopyHashMs` 记录协调端读取/落盘该键的墙钟时间。`residualParallelCopyHashMs`、`bootstrapParallelCopyHashMs` 表示对应阶段的流式传输、写盘、哈希及等待墙钟。`detail.hashMs` 记录协调端增量 SHA-256 执行时间。各项存在重叠，不能直接相加。

使用 `LATTI_SETUP_WORKERS=1|2|4 LATTI_SETUP_ROOT=/tmp/retina-setup-check CHROME_PATH=/path/to/chromium node tests/setup-refresh.mjs` 可复用已验收的 Retina split/prefix，重新执行 setup、参数加密、输入加密、真实 native GPU、WASM 解密和独立完整模型对照。`LATTI_PARAMETER_SOURCE` 指向原验收目录。新密钥要求输入和参数重新加密，不能复用历史密文。

`detail.evaluationWallMs` 和 `fullWallMs` 分别记录公开评估文件和私有文件的完整阶段墙钟。每个阶段用 `HashMs`、`InputWaitMs`、`OutputWaitMs`、`ActiveMs` 四项互斥拆分，四项之和等于对应 `WallMs`。`ActiveMs` 包含协调端密钥生成、序列化与复制；`InputWaitMs` 包含等待生成 Worker 的输入块；`OutputWaitMs` 包含 JS 写盘/flush/close、池初始化与事件交接，不能全称为磁盘时间。原 `evaluationGenerationSerializationMs` 保留兼容口径，等于 `evaluationActiveMs + evaluationInputWaitMs`。

`pool.phases.residual/bootstrap.wallMs` 从各阶段首批任务启动计到最后一把键消费结束，bootstrap 包含与切换键生成的重叠。`lanes[i]` 分别记录每个 Worker 的 `generationMs`、`packingMs`、`outputWaitMs` 等累计值。等待包含协调端哈希/写盘与按顺序消费造成的背压，不能算作密码生成时间；跨 Worker/阶段及协调端计时均不能直接相加。默认计时不增加逐key日志或完整key缓存。

公开评估上下文和私有密钥文件均使用 Go 标准库增量计算完整 SHA-256，与原始流式写入同步完成。

## 参数加密计时与并行

`setup({chunkBytes, ioMode})` 与 `provisionRunner({..., chunkBytes, ioMode, parameterWorkers})` 默认使用 `chunkBytes: 1048576`、`ioMode: 'auto'`；provision 默认 `parameterWorkers: 4`。对比诊断可选 65536、`'async'` 和 1 个 Worker；`parameterWorkers` 另支持 4、8，默认仍为 4。不改变密码参数、密文格式。批量样本数仍由输入清单决定。

输出先在 WASM 内按 1 MiB 聚合，再跨 JS 边界。在 Dedicated Worker 中，OPFS 文件优先使用 `FileSystemSyncAccessHandle`，正确处理短写，成功时 flush/close，失败时清空当前未提交文件并释放句柄；manifest 仍最后提交。OPFS 同步写入本身不提供 WritableStream 的原子替换语义，因此只用于操作拥有的未提交输出，不能覆盖已发布包。普通用户选择目录不支持同步句柄时回退 `createWritable()`，权限和磁盘错误直接传播，不用回退掩盖错误。异步回退和同步路径均保留取消、失败清理与已有产物保护。

参数并行默认使用四个独立 Go WASM Worker，无需 SharedArrayBuffer，按密文分工，同一参数文件中的密文也可同时计算。每个 Worker 仅导入模型方的公钥上下文，独立核对公开文件哈希、profile 与实际公钥身份，不接收私钥或评估文件；完成参数编码与公钥加密。模型参数物化 Worker 串行读取 H5，预取窗口最多与参数 Worker 数相同的结果；协调 Worker 按原顺序写容器、索引与 manifest，并同步哈希。参数计算 Worker 的临时 PK 仅在模型方浏览器内存中，任务结束、取消或失败时终止并释放；不会向数据方或 native Runner 导出私钥。额外 Worker 会增加内存占用，目标机器应按实际 RSS 验收。

`setup().timings.detail` 包含 `keyPairMs`、`evaluationGenerationSerializationMs`、`fullSerializationMs`、`hashMs`、`outputWaitMs` 和 `io`。评估生成与序列化仍为组合计时，已扣除对应输出等待及哈希耗时，不把它称为纯密钥生成时间。

`provisionRunner().timings` 增加 `modelPreparationMs`；`detail` 包含 `materializationMs`、`vectorDecodeMs`、`encodeMs`、`encryptMs`、`ciphertextSerializationMs`、`containerSerializationMs`、`hashMs`、`inputWaitMs`、`outputWaitMs`，以及 JS 的 `io.writeMs/closeMs/inputReadMs/writeChunks/syncFiles/asyncFiles`。多 Worker 的计算分项位于 `detail.pool.crypto`，同时记录启动与公钥导入耗时、各 Worker 完成数量和忙碌时间。`io.inputReadMs` 是等待输入源返回的时间，多 Worker 模式下包括等待计算结果，不能当作磁盘读取耗时。多 Worker 分项是各计算任务耗时之和，可大于墙钟时间；JS I/O、Go 等待及物化存在重叠，不能直接相加。`parameterEncryptionWriteHashMs` 是参数循环墙钟，pool 启动成本计入接口 `totalMs`。

开发性能对比可运行 `LATTI_PARAMETER_BENCHMARK=1 LATTI_BATCH_ROOT=/tmp/retina-parameter-performance CHROME_PATH=/path/to/chromium npm run test:batch`。该入口在同一任务和同一套密钥上依次测量 64 KiB/async/单 Worker、1 MiB/OPFS/单 Worker，并用默认四 Worker 参数包执行真实 native GPU 与批量解密；分项和 RSS 分别保存。前两次仅用于性能测量，其产物随后删除；实际 native 数值验收对应最后一个包。

## 默认主流程：Retina 十样本原图批量验收

默认输入是 `retina_degree8_02/task/client/demo_10/dataset` 的十份眼底、disk、lesion 图像及 `risk_factor_5.xlsx` 原始指标。`label.csv` 仅用于后处理结果指标，不进入模型推理。完整模型为 `model/epoch041.onnx`，切分比例固定 `'0.9'`。

**原图/指标 → preprocess.js 批量 `.bin + manifest` → 独立 prefix 串行推理 → 二进制边界张量直接公钥加密 → native GPU runtime_lazy 串行推理 → WASM 批量解密为 `.bin + manifest` → postprocess.js 指标。** CSV 仅按需导出。模型方独立完成 split、suffix high/low-level 编译、一次密钥生成和参数加密。除 native FHE 推理外，主链通过浏览器接口完成；模型工具运行于 Pyodide，prefix ONNX 默认尝试 ORT WebGPU 并可回退 WASM CPU，加解密为 Go WASM。隔离的 Python/ONNX oracle 仅用于开发验收数值比较。

| 角色/步骤 | API 或产物 |
| --- | --- |
| 数据方原始批次 | 可信 `preprocess_batch({inputDirectory, outputDirectory})` 将图像、临床指标转换为 `input_0` `[1,5,512,512]`、`input_1` `[1,2]`、`input_2` `[1,3]`；返回十样本 `inputs.json`。 |
| 模型方 split / 编译 | `prepareSplit({source, ratio:'0.9'})` 使用首样本确定接口并验证明文等价；`compileHighLevel()`、`generateLowLevel()` 只编译一次 suffix。 |
| 模型方密钥 | 首次 `setup()` 生成一对密钥，后续 `restore()` 复用。密钥生成与 `provisionRunner()` 参数加密独立计时。 |
| 模型方公开交接 | `exportPrefix({split})` 导出独立 prefix；`exportPublicContext()` 导出 `public_context.bin`，只含 CKKS 参数、公钥，没有评估密钥、私钥。 |
| 数据方 prefix | `runPrefix({prefix, inputDirectory, inputsManifest})` 只接受独立 prefix，逐样本读取 `.bin + manifest`，满足预算时复用一个 ORT 会话，其他模型逐节点按需读取权重。 |
| 数据方加密 | 仅持有公开任务 metadata 的客户端调用 `importPublicContext({inputFile})`，再 `encryptBatch({mode:'server',run})` 直接消费 prefix 张量；输入、参数使用同一个模型方公钥。 |
| native GPU | `evaluate_browser_task --mode server_provisioned_runner --gpu --task-dir ... --batch-manifest ... --output-dir ... --evaluation-directory ...`，复用 runner 串行处理批次，结果逐样本写目录。 |
| 模型方解密及后处理 | 返回 `<case_id>.result.bin` ZIP；`decryptBatch({mode:'server',outputName,inputFile,inputBatch})` 验证完整样本集合后串行解密，`postprocess_batch()` 计算 accuracy、specificity、sensitivity、AUC。 |

原始 CSV 已不再是默认流程起点。独立 CSV 入口保留供诊断及已有集成使用。新编译的参数模式默认 `input_mode='client_ciphertext'`；显式声明 `plaintext` 的历史任务仍可读取，但不能作为本次加密输入验收。

### 批次、上下文与角色边界

批量 `inputs.json` 使用：

```json
{"schema":"latti-ai.raw-input-batch.v2","samples":[{"case_id":"case-a","inputs":[{"name":"input_0","file":"input_0/case-a.bin","format":"raw","shape":[1,5,512,512],"axes":["N","C","H","W"],"dtype":"float32","order":"C","byte_order":"little","bytes":5242880,"sha256":"文件的完整SHA-256"}]}]}
```

原始张量没有文件头、压缩或 NPY 封装：按 manifest 的 dtype、shape、C 连续顺序、小端字节序解释，字节数必须精确匹配。Retina 预处理默认 float32；`preprocess_batch({...,outputFormat:'csv'})` 可显式保留旧格式。原始输入 dtype 必须匹配 ONNX；加密接口支持 float32/float64，按有界块将 float32 转为 Go 编码器需要的 float64，不写数值暂存数据。

`runPrefix()` 对每个样本校验名称、shape、axes、元素数量、有限值及声明的 SHA-256，依次写 `run/cases/<case_id>/sample_manifest.json` 和 crossing `.bin`，最后提交 `run_manifest.json`。schema `latti-ai.prefix-run.v2` 保存 split/prefix hash、全部 case ID 和逐样本 manifest hash；旧 CSV 和原单样本格式仍可读取。批量加密同时校验完整 case 集合和每份 crossing hash。批次逐样本串行调度，ONNX batch 维仍为 `N=1`，不把整个批次合并成一个大张量。

prefix 输入在元数据与分配预算检查后由 NumPy 读取一次，检查元素数量与 shape 匹配及数组有限值；二进制输入如声明 SHA-256 则核对，旧 CSV 输入不另生成未使用的哈希。

`prepareSplit()` 首次解析并检查输入后，将数组和绑定元数据保存到私有 checkpoint；标准 ONNX 路径后续重放时直接恢复数组，不再重复扫描、解析或哈希原 CSV。完成、失败或取消后随工作区清理。该缓存不属于公开交接产物，也不改变 CSV 输入接口。

`workerStages` 控制 Worker 生命周期，不减少切分、完整模型观察、prefix/suffix 推理及等价性检查。默认 `1` 全程复用同一个 Worker；`2` 在完整模型观察完成后重建 Worker，其余步骤在第二个 Worker 内完成；`'isolated'` 在每个已有 checkpoint 重建（标准非零 split 通常六阶段）。合并阶段减少环境初始化，代价是同一 Worker 内的堆和运行时缓存保留更久。大图或内存紧张环境可显式选择 `'isolated'`。

`encryptBatch({mode:'server',run:prefixRun})` 每批建立一次 prefix-run manifest 索引，逐样本继续校验 manifest、case ID、crossing 接口及文件哈希，直接消费已验证的二进制文件快照，无需交叉张量目录复制或 CSV 解析。旧 `inputDirectories` 入口仍支持 CSV。输入加密使用 1 MiB 输出块，在支持时使用 OPFS 同步写入，否则回退异步写入；每次仍只保留当前转换的块。同步输出块间累计运行超过 32 ms 后让出事件循环，以处理取消和关闭消息；单次密码原语仍需执行完毕，因此这不是取消响应时间上限。批次 `timings.transforms.cryptoDetail.io` 的 `yieldMs/yields` 记录调度开销。

批次现在对每个样本的 manifest 只读取、校验、解析一次，当前样本的全部输入复用这份已验证快照；文件内容和 SHA-256 仍逐输入检查。`timings.binding` 记录 `runIndexMs`、`sampleManifestMs`、`sourceBindingMs`、其中的 `crossingHashMs` 及 `totalMs`，另记录 `runManifestsRead/sampleManifestsRead`。`crossingHashMs` 是 `sourceBindingMs` 子项，不额外相加；旧 `transforms.bindingMs` 不再代表完整批次绑定成本。

`encryptBatch({mode:'server',run,inputWorkers:1|2|4})` 支持有界公钥输入加密池，默认 `4`。2/4 模式复用参数加密 Worker 的运行时与公钥导入，Worker 仅获得任务公开配置、CKKS 参数、公钥及当前输入文件，不获得秘密或评估上下文；每个 Go 实例独立初始化密码随机源。协调 Worker 校验输入及样本绑定，计算 Worker 输出完整原生 Feature 密文到各自临时文件，协调 Worker 按原 case/feature 顺序写 ZIP。每个 lane 的下一项只在上一项已写完 ZIP 后启动，最多保留 workers 份在途或待写结果，不积累整批密文于内存。

`timings.publicContextExportMs` 与 `pool.initializationMs` 记录每批额外初始化；`pool.workerBusyMs/completed/workerWasmPeakBytes/peakOutstanding` 记录各 lane 工作量和有界窗口。`encryptionZipPipelineMs` 包含并行加密、绑定与顺序 ZIP 写入；`transforms.cryptoMs` 在并行时是各任务累计工作时间，不能与批次墙钟直接相加或当作串行耗时。进度 `inputPool.wasmBytes` 是计算 Worker 已观察到的容量峰值之和，协调 Worker 容量另计，仍不等于进程 RSS。

取消和错误先让各计算泵停止、关闭文件句柄，再终止 Worker 并删除未提交输出；完成全部 ZIP/JSONL 后才提交批次 manifest。输入加密没有持有全批次张量，仍保留 O(N) case/hash/ZIP 元数据。ZIP writer 保留已有异步写入方式。解密使用独立的模型方私钥池，不能复用公钥加密能力。

独立输入加密验收可运行 `LATTI_INPUT_SOURCE=/tmp/已通过的retina验收目录 LATTI_INPUT_ROOT=/tmp/新的对照目录 PYTHON=/path/to/python CHROME_PATH=/path/to/chromium node tests/input-workers.mjs`。默认依次比较 1/2/4 Worker，每组独立浏览器、两次真实输入加密，第二轮输入送入 native GPU runtime_lazy 再解密并比较全部输出。该脚本只读复用 source 的参数包/密钥/预处理/prefix，组内不重新编译、生成密钥或 provision；完整原图链路使用主批次验收入口。对照目录必须为空，默认不是旧结果回放。

`decryptBatch({...options,decryptWorkers:1|2|4})` 默认 `4`，同时支持 server 结果 ZIP 和本地密文目录，以及默认 bin/显式 CSV 输出。模型方只把本会话 setup/restore 已验证的私有 full-context 文件快照和公开任务配置交给本站独立 Worker；每个 Worker 每批核对大小、完整 SHA-256、profile 与密钥身份并恢复一次，不读取评估上下文，不生成/复制新的私钥文件。仅持公钥或已导入公钥而撤销私钥能力的会话不能借磁盘上残留的密钥取得解密能力。

解密预先校验完整 case 集合，随后最多 `decryptWorkers` 个结果在途。每个结果只解包一次，Worker 直接写未提交的最终 bin/CSV，协调 Worker 按原顺序写 entries.jsonl，成功后统一提交 manifest；临时密文消费后删除。bin 的 shape/axes/字节数/最终 SHA-256 与串行模式一致。取消/close/错误先等待泵释放文件句柄，再终止所有 Worker 并清理未提交明文。`timings.pool.initializationMs` 包含每批 Worker 启动和私有上下文恢复，`decryptionPipelineMs` 包含解包、并行解密及有序记录；`transforms` 为各任务累计工作时间，不能视为并行墙钟。`progress.decryptPool.wasmBytes` 记录池内各 Worker 观测容量峰值之和。短批次可能因初始化变慢；可显式设 `decryptWorkers:1`。

解密对照可运行 `LATTI_DECRYPT_SOURCE=/tmp/已通过的retina原生验收目录 LATTI_DECRYPT_ROOT=/tmp/新的解密对照目录 PYTHON=/path/to/python CHROME_PATH=/path/to/chromium node tests/decrypt-workers.mjs`。固定 source 中真实 native 结果密文，每组独立浏览器，依次测试 1/2/4 Worker、各两轮，并用独立完整 ONNX oracle 检查全部结果；四 Worker 组省略该选项以验证 API 默认值。该入口只比较 WASM 解密，不重复 native 推理或生成密钥。

server 模式 `decryptBatch()` 直接读取传入的密文 ZIP 文件快照，每次仅解包当前样本，解密后原始 float64 流直接写入尚未提交的 `<case_id>.bin`，解码器按 packing 对最终文件做稀疏回写，关闭文件后以 Go 有界读取计算完整 SHA-256（`plaintextHashMs`），不复制明文文件。`entries.jsonl` 每项记录 `path/case_id/format/dtype/shape/axes/order/byte_order/bytes/sha256`，完整批次成功后提交 `format:'raw'` 的 manifest。shape 优先使用任务逻辑布局；无法从 packing 还原时记录一维向量，未知维度使用 `D0` 等轴名，元素顺序保持解码器顺序。失败和取消清理未提交输出。`decrypt()` 在返回引用的 `tensor` 字段提供同样元数据；`decryptOutputs()` 保留原有全部输出 CSV 兼容协议。

```js
const inputBatch = await provider.encryptBatch({mode:'server', run:prefixRun});
const results = await owner.decryptBatch({mode:'server', outputName, inputFile:resultZIP, inputBatch});
// 只在用户请求下载时转换一个结果；主链与后处理直接读二进制。
const record = JSON.parse((await (await (await results.directory.getFileHandle('entries.jsonl')).getFile()).text()).split('\n')[0]);
await exportTensorCSV({inputFile:await results.directory.getFileHandle(record.path), tensor:record, outputFile:csvHandle});
```

切分及编译的内部边界验证文件暂保留 CSV，以兼容既有编译器；它们不再是批量 prefix→加密→解密之间的数据交换格式。旧交付包的固定密文与 crossing 哈希绑定旧格式，应继续使用该包附带的 runtime；生成二进制流程交付包时须使用同格式的新验收产物。

`public_context.bin` 与 `eval_context.bin` 用途不同：前者只用于数据方加密；后者含评估密钥，由 native Runner 使用。公钥导入拒绝 full/eval 包、错误参数、截断和尾随数据，并清除当前客户端原有私钥/解密器。只导入公钥的客户端不能解密；参数编码加密仅需公钥。`provisionRunner()` 的部署引用仍由持有模型方密钥 manifest 的会话组装。生产私钥只保留在模型方。

独立 prefix 仅含 `model.onnx`、必要外部权重、`prefix.json` 和产物 manifest，不含 suffix、完整原模型、样本或私钥。导出先修改图元数据，再将所需原权重和新增常量一次打包，以 1 MiB 分块落盘，避免两次复制权重。`ratio='0'` 没有 prefix，`exportPrefix()` 会明确报错。所有 WASM API 和交接 schema 通用，不含 Retina 专用接口名称。

`runPrefix()` 默认 `sessionMode:'auto'`：标准 ONNX 的 prefix 权重不超过 64 MiB、形状已知、单张量不超过 32 MiB 且推导的中间张量总量不超过 2 GiB 时，一次读取这份独立 prefix 的权重并在整个批次复用一个 ORT 会话；不满足条件时保留逐节点、按 offset/length 读取权重的路径。可设置 `sessionMode:'nodes'` 强制原有按需路径。上述预算是准入检查，并非 ORT RSS 上限。

复用会话默认 `executionProvider:'auto'`，优先 WebGPU，支持独显或核显；没有适配器、初始化失败或执行失败时回退 WASM CPU，执行失败会在 CPU 重试当前样本。`executionProvider:'wasm'` 可固定 CPU；`'webgpu'` 也保留自动回退。float64 和逐节点路径使用 CPU。WebGPU 的算子仍可由 WASM provider 执行，不能将所选后端理解为全部算子都在 GPU。产物 `prefixExecution` 记录实际后端、回退原因、适配器、会话创建次数和计时。

产物 `prefixTimings` 记录环境初始化、工作区挂载、prefix 导入、输入预检、Python 批次、会话释放和最终导出的耗时。初始化细分为 Pyodide、Python 依赖、源码和模块导入；`python` 细分当前样本的输入复制、加载、ORT 文件桥接、输出生成和落盘。`inputDetails.binaryLoadMs` 为二进制读取及声明哈希核对，`csvParseMs` 为旧 CSV 解析，`arrayCheckMs` 为数组检查，`inputHashMs` 为另外生成输入绑定哈希（prefix 为零）。`ortModelReadMs`、`ortSessionOpenMs` 等是桥接内的细项。父项包含子项，不能将所有字段直接相加。`workerBeforeCommitMs` 截止最终产物 manifest 写入之前，API 墙钟还包含 Worker 启动、manifest 提交和结束清理。

输入张量每次只导入当前样本；完成的 crossing 张量和样本 manifest 立即按块写入最终 OPFS 目录，再删除工作区文件并归还槽位，批次 manifest 最后提交。`runtimeMetrics.workspacePeakFiles` 记录槽位峰值。批次记录、哈希索引和输入 manifest 仍随样本数增长，批量没有固定十样本限制，但受已有 manifest 大小、磁盘和元数据内存预算约束。

native Runner 可用 `--go-memory-limit-mib 16384` 设置 Go GC 软目标，也可在进程启动前设置 `GOMEMLIMIT`；不指定 CLI 时继承 Go 的默认值或环境配置。此目标只约束 Go 管理的内存，不是进程 RSS、C++ 内存或显存上限，不会在每个样本后强制 GC。日志及结果 `batch_manifest.json` 的 `go_memory_before/after` 记录 HeapAlloc、HeapInuse、HeapReleased、GC 次数和软目标，供批次内存分析。

### 处理脚本上传及网页集成

`delivery/batch-workflow.mjs` 的通用 `runParameterBatchWorkflow()` 是可复用接线示例，参数包含模型/原始数据目录、预处理/后处理 URL、密钥目录和 `runNative` 回调。生产项目用回调传输输入密文、调用 native GPU 服务并取回结果 ZIP。`delivery/service/workflow.mjs` 使用授权目录有界落盘，调用现有任务 API，并等待结果 API 的 `download_url` 就绪；旧回放夹具仅保留为历史诊断入口。

```js
import {uploadProcessingScripts} from '/runtime/index.js';
await uploadProcessingScripts({directory: staticProcessingDirectory,
  preprocessFile, postprocessFile});
// staticProcessingDirectory 是操作方授权的静态资源目录。
// 站点提供该目录后，将对应 URL 传给 runParameterBatchWorkflow。
```

该上传接口保存 `preprocess.js`、`postprocess.js` 和 `processing-manifest.json`，不自动执行脚本。它们是可信操作方提供的可执行代码，应经项目审核后同源部署；不把任意访客上传内容自动作为站点代码执行。远程部署的上传鉴权和发布由项目现有后端负责。Retina 的独立示例脚本位于 `dist/tasks/retina/raw-preprocess.js`、`raw-postprocess.js`，上传后文件名为 `preprocess.js`、`postprocess.js`，没有外部 CDN 依赖。

## 支持范围与验收

已通过 cifar10、retina、BERT、YOLOv5、ViT、ImageNet 六任务在 `ratio='0.9'` 下的输入/参数两模式，共十二单元验收。全部输出最大绝对误差严格小于 `0.1`，连续客户端 RSS 峰值小于 4 GiB。本轮整流程峰值约 2.17 GiB；BERT split 约 1.24 GiB，较上一版下降约 66%。阶段重建会增加初始化耗时，小模型的处理时间可能变长。`ratio=0` 的完整原图参数加密使用磁盘分块低层编译、共享评估密钥和按需公开 mask；各阶段 WASM 内存需单独测量，ratio=0.9 的结果不能替代完整原图验收。

六任务 `ratio='0'` 的完整原图参数加密链路也已通过单样本全部输出验收，max_abs 均小于 `0.1`。high/low 编译与 provision WASM 峰值均不超过 `2.5 GiB`；最大 BERT high-level 线性内存约 `1.77 GiB`、renderer RSS 约 `2.434 GiB`。详细本机证据位于 `/tmp/latti-ratio0/acceptance-report.md` 与 `completion-audit.json`。

CNN 使用 multiplexed 布局，支持已适配的 dense、Conv2D（含 depthwise 和验收模型的大尺寸首层）与多项式参数；BERT/ViT 使用 FeatureMat、`par_block_col_major` PCM 和各自配置。当前不支持 1D 参数布局，其他模型需符合现有编译器算子与结构限制。

资源预检上限：256 节点；initializer 合计 384 MiB、单个 32 MiB；源文件合计 512 MiB；单输入 `2^22` 元素；单 ORT tensor 32 MiB；普通产物单文件 512 MiB、合计 2 GiB（磁盘流式处理的图 JSON 与参数 H5 不计入此限额）；参数索引 16384 个密文。模型权重流式外置到 OPFS，执行节点时只读所需权重；子图提取只处理结构与权重引用。原图、提取及 prefix/suffix 验证之间持久化结果并重建 Worker，阶段指标写入产物 manifest。模型临时文件落 OPFS，操作结束清理临时池；已提交产物由调用方管理。默认模型操作超时 30 分钟。

## 开发与交付校验

默认验收 **Retina 十样本 / split=0.9 / 输入与参数均公钥加密**，真实 FHE 由交付的 v2.1 容器运行，其余阶段调用包内浏览器 WASM 接口。原始图像开始，生成一次新密钥，比较完整 ONNX 的全部 20 个输出，最大绝对误差须 `<0.1`。

最小组合交付包只含一份 `wasm/WASM-0.2.0.zip`、`image/fhe-service-v2.1.tar.gz`、`examples/retina/model-owner/` 中的模型/配置/可信脚本与 `examples/retina/data-provider/dataset/` 中的十样本图像/掩码/XLSX/标签，以及配置、网页、启动脚本、许可证和哈希清单。不含 prepared、预生成密钥、加密参数或结果密文。预/后处理脚本只放示例目录，不嵌入通用 WASM ZIP；示例页面与专用接线位于 `examples/retina/`，通用批次接线位于 `web/batch-workflow.mjs`。

解压后执行 `bash start.sh`，打开 `http://localhost:8000/`，选择交付根目录和脚本提示的服务数据目录，再开始验收。公开评估上下文仅部署一次到 `keys/<profileId>/<keyIdentity>/`；任务只引用该目录。私钥保留浏览器 OPFS。浏览器按授权目录流式落盘，或由现有 TAA 传输；FHE HTTP 任务、进度、取消和结果 API 不变，不新增上传接口。接收方需 Docker、NVIDIA 驱动/Container Toolkit 和 Chromium，无需宿主 Python/Node/CUDA。

开发构建与回归：

```sh
npm ci
npm run build
npm test
```

FHE 镜像沿用 latti-client 的 `stage-runtime-v2.1.py --service-only` → `server/Dockerfile` → `build-node-image.sh` → `docker save` 流程。镜像构建完成后，从本目录打组合包：

```sh
python3 package_service_delivery.py --image /tmp/latti-server-node-v2.1.tar.gz \
  --image-tag latti/latti-server-node:v2.1-构建标识 \
  --client-repo /home/linghm/latti-client \
  --output /home/linghm/latti-ai-fix/taa-delivery --name retina-wasm-fhe-v2.1-构建标识
```

自动化验收 `npm run test:delivery` 使用真实目录选择器，需要桌面会话及测试环境提供的授权操作助手；业务文件由浏览器句柄写入，助手只操作选择器。设置 `LATTI_SERVICE_PACKAGE`、`LATTI_SERVICE_DATA`、`LATTI_SERVICE_EVIDENCE`、`LATTI_DIRECTORY_PICKER_HELPER`，并按测试入口启动端口对应的容器。交付用户直接操作网页，不需要该开发助手。`test:retina-delivery` 同义；旧固定密文回放仅使用 `test:delivery-replay`，不能代替真实端到端验收。

真实 native GPU 完整验收默认同样是上述十样本夹具（批量接口不限制为十个样本），临时产物放 `/tmp`。开发 oracle 需 NumPy、ONNX/ORT、Pillow、scikit-learn 及 `xlrd==1.2.0`（资源参考脚本读取 XLSX），这些只供独立数值校验，不属于网页运行依赖：

```sh
LATTI_BATCH_ROOT=/tmp/retina-batch-acceptance \
CHROME_PATH=/path/to/chromium npm run test:model-workflow
```

共享部署的开发回归还可运行 `CHROME_PATH=/path/to/chromium node tests/provision-integrity.mjs`，检查多个任务引用同一部署且 provision 不访问评估文件。完整验收生成产物后，运行：

```sh
python3 tests/shared-evaluation-native.py \
  --acceptance /tmp/retina-batch-acceptance \
  --runner /仓库路径/build/tools/evaluate_browser_task \
  --report /tmp/shared-evaluation-rejections.json
```

该回归使用真实 native 入口验证缺失、截断、同长度损坏和身份/profile/哈希绑定错误在推理前被拒绝。

参数加密代码单独变更时，可复用已通过的编译任务、密钥和输入密文做刷新验收：

```sh
LATTI_PARAMETER_SOURCE=/tmp/已通过的完整验收目录 \
LATTI_PARAMETER_ROOT=/tmp/parameter-refresh \
CHROME_PATH=/path/to/chromium node tests/parameter-refresh.mjs
```

该入口实际重新生成参数包并执行 native GPU、WASM 批量解密与完整 ONNX/sklearn 比较；复用预处理/prefix/编译/输入密文，不生成新密钥，也不回放旧结果密文。当前刷新后处理/oracle 使用 Retina 十样本夹具，WASM 生产 API 保持通用。 可设置 `LATTI_PARAMETER_WORKERS=1|2|4|8` 测试不同参数 Worker 数；`provision-parameters` 与 `export-runner` 单独采样，导出等待不计入 provision 的峰值内存。对比峰值时每组使用新的浏览器进程，保持相同任务、密钥、1MiB/OPFS及无slot自校验配置。

`test:batch` 为 `test:model-workflow` 同义入口。历史六模型单样本诊断保留在 `test:legacy-model-workflow -- --models bert,vit,retina,imagenet,yolov5,cifar10 --modes input,parameter`；它不替代原图批量验收。

运行时使用 Pyodide 0.27.7、ORT Web 1.23.2、Lattigo v6，资源/hash 见 `model-resources.lock.json` 和 `dist/manifest.json`。验收报告另存 `latti-ai-reports/`，工作区仅保留实现、规范及测试代码。详细规则见 `docs/spec/wasm_onnx_split_compile_design.md`。

## 通用批量预处理和后处理

两类脚本都可通过 `runProcessingBatch()` 执行。任务脚本负责图像/文本处理、张量布局和指标算法；公共执行层负责计时、读写、批次初始化、有界 Worker 调度、取消和清理。接口和 Worker 名称不绑定模型。

```js
import {runProcessingBatch} from './dist/index.js';
const controller = new AbortController();
const prepared = await runProcessingBatch({
  moduleURL: new URL('./dist/tasks/retina/raw-preprocess.js', location.href).href,
  options: {inputDirectory: rawDirectory},
  outputDirectory: preparedParent,
  workers: 4, signal: controller.signal, onProgress: console.log,
});
// prepared.directory 才是本批产物目录；inputs.json 中的路径相对此目录。
const statistics = await runProcessingBatch({
  moduleURL: new URL('./dist/tasks/retina/raw-postprocess.js', location.href).href,
  options: {inputDirectory: decrypted.directory, labelFile},
  outputDirectory: reportsParent,
  workers: 4, signal: controller.signal,
});
// controller.abort() 取消当前预处理或后处理批次。
```

支持 `workers:1|2|4`，默认 4。`delivery/batch-workflow.mjs` 对声明新生命周期的上传脚本自动使用执行层，分别接受 `preprocessWorkers`、`postprocessWorkers`（均默认 4）和仅作用于这两阶段的 `processingSignal`；阶段细分通过 `preprocess-timings`、`postprocess-timings` artifact 返回。未声明生命周期的旧脚本继续走原 `preprocess_batch()` / `postprocess_batch()`，不会自动获得并行和取消能力。

可信任务模块导出 `processing` 对象，完整类型见 `ProcessingModule`：

1. `prepareBatch(options, io)` 在页面每批执行一次，校验样本集合，返回 `{jobs, context, state}`。DOM/XLSX、标签和 manifest 索引在这里准备；`state` 只留在协调端，`context` 应保持小且可结构化克隆。
2. `initialize(context, io)` 可选，每个 Worker 每批只执行一次，复用该 Worker 内的模型/session/缓存。所有 Worker 使用相同 `context` 初始化，逐样本只传文件句柄和所需描述，不克隆整批数据或全量标签表。
3. `processSample(job, context, io)` 处理一个样本，通过 `io.write()` 落盘，仅返回小型描述/统计值。`io.file/read/compute/hash/write` 提供公共读写及分类计时；长异步循环应调用 `io.check()`。Worker 无 DOM；需要 DOM 的准备工作放在 `prepareBatch`。
4. `dispose(context, io)` 可选，在成功、错误和取消时释放 Worker 的 session 等资源。初始化中途失败时，由初始化函数释放其尚未返回的资源。
5. `finishBatch(samples, state, io)` 在 Worker 资源释放后按输入顺序汇总一次，成功后才返回最终产物。Retina 汇总 AUC/混淆矩阵；CIFAR10 汇总分类结果。

每批创建独立 `processing-<uuid>/` 子目录，避免覆盖已有文件，也不使用加解密的临时任务目录。写入最多 1 MiB 一块，Worker 内 OPFS 使用同步访问句柄，普通用户目录回退异步 writer；每个文件关闭/flush 后继续。不同 Worker 写不同文件；主线程最终写 manifest/报告。取消或错误时停止派发、请求释放资源、终止 Worker、删除整批未完成目录；清理失败会附在原始错误上。单请求 120 秒超时，停止清理最多等待 5 秒，超时后强制终止 Worker。同步 CPU 运算不能立即收到取消消息，取消在它让出执行权后生效。

`timings` 区分 `prepareMs`、`initializationMs`（含 Worker 启动/导入）、`samplesMs`、`cleanupMs`、`finalizeMs` 和完整 `totalMs`。`work`/`lanes`/`coordinator` 的 `readMs/computeMs/hashMs/writeMs/closeMs` 是累计本地工作时间；多 Worker 可重叠，不能当作墙钟相加。`readBytes` 统计经 `io.read()` 显式读入的字节；`createImageBitmap(File)` 的浏览器内部解码读取包含在图像计算时间内。创建/查找文件、调度和 IPC 等未独立归类开销保留在阶段墙钟中。

图像、张量和解码缓冲同时在途数量受 Worker 数限制，输出先落盘再返回小型结果；样本列表、manifest、标签及最终统计仍随样本数增长。Retina 精确 AUC 需要 O(N) 分数和排序，不能宣称整批常量内存。任务脚本不要把整图/大张量作为返回结果，也不要在 `context` 中保留所有样本。预处理和后处理默认均为 4 Worker；小图、轻量后处理或内存受限场景可按任务显式降至 1 或 2。

`CHROME_PATH=/path/to/chromium node tests/processing-browser.mjs` 检查有界并发、初始化复用、取消/错误清理及重试；`node tests/processing-tasks.mjs` 对 Retina/CIFAR10 的预处理、后处理分别实测 1/2/4 Worker。后者的外部原始数据、已验收张量/解密结果路径可通过脚本中 `LATTI_*` 环境变量指定，产物默认 `/tmp/latti-general-processing-20261201/`。内存为 Chromium 进程 RSS/JS 堆采样，短阶段可能漏掉瞬时峰值；它不等于 WASM 线性内存或池内显存。
