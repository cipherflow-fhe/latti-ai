export interface Progress {
  requestId: number;
  jobId: string;
  phase: string;
  bytes: string;
  elapsedMs: number;
  wasmBytes: number;
  heapBytes: number;
  chunkBytes: number;
  inFlightChunks: number;
  entry?: string;
  completedEntries?: number;
  final: boolean;
  inputPool?: {worker: number; wasmBytes: number};
  decryptPool?: {worker: number; wasmBytes: number};
}
export interface ArtifactRef {
  artifactId: string;
  role: 'public-encryption' | 'public-eval' | 'private-full' | 'ciphertext' | 'plaintext';
  file: FileSystemFileHandle;
  bytes: string;
  profileId: string;
  manifest?: FileSystemFileHandle;
  sha256?: string;
  tensor?: RawTensor;
}
export interface RawTensor {
  file?: string;
  format: 'raw';
  dtype: 'float32' | 'float64';
  shape: number[];
  axes: string[];
  order: 'C';
  byte_order: 'little';
  bytes: number | string;
  sha256?: string;
}
export interface BatchResult {
  directory: FileSystemDirectoryHandle;
  manifest: FileSystemFileHandle;
  count: string;
  archive?: ArtifactRef;
  timings: {
    totalMs: number;
    inputWorkers?: number;
    decryptWorkers?: number;
    publicContextExportMs?: number;
    encryptionZipPipelineMs?: number;
    decryptionPipelineMs?: number;
    binding?: {runManifestsRead: number; sampleManifestsRead: number; runIndexMs: number; sampleManifestMs: number; crossingHashMs: number; sourceBindingMs: number; totalMs: number};
    pool?: {workers: number; initializationMs: number; peakOutstanding: number; completed: number[]; workerBusyMs: number[]; workerWasmPeakBytes: number[]};
    completedEntries: number;
    transforms: {
      bindingMs?: number;
      csvStageMs?: number;
      binaryPrepareMs?: number;
      ciphertextStageMs?: number;
      cryptoMs?: number;
      numericToCSVMs?: number;
      plaintextHashMs?: number;
      totalMs?: number;
      cryptoDetail?: {
        hashMs: number;
        inputWaitMs: number;
        outputWaitMs: number;
        io: {inputReadMs: number; writeMs: number; closeMs: number; writeChunks: number; syncFiles: number; asyncFiles: number; yieldMs?: number; yields?: number};
      };
    };
  };
}
export interface KeyProfile {
  /** Exact task-format uint64 JSON, passed to Go without a JS parse/stringify. */
  parameters: string;
  bootstrap: boolean;
}
export type FileSource = FileSystemFileHandle | File;
export interface ArtifactDirectory {
  directory: FileSystemDirectoryHandle;
  manifest: FileSystemFileHandle;
}
export interface ModelSources {
  directory: FileSystemDirectoryHandle;
  modelPath: string;
  inputsManifest: FileSource;
}
export type DeploymentMode = 'client_encrypted_input' | 'server_provisioned_runner';
export interface BrowserModelTools {
  /** Execute the complete original ONNX in the browser, reusing one bounded session. */
  runModel(options: {source: {directory: FileSystemDirectoryHandle; modelPath: string}; inputDirectory: FileSystemDirectoryHandle; inputsManifest: FileSource; outputDirectory?: FileSystemDirectoryHandle}): Promise<ArtifactDirectory>;
  /** Worker lifetimes, not validation steps: default 1; isolated keeps every checkpoint. */
  prepareSplit(options: {source: ModelSources; ratio: string; workerStages?: 1 | 2 | 'isolated'; outputDirectory?: FileSystemDirectoryHandle}): Promise<ArtifactDirectory>;
  /** Export only the independent prefix graph, required weights and public interfaces. */
  exportPrefix(options: {split: ArtifactDirectory; outputDirectory?: FileSystemDirectoryHandle}): Promise<ArtifactDirectory>;
  /** Execute an independent prefix, reading only each node's required weights. */
  runPrefix(options: {prefix: ArtifactDirectory; inputDirectory: FileSystemDirectoryHandle; inputsManifest: FileSource; outputDirectory?: FileSystemDirectoryHandle; executionProvider?: 'auto' | 'webgpu' | 'wasm'; sessionMode?: 'auto' | 'nodes'; outputFormat?: 'bin' | 'csv'}): Promise<ArtifactDirectory>;
  compileHighLevel(options: ({source: ModelSources; split?: never} | {split: ArtifactDirectory; source?: never}) & {
    deploymentMode: DeploymentMode; compileConfig?: FileSource; outputDirectory?: FileSystemDirectoryHandle;
    /** Record Python allocation peaks per high-level compilation step. */
    profileMemory?: boolean;
  }): Promise<ArtifactDirectory>;
  generateLowLevel(options: {task: ArtifactDirectory; outputDirectory?: FileSystemDirectoryHandle}): Promise<ArtifactDirectory>;
  cancel(requestId?: number): Promise<{accepted: boolean}>;
  close(): Promise<void>;
}
export function openBrowserModelTools(options?: {
  onProgress?: (progress: Progress) => void;
  timeoutMs?: number;
}): Promise<BrowserModelTools>;
export interface EncryptOptions {
  inputName: string;
  inputFile: FileSource;
  inputTensor?: RawTensor;
  outputDirectory?: FileSystemDirectoryHandle;
  /** Bind a crossing tensor or legacy CSV to a runPrefix result for an existing split task. */
  run?: ArtifactDirectory;
  caseId?: string;
}
export interface DecryptOptions {
  outputName: string;
  ciphertextFile: FileSource;
  outputDirectory?: FileSystemDirectoryHandle;
  /** Raw float64 tensor by default; CSV remains an explicit interchange option. */
  outputFormat?: 'bin' | 'csv';
}
export interface StreamingOptions {
  /** Default 1 MiB; 64 KiB is retained for performance comparisons. */
  chunkBytes?: 65536 | 1048576;
  /** Use OPFS sync handles where available, with an async fallback for selected directories. */
  ioMode?: 'auto' | 'async';
}
export interface StreamTimings {
  hashMs?: number;
  inputWaitMs?: number;
  outputWaitMs?: number;
  vectorDecodeMs?: number;
  encodeMs?: number;
  encryptMs?: number;
  ciphertextSerializationMs?: number;
  containerSerializationMs?: number;
  keyPairMs?: number;
  evaluationGenerationSerializationMs?: number;
  fullSerializationMs?: number;
  io: {inputReadMs: number; writeMs: number; closeMs: number; writeChunks: number; syncFiles: number; asyncFiles: number};
}
export interface SetupPhaseTimings {
  initializationMs: number;
  completed: number[];
  crypto: Record<string, number>;
}
export interface SetupStreamTimings extends StreamTimings {
  /** Hash/input wait/output wait/active partition the corresponding phase wall time. */
  evaluationWallMs: number;
  evaluationHashMs: number;
  evaluationInputWaitMs: number;
  evaluationOutputWaitMs: number;
  evaluationActiveMs: number;
  fullWallMs: number;
  fullHashMs: number;
  fullInputWaitMs: number;
  fullOutputWaitMs: number;
  fullActiveMs: number;
  residualPoolInitializationMs?: number;
  residualParallelCopyHashMs?: number;
  bootstrapPoolInitializationMs?: number;
  bootstrapParallelCopyHashMs?: number;
  residualRelinearizationGenerationMs?: number;
  residualGaloisGenerationMs?: number;
  bootstrapSecretPreparationMs?: number;
  bootstrapRingSwitch0GenerationMs?: number;
  bootstrapRingSwitch1GenerationMs?: number;
  bootstrapRingSwapGenerationMs?: number;
  bootstrapSparseSecretPreparationMs?: number;
  bootstrapDenseToSparseGenerationMs?: number;
  bootstrapSparseToDenseGenerationMs?: number;
  bootstrapRelinearizationGenerationMs?: number;
  bootstrapRelinearizationCopyHashMs?: number;
  pool?: SetupPhaseTimings & {workers: number; peakKeys: number; peakChunkBytes: number; phases: Partial<Record<'residual' | 'bootstrap', SetupPhaseTimings & {wallMs: number; lanes: Record<string, number>[]}>>};
}
export interface BrowserClient {
  setup(options?: StreamingOptions & {/** Residual/bootstrap evaluation-key generators; default 4. */ setupWorkers?: 1 | 2 | 4}): Promise<{evalContext: ArtifactRef; fullContext: ArtifactRef; evaluationContext: ArtifactDirectory; manifest: FileSystemFileHandle; profileId: string; keyIdentity: string; timings: {preparationMs: number; generationWriteHashMs: number; finalizationMs: number; totalMs: number; setupWorkers: number; chunkBytes: number; ioMode: string; detail: SetupStreamTimings}}>;
  /** Restore SK/PK only by default; verify evaluation material on explicit request; native Runner verifies its deployed context at load. */
  restore(options?: {evaluationContext?: 'defer' | 'verify'}): Promise<{
    profileId: string; keyIdentity: string; evaluationContextValidation: 'deferred' | 'verified';
    timings: {manifestMs: number; fullContextHashMs: number; restoreKeysMs: number; keyIdentityMs: number; evaluationContextValidationMs: number; totalMs: number};
  }>;
  validateEvaluationContext(): Promise<{keyIdentity: string; bytes: string; sha256: string; durationMs: number}>;
  exportPublicContext(options?: {outputDirectory?: FileSystemDirectoryHandle}): Promise<ArtifactRef>;
  importPublicContext(options: {inputFile: FileSource}): Promise<{profileId: string; keyIdentity: string}>;
  bindTask(clientDirectory: FileSystemDirectoryHandle): Promise<{profileId: string}>;
  encrypt(options: EncryptOptions): Promise<ArtifactRef>;
  decrypt(options: DecryptOptions): Promise<ArtifactRef>;
  decryptOutputs(options: {task: ArtifactDirectory; outputFile: FileSource; run?: ArtifactDirectory; outputDirectory?: FileSystemDirectoryHandle}): Promise<ArtifactDirectory>;
  provisionRunner(options: StreamingOptions & {task: ArtifactDirectory; parameterDirectory: FileSystemDirectoryHandle; outputDirectory?: FileSystemDirectoryHandle; /** Defaults to 4. */ parameterWorkers?: 1 | 2 | 4 | 8}): Promise<ArtifactDirectory & {
    evaluationContext: {schema: 'latti-ai.evaluation-context.v1'; state: 'committed'; profileId: string; keyIdentity: string; file: 'eval_context.bin'; bytes: string; sha256: string};
    timings: {evaluationContextReferenceMs: number; evaluationContextCopyValidationMs: number; parameterEncryptionWriteHashMs: number; modelPreparationMs: number; totalMs: number;
      detail: StreamTimings & {materializationMs: number; parameterWorkers: number; chunkBytes: number; ioMode: string;
        pool?: {workers: number; initializationMs: number; materializationMs: number; workerBusyMs: number[]; completed: number[]; crypto: Record<string, number>; peakOutstanding: number}}};
  }>;
  encryptBatch(options: {inputName: string; inputDirectory: FileSystemDirectoryHandle; outputDirectory?: FileSystemDirectoryHandle}): Promise<BatchResult>;
  encryptBatch(options: {mode: 'server'; inputDirectories?: Record<string, FileSystemDirectoryHandle>; run?: ArtifactDirectory; outputDirectory?: FileSystemDirectoryHandle; forceZip64?: boolean; /** Independent public-key Workers; defaults to 4. */ inputWorkers?: 1 | 2 | 4}): Promise<BatchResult>;
  decryptBatch(options: {outputName: string; inputDirectory: FileSystemDirectoryHandle; outputDirectory?: FileSystemDirectoryHandle; outputFormat?: 'bin' | 'csv'; /** Model-side private-key Workers; defaults to 4. */ decryptWorkers?: 1 | 2 | 4}): Promise<BatchResult>;
  decryptBatch(options: {mode: 'server'; outputName: string; inputFile: FileSource; inputBatch: BatchResult; outputDirectory?: FileSystemDirectoryHandle; outputFormat?: 'bin' | 'csv'; /** Model-side private-key Workers; defaults to 4. */ decryptWorkers?: 1 | 2 | 4}): Promise<BatchResult>;
  /** Omit requestId to cancel the currently active operation. */
  cancel(requestId?: number): Promise<{accepted: boolean}>;
  close(): Promise<void>;
}
export function openBrowserClient(options: {
  clientDirectory?: FileSystemDirectoryHandle;
  /** Keys are stored in a profile-ID subdirectory of this directory. */
  keyDirectory?: FileSystemDirectoryHandle;
  /** Defaults to the bundled CI PN15 profile when no task is supplied. */
  profile?: KeyProfile;
  onProgress?: (progress: Progress) => void;
  onArtifact?: (artifact: ArtifactRef) => void;
}): Promise<BrowserClient>;
export function uploadProcessingScripts(options: {
  directory: FileSystemDirectoryHandle;
  preprocessFile: FileSource;
  postprocessFile: FileSource;
}): Promise<ArtifactDirectory>;
export function exportTensorCSV(options: {inputFile: FileSource; tensor: RawTensor; outputFile: FileSystemFileHandle; check?: () => void}): Promise<void>;

/** Local accumulated work across lanes; these fields are not batch wall times. */
export interface ProcessingWork {
  readMs: number; computeMs: number; hashMs: number; writeMs: number; closeMs: number;
  readBytes: number; writeBytes: number; filesWritten: number; syncFiles: number;
}
export interface ProcessingIO {
  readonly directory: FileSystemDirectoryHandle;
  readonly lane: number;
  readonly metrics: ProcessingWork;
  check(): void;
  file(source: FileSource): Promise<File>;
  read(source: FileSource, format?: 'bytes'): Promise<ArrayBuffer>;
  read(source: FileSource, format: 'text'): Promise<string>;
  compute<T>(action: () => T | Promise<T>): Promise<T>;
  hash(bytes: BufferSource): Promise<string>;
  /** Safe relative path; writes at most 1 MiB per chunk, OPFS sync in Workers. */
  write(path: string, data: string | Uint8Array): Promise<FileSystemFileHandle>;
}
export interface ProcessingModule<Job, Context, State, Sample, Result> {
  processing: {
    prepareBatch(options: Record<string, unknown>, io: ProcessingIO): Promise<{jobs: Job[]; context: Context; state: State}>;
    initialize?(context: Context, io: ProcessingIO): Context | Promise<Context>;
    /** Return small descriptors/statistics; write large tensors through io. */
    processSample(job: Job, context: Context, io: ProcessingIO): Sample | Promise<Sample>;
    finishBatch(samples: Sample[], state: State, io: ProcessingIO): Result | Promise<Result>;
    /** Release per-lane runtime resources, including after cancellation. */
    dispose?(context: Context, io: ProcessingIO): void | Promise<void>;
  };
}
export interface ProcessingTimings {
  workers: 1 | 2 | 4; prepareMs: number; initializationMs: number; samplesMs: number;
  finalizeMs: number; cleanupMs: number; totalMs: number; peakOutstanding: number; completed: number;
  coordinator: ProcessingWork; lanes: ProcessingWork[]; work: ProcessingWork;
}
/** Trusted module; requires the generic lifecycle above. Each batch owns a new output subdirectory. */
export function runProcessingBatch<Result = Record<string, unknown>>(options: {
  moduleURL: string; options?: Record<string, unknown>; outputDirectory: FileSystemDirectoryHandle;
  /** Defaults to 4; may be reduced to 1 or 2 for individual tasks. */
  workers?: 1 | 2 | 4; signal?: AbortSignal;
  onProgress?: (event: {type: 'processing'; completed: number; total: number; workers: number}) => void;
}): Promise<Result & {directory: FileSystemDirectoryHandle; timings: ProcessingTimings}>;
