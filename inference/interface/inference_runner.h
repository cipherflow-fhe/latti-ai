/*
 * Copyright (c) 2025-2026 CipherFlow (Shenzhen) Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <string>

#include "data_structs/feature.h"
#include "inference_task/inference_process.h"
#include "interface/encrypted_parameter_store.h"
#include "interface/inference_client.h"
#include "lattisense/cxx_sdk_v2/cxx_fhe_task.h"
#include "util.h"

namespace ls = lattisense;
namespace fhe = fhe_ops_lib;

class InferenceRunner {
public:
    explicit InferenceRunner(const std::string& runner_dir,
                             bool use_gpu = false,
                             int gpu_device = 0,
                             const std::string& evaluation_directory = "");
    ~InferenceRunner();

    InferenceRunner(const InferenceRunner&) = delete;
    InferenceRunner& operator=(const InferenceRunner&) = delete;
    InferenceRunner(InferenceRunner&&) = default;
    InferenceRunner& operator=(InferenceRunner&&) = default;

    void load();
    void release_device();
    std::map<std::string, Bytes> evaluate_inputs(const std::map<std::string, std::string>& input_files,
                                                 ls::ProgressCallback progress_cb = nullptr);
    std::map<std::string, Bytes> evaluate_plaintext_input(const std::map<std::string, std::string>& input_csvs,
                                                          ls::ProgressCallback progress_cb = nullptr);

private:
    std::filesystem::path runner_dir_;
    std::filesystem::path evaluation_directory_;
    bool use_gpu_;
    int gpu_device_;

    json task_config_;
    json task_signature_;
    json nn_layers_;
    std::map<std::string, InputParam> input_params_;
    std::map<std::string, OutputParam> output_params_;
    int n_slots_ = 0;
    std::string pack_style_;
    std::unique_ptr<fhe::CkksContext> eval_context_;
    std::unique_ptr<EncryptedParameterStore> parameter_store_;
    std::shared_ptr<InitInferenceProcess> public_matrix_layers_;

    void read_configuration();
    bool use_periodic_multiplexed_input(const std::string& name, const InputParam& param) const;
    std::vector<fhe::CkksPlaintext>
    encode_plaintext_0d_input(const std::string& name, const std::string& csv_path, const json& sig) const;
    std::vector<fhe::CkksPlaintext>
    encode_plaintext_1d_input(const std::string& name, const std::string& csv_path, const json& sig) const;
    std::vector<fhe::CkksPlaintext>
    encode_plaintext_2d_input(const std::string& name, const std::string& csv_path, const json& sig) const;
};
