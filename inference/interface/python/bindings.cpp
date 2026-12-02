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

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "interface/inference_client.h"
#include "interface/inference_server.h"
#include "interface/inference_runner.h"

namespace py = pybind11;

// ── py::bytes ↔ Bytes (vector<uint8_t>) conversion ──────────────────────────
// pybind11's stl.h type caster does NOT auto-convert Python bytes ↔ vector<uint8_t>.
// We must handle this explicitly.

// Bytes → py::bytes (zero-copy view, Python manages the bytes object)
static py::bytes to_pybytes(const Bytes& b) {
    return py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
}

// py::bytes → Bytes (requires copy)
static Bytes from_pybytes(const py::bytes& b) {
    const char* ptr = PyBytes_AS_STRING(b.ptr());
    Py_ssize_t len = PyBytes_GET_SIZE(b.ptr());
    return Bytes(reinterpret_cast<const uint8_t*>(ptr), reinterpret_cast<const uint8_t*>(ptr) + len);
}

// map<string, Bytes> → dict[str, bytes]
static py::dict to_pybytes_dict(const std::map<std::string, Bytes>& m) {
    py::dict d;
    for (auto& [k, v] : m) {
        d[py::cast(k)] = to_pybytes(v);
    }
    return d;
}

// dict[str, bytes] → map<string, Bytes>
static std::map<std::string, Bytes> from_pybytes_dict(const py::dict& d) {
    std::map<std::string, Bytes> m;
    for (auto& [key, val] : d) {
        m[key.cast<std::string>()] = from_pybytes(val.cast<py::bytes>());
    }
    return m;
}

static void call_progress(const py::object& callback, int completed, int total) {
    py::gil_scoped_acquire acquire;
    try {
        callback(completed, total);
    } catch (const py::error_already_set& error) {
        // The scheduler may retain exception_ptr in thread-local state. Keeping
        // a Python exception there deadlocks its GIL-acquiring deleter after
        // Py_Finalize. Destroy it here while Python and the GIL are still live.
        throw std::runtime_error(error.what());
    }
}

PYBIND11_MODULE(latti_inference, m) {
    m.doc() = "Python bindings for latti-ai FHE inference engine";

    py::class_<DecryptedOutput>(m, "DecryptedOutput")
        .def_readonly("output", &DecryptedOutput::output)
        .def_readonly("num_outputs", &DecryptedOutput::num_outputs);

    py::class_<InferenceClient>(m, "InferenceClient")
        .def(py::init([](const std::string& client_dir) {
                 py::gil_scoped_release release;
                 return InferenceClient(client_dir);
             }),
             py::arg("client_dir"))
        .def("setup", &InferenceClient::setup, py::call_guard<py::gil_scoped_release>())
        .def(
            "load_full_context",
            [](InferenceClient& self, const py::bytes& full) {
                auto data = from_pybytes(full);
                py::gil_scoped_release release;
                self.load_full_context(data);
            },
            py::arg("full_context"))
        .def("release", &InferenceClient::release, py::call_guard<py::gil_scoped_release>())
        .def("export_eval_context_to_file", &InferenceClient::export_eval_context_to_file, py::arg("path"),
             py::call_guard<py::gil_scoped_release>())
        .def("export_eval_context",
             [](const InferenceClient& self) {
                 Bytes data;
                 {
                     py::gil_scoped_release release;
                     data = self.export_eval_context();
                 }
                 return to_pybytes(data);
             })
        .def(
            "encrypt",
            [](const InferenceClient& self, const std::map<std::string, std::string>& input_csvs) {
                std::map<std::string, Bytes> result;
                {
                    py::gil_scoped_release release;
                    result = self.encrypt(input_csvs);
                }
                return to_pybytes_dict(result);
            },
            py::arg("input_csvs"))
        .def(
            "decrypt",
            [](InferenceClient& self, const py::dict& encrypted_outputs) {
                auto outputs = from_pybytes_dict(encrypted_outputs);
                std::map<std::string, DecryptedOutput> result;
                {
                    py::gil_scoped_release release;
                    result = self.decrypt(outputs);
                }
                return result;
            },
            py::arg("encrypted_outputs"));

    py::class_<InferenceServer>(m, "InferenceServer")
        .def(py::init([](const std::string& server_dir, bool use_gpu, int gpu_device) {
                 py::gil_scoped_release release;
                 return std::make_unique<InferenceServer>(server_dir, use_gpu, gpu_device);
             }),
             py::arg("server_dir"), py::arg("use_gpu") = false, py::arg("gpu_device") = 0)
        .def("import_eval_context_file", &InferenceServer::import_eval_context_file, py::arg("path"),
             py::call_guard<py::gil_scoped_release>())
        .def(
            "import_eval_context",
            [](InferenceServer& self, const py::bytes& eval_ctx) {
                auto data = from_pybytes(eval_ctx);
                py::gil_scoped_release release;
                self.import_eval_context(data);
            },
            py::arg("eval_context"))
        .def("load_model", &InferenceServer::load_model, py::call_guard<py::gil_scoped_release>())
        .def("release_device", &InferenceServer::release_device, py::call_guard<py::gil_scoped_release>())
        .def(
            "evaluate",
            [](InferenceServer& self, const py::dict& encrypted_inputs, py::object progress_callback) {
                auto inputs = from_pybytes_dict(encrypted_inputs);
                lattisense::ProgressCallback cpp_cb = nullptr;
                if (!progress_callback.is_none()) {
                    auto cb_ref = std::make_shared<py::object>(progress_callback);
                    cpp_cb = [cb_ref](int completed, int total) { call_progress(*cb_ref, completed, total); };
                }
                std::map<std::string, Bytes> result;
                {
                    py::gil_scoped_release release;
                    result = self.evaluate(inputs, cpp_cb);
                }
                return to_pybytes_dict(result);
            },
            py::arg("encrypted_inputs"), py::arg("progress_callback") = py::none())
        .def("evaluate_plaintext", &InferenceServer::evaluate_plaintext, py::arg("input_csvs"),
             py::call_guard<py::gil_scoped_release>());
    m.def("runtime_memory_stats", []() {
        LattiGoMemoryStats stats{};
        GetGoMemoryStats(&stats);
        py::dict out;
        out["heap_alloc"] = stats.heap_alloc;
        out["heap_inuse"] = stats.heap_inuse;
        out["heap_released"] = stats.heap_released;
        out["num_gc"] = stats.num_gc;
        out["memory_limit"] = stats.memory_limit;
        return out;
    });
    py::class_<InferenceRunner>(m, "InferenceRunner")
        .def(py::init<const std::string&, bool, int, const std::string&>(), py::arg("runner_dir"),
             py::arg("use_gpu") = false, py::arg("gpu_device") = 0, py::arg("evaluation_directory") = "")
        .def("load", &InferenceRunner::load, py::call_guard<py::gil_scoped_release>())
        .def("release_device", &InferenceRunner::release_device, py::call_guard<py::gil_scoped_release>())
        .def(
            "evaluate_inputs",
            [](InferenceRunner& self, const std::map<std::string, std::string>& inputs, py::object callback) {
                lattisense::ProgressCallback progress = nullptr;
                if (!callback.is_none()) {
                    auto ref = std::make_shared<py::object>(callback);
                    progress = [ref](int completed, int total) { call_progress(*ref, completed, total); };
                }
                std::map<std::string, Bytes> output;
                {
                    py::gil_scoped_release release;
                    output = self.evaluate_inputs(inputs, progress);
                }
                return to_pybytes_dict(output);
            },
            py::arg("input_files"), py::arg("progress_callback") = py::none())
        .def(
            "evaluate_plaintext_input",
            [](InferenceRunner& self, const std::map<std::string, std::string>& inputs, py::object callback) {
                lattisense::ProgressCallback progress = nullptr;
                if (!callback.is_none()) {
                    auto ref = std::make_shared<py::object>(callback);
                    progress = [ref](int completed, int total) { call_progress(*ref, completed, total); };
                }
                std::map<std::string, Bytes> output;
                {
                    py::gil_scoped_release release;
                    output = self.evaluate_plaintext_input(inputs, progress);
                }
                return to_pybytes_dict(output);
            },
            py::arg("input_csvs"), py::arg("progress_callback") = py::none());
}
