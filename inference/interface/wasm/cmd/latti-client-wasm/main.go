//go:build js && wasm

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"syscall/js"

	"github.com/cipherflow-fhe/latti-ai/client-wasm/core"
)

var client *core.Client
var stream *core.OutputStream
var operationID uint64
var runtimeVersion, buildID string

func byteArray(data []byte) js.Value {
	array := js.Global().Get("Uint8Array").New(len(data))
	js.CopyBytesToJS(array, data)
	return array
}

func bytesFrom(value js.Value) []byte {
	data := make([]byte, value.Get("byteLength").Int())
	js.CopyBytesToGo(data, value)
	return data
}

func call(_ js.Value, args []js.Value) (result any) {
	defer func() {
		if recover() != nil {
			result = map[string]any{"error": "WASM client operation failed"}
		}
	}()
	var err error
	var data any
	switch args[0].String() {
	case "init", "init-keys":
		if stream != nil {
			return map[string]any{"error": "operation already active"}
		}
		if args[0].String() == "init-keys" {
			client, err = core.NewKeyClient([]byte(args[1].String()), args[2].Bool())
		} else {
			client, err = core.NewClient([]byte(args[1].String()), []byte(args[2].String()))
		}
	case "bootstrap-secret", "residual-secret":
		if client == nil || stream != nil || args[1].Get("byteLength").Int() > 32*1024*1024 {
			err = errors.New("invalid bootstrap secret request")
		} else {
			raw := bytesFrom(args[1])
			role := "bootstrap"
			if args[0].String() == "residual-secret" {
				role = "residual"
			}
			err = client.InitSetupGenerator(role, raw)
			clear(raw)
		}
	case "parameter-encrypt":
		if client == nil || stream != nil {
			err = errors.New("client unavailable or busy")
		} else {
			var level int
			level, err = strconv.Atoi(args[1].String())
			if err == nil {
				var scale float64
				scale, err = strconv.ParseFloat(args[2].String(), 64)
				if err == nil {
					var raw []byte
					var timings map[string]float64
					raw, timings, err = client.EncryptParameter(bytesFrom(args[3]), level, scale)
					if err == nil {
						m, _ := json.Marshal(timings)
						data = map[string]any{"bytes": byteArray(raw), "timings": js.Global().Get("JSON").Call("parse", string(m))}
					}
				}
			}
		}
	case "profile":
		if client == nil {
			err = errors.New("client not initialized")
		} else {
			var profile map[string]any
			profile, err = client.Profile()
			if err == nil {
				var raw []byte
				raw, err = json.Marshal(profile)
				if err == nil {
					data = js.Global().Get("JSON").Call("parse", string(raw))
				}
			}
		}
	case "info":
		data = map[string]any{"runtimeVersion": runtimeVersion, "protocolVersion": 2, "build": buildID}
	case "key-identity":
		if client == nil {
			err = errors.New("client not initialized")
		} else {
			data, err = client.KeyIdentity()
		}
	case "start":
		if stream != nil {
			return map[string]any{"error": "operation already active"}
		}
		if client == nil {
			return map[string]any{"error": "client not initialized"}
		}
		switch args[1].String() {
		case "export-public":
			stream, err = client.StartExportPublic()
		case "setup", "setup-parallel":
			if args[1].String() == "setup-parallel" {
				stream, err = client.StartSetupParallel()
			} else {
				stream, err = client.StartSetup()
			}
		case "bootstrap-relinearization":
			stream, err = client.StartSetupRelinearization("bootstrap")
		case "bootstrap-galois", "residual-galois":
			var element uint64
			element, err = strconv.ParseUint(args[2].String(), 10, 64)
			if err == nil {
				role := "bootstrap"
				if args[1].String() == "residual-galois" {
					role = "residual"
				}
				stream, err = client.StartSetupGalois(role, element)
			}
		case "provision", "provision-parallel":
			if args[1].String() == "provision-parallel" {
				stream, err = client.StartProvisionParallel([]byte(args[2].String()))
			} else {
				stream, err = client.StartProvision([]byte(args[2].String()))
			}
		case "sha256", "copy":
			var size uint64
			size, err = strconv.ParseUint(args[3].String(), 10, 64)
			if err == nil {
				if args[1].String() == "copy" {
					stream = core.StartCopy(size)
				} else {
					stream = core.StartSHA256(size)
				}
			}
		case "encrypt", "decrypt", "restore", "import-public":
			var size uint64
			size, err = strconv.ParseUint(args[3].String(), 10, 64)
			if err == nil {
				if args[1].String() == "import-public" {
					stream = client.StartImportPublic(size)
				} else if args[1].String() == "restore" {
					stream = client.StartRestore(size)
				} else if args[1].String() == "encrypt" {
					stream, err = client.StartEncrypt(args[2].String(), size)
				} else {
					stream, err = client.StartDecrypt(args[2].String(), size)
				}
			}
		default:
			err = fmt.Errorf("unknown streaming operation")
		}
		if err == nil && len(args) > 4 {
			var size int
			size, err = strconv.Atoi(args[4].String())
			if err == nil {
				err = stream.ConfigureChunkBytes(size)
			}
			if err != nil {
				stream.Cancel()
				stream.Next(nil)
				stream = nil
			}
		}
		if err == nil {
			operationID++
			data = strconv.FormatUint(operationID, 10)
		}
	case "next", "cancel":
		if stream == nil || len(args) < 2 || args[1].String() != strconv.FormatUint(operationID, 10) {
			return map[string]any{"error": "unknown operation ID"}
		}
		if args[0].String() == "cancel" {
			stream.Cancel()
		}
		var ack error
		if len(args) > 2 && args[2].String() != "" {
			ack = errors.New(args[2].String())
		}
		var event core.OutputEvent
		if len(args) > 3 && args[3].Type() != js.TypeUndefined && args[3].Type() != js.TypeNull {
			if args[3].Get("byteLength").Int() > 4*1024*1024 {
				return map[string]any{"error": "input chunk too large"}
			}
			event, err = stream.NextInput(ack, bytesFrom(args[3]), args[4].Bool())
		} else {
			event, err = stream.Next(ack)
		}
		if err == nil {
			data = map[string]any{"type": event.Type, "outputId": event.OutputID, "offset": event.Offset, "bytes": event.Bytes, "sourceId": event.SourceID, "maxBytes": event.MaxBytes, "role": event.Role, "format": event.Format, "sha256": event.SHA256}
			if event.Type == "bootstrap-init" || event.Type == "residual-init" {
				ids, _ := json.Marshal(event.Elements)
				data.(map[string]any)["elements"] = js.Global().Get("JSON").Call("parse", string(ids))
				data.(map[string]any)["keyBytes"] = event.KeyBytes
			}
			if event.Timings != nil {
				raw, _ := json.Marshal(event.Timings)
				data.(map[string]any)["timings"] = js.Global().Get("JSON").Call("parse", string(raw))
			}
			if event.Data != nil {
				data.(map[string]any)["chunk"] = byteArray(event.Data)
			}
			if event.Err != nil {
				data.(map[string]any)["message"] = event.Err.Error()
			}
			if event.Type == "done" || event.Type == "error" || event.Type == "cancelled" {
				stream = nil
			}
		}
	case "bind-task":
		if client == nil || stream != nil {
			err = errors.New("client unavailable or busy")
		} else {
			err = client.BindTask([]byte(args[1].String()), []byte(args[2].String()))
		}
	case "close":
		if stream != nil {
			stream.Cancel()
			_, err = stream.Next(nil)
			stream = nil
		}
		client = nil
		runtime.GC()
	default:
		return map[string]any{"error": "unknown WASM operation"}
	}
	if err != nil {
		return map[string]any{"error": err.Error()}
	}
	var memory runtime.MemStats
	runtime.ReadMemStats(&memory)
	return map[string]any{"data": data, "heapBytes": float64(memory.HeapAlloc), "payloadBytes": 0}
}

func main() {
	js.Global().Set("lattiCore", js.FuncOf(call))
	select {}
}
