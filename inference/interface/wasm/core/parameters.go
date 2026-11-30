package core

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"time"

	"github.com/cipherflow-fhe/lattigo/clientcontext"
	"github.com/cipherflow-fhe/lattigo/core/rlwe"
	"github.com/cipherflow-fhe/lattigo/schemes/ckks"
)

func StartSHA256(size uint64) *OutputStream {
	return startOutput(func(stream *OutputStream) error {
		source := &inputSource{stream: stream, id: "bytes", size: size}
		hash := sha256.New()
		if _, err := io.CopyBuffer(hash, source, make([]byte, 64*1024)); err != nil {
			return err
		}
		return stream.output("sha256", func(sink clientcontext.Sink) (uint64, error) {
			n, err := fmt.Fprintf(sink, "%x", hash.Sum(nil))
			return uint64(n), err
		})
	})
}

// StartCopy hashes the same bounded input bytes it writes, with no second read.
func StartCopy(size uint64) *OutputStream {
	return startOutput(func(stream *OutputStream) error {
		source := &inputSource{stream: stream, id: "bytes", size: size}
		return stream.output("copy", func(sink clientcontext.Sink) (uint64, error) {
			n, err := io.CopyBuffer(sink, source, make([]byte, 1024*1024))
			return uint64(n), err
		})
	})
}

type parameterArgument struct {
	ID    string  `json:"id"`
	Type  string  `json:"type"`
	Size  []int   `json:"size"`
	Count int     `json:"count"`
	Slots int     `json:"slots"`
	Level int     `json:"level"`
	Scale float64 `json:"scale"`
}

// StartProvision consumes one already materialized RingT slot vector at a time.
// Scale and use-site levels come from the signature, independently of Feature
// input packing. The container's raw ciphertext bytes are native Lattigo v6.
func (c *Client) StartProvision(plan []byte) (*OutputStream, error) {
	return c.startProvision(plan, false)
}
func (c *Client) StartProvisionParallel(plan []byte) (*OutputStream, error) {
	return c.startProvision(plan, true)
}
func (c *Client) startProvision(plan []byte, parallel bool) (*OutputStream, error) {
	if c.Task.DeploymentMode != "server_provisioned_runner" || c.encryptor == nil {
		return nil, errors.New("parameter mode and setup/restore required")
	}
	var arguments []parameterArgument
	var metadata []json.RawMessage
	if err := json.Unmarshal(plan, &arguments); err != nil {
		return nil, err
	}
	if err := json.Unmarshal(plan, &metadata); err != nil {
		return nil, err
	}
	if len(arguments) == 0 || len(arguments) > 100000 {
		return nil, errors.New("invalid parameter argument count")
	}
	names := map[string]bool{}
	total := 0
	for _, arg := range arguments {
		if arg.ID == "" || names[arg.ID] || arg.Count < 1 || product(arg.Size) != arg.Count ||
			arg.Slots != c.Keys.Params.MaxSlots() || arg.Slots*8 > clientcontext.MaxChunkBytes ||
			arg.Level < 0 || arg.Level > c.Keys.Params.MaxLevel() ||
			math.IsNaN(arg.Scale) || math.IsInf(arg.Scale, 0) || arg.Scale <= 0 {
			return nil, errors.New("invalid parameter signature geometry/level/scale")
		}
		total += arg.Count
		if total > 16384 {
			return nil, errors.New("parameter index exceeds the validated browser profile")
		}
		if arg.Type != "ct" {
			return nil, errors.New("parameter signature must declare a ciphertext")
		}
		names[arg.ID] = true
	}
	return startOutput(func(stream *OutputStream) error {
		return stream.output("parameter-manifest", func(manifestSink clientcontext.Sink) (uint64, error) {
			manifest := bufio.NewWriterSize(manifestSink, 64*1024)
			if _, err := manifest.WriteString(`{"format":"latti-ai.encrypted-parameter-store.v2","arguments":{`); err != nil {
				return 0, err
			}
			for index, arg := range arguments {
				entry := map[string]json.RawMessage{}
				if err := json.Unmarshal(metadata[index], &entry); err != nil {
					return 0, err
				}
				for _, key := range []string{"file", "elements", "verified_count", "encoding_max_abs_error", "max_ciphertext_bytes"} {
					delete(entry, key)
				}
				raw, err := json.Marshal(entry)
				if err != nil {
					return 0, err
				}
				id, _ := json.Marshal(arg.ID)
				if index > 0 {
					if err := manifest.WriteByte(','); err != nil {
						return 0, err
					}
				}
				if _, err := fmt.Fprintf(manifest, "%s:%s,\"elements\":[", id, raw[:len(raw)-1]); err != nil {
					return 0, err
				}
				maxCiphertextBytes := uint64(0)
				outputID := "parameter-" + strconv.Itoa(index)
				err = stream.output(outputID, func(sink clientcontext.Sink) (uint64, error) {
					out := bufio.NewWriterSize(sink, min(stream.chunkBytes, 1024*1024))
					if err := binary.Write(out, binary.LittleEndian, uint64(arg.Count)); err != nil {
						return 0, err
					}
					offset := uint64(8)
					for flat := 0; flat < arg.Count; flat++ {
						if err := stream.ctx.Err(); err != nil {
							return 0, err
						}
						var encoded []byte
						if parallel {
							expected := ckks.NewCiphertext(c.Keys.Params, 1, arg.Level).BinarySize()
							if expected > 16*1024*1024 {
								return 0, errors.New("parameter ciphertext exceeds worker transfer bound")
							}
							source := &inputSource{stream: stream, id: fmt.Sprintf("ciphertext:%d:%d", index, flat), size: uint64(expected)}
							data := make([]byte, expected)
							_, e := io.ReadFull(source, data)
							if e != nil {
								return 0, e
							}
							encoded = data
						} else {
							source := &inputSource{stream: stream, id: fmt.Sprintf("parameter:%d:%d", index, flat), size: uint64(arg.Slots * 8)}
							raw, e := source.readAt(0, arg.Slots*8)
							if e != nil {
								return 0, e
							}
							data, metrics, e := c.EncryptParameter(raw, arg.Level, arg.Scale)
							if e != nil {
								return 0, e
							}
							for name, value := range metrics {
								stream.timings[name] += value
							}
							encoded = data
						}
						length := uint64(len(encoded))
						maxCiphertextBytes = max(maxCiphertextBytes, length)
						mark := time.Now()
						wait, hash := stream.timings["outputWaitMs"], stream.timings["hashMs"]
						if err := binary.Write(out, binary.LittleEndian, length); err != nil {
							return 0, err
						}
						if _, err := out.Write(encoded); err != nil {
							return 0, err
						}
						stream.timings["containerSerializationMs"] += elapsedMs(mark) - (stream.timings["outputWaitMs"] - wait) - (stream.timings["hashMs"] - hash)

						// Persist each index entry alongside its ciphertext; retain no index slice.
						if flat > 0 {
							if err := manifest.WriteByte(','); err != nil {
								return 0, err
							}
						}
						if _, err := fmt.Fprintf(manifest, `{"offset":%d,"length":%d}`, offset+8, length); err != nil {
							return 0, err
						}
						offset += 8 + length
						// Finish disk acknowledgement before producing another ciphertext.
						if err := out.Flush(); err != nil {
							return 0, err
						}
					}
					return offset, out.Flush()
				})
				if err != nil {
					return 0, err
				}
				file, _ := json.Marshal(outputID + ".bin")
				if _, err := fmt.Fprintf(manifest, `],"file":%s,"max_ciphertext_bytes":%d}`, file, maxCiphertextBytes); err != nil {
					return 0, err
				}
			}
			if _, err := manifest.WriteString("}}\n"); err != nil {
				return 0, err
			}
			if err := manifest.Flush(); err != nil {
				return 0, err
			}
			return manifestSink.(*outputSink).position(), nil
		})
	}), nil
}

// EncryptParameter encodes and encrypts with the public key, returning native
// ciphertext bytes. Numerical correctness is checked by tests and acceptance.
func (c *Client) EncryptParameter(raw []byte, level int, scale float64) ([]byte, map[string]float64, error) {
	metrics := map[string]float64{}
	if c.encryptor == nil || level < 0 || level > c.Keys.Params.MaxLevel() || len(raw) != c.Keys.Params.MaxSlots()*8 || math.IsNaN(scale) || math.IsInf(scale, 0) || scale <= 0 {
		return nil, nil, errors.New("invalid parameter encryption request")
	}
	mark := time.Now()
	vector := make([]float64, c.Keys.Params.MaxSlots())
	for i := range vector {
		vector[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
		if math.IsNaN(vector[i]) || math.IsInf(vector[i], 0) {
			return nil, nil, errors.New("nonfinite parameter value")
		}
	}
	metrics["vectorDecodeMs"] = elapsedMs(mark)
	mark = time.Now()
	pt := ckks.NewPlaintext(c.Keys.Params, level)
	pt.Scale = rlwe.NewScale(scale)
	if err := c.encoder.Encode(vector, pt); err != nil {
		return nil, nil, err
	}
	metrics["encodeMs"] = elapsedMs(mark)
	mark = time.Now()
	ciphertext, err := c.encryptor.EncryptNew(pt)
	if err != nil {
		return nil, nil, err
	}
	metrics["encryptMs"] = elapsedMs(mark)
	mark = time.Now()
	encoded, err := ciphertext.MarshalBinary()
	if err != nil {
		return nil, nil, err
	}
	metrics["ciphertextSerializationMs"] = elapsedMs(mark)
	return encoded, metrics, nil
}
