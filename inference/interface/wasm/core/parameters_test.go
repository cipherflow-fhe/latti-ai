package core

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/cipherflow-fhe/lattigo/schemes/ckks"
)

func TestProvisionStreamsSignatureLevelsScalesAndNativeContainers(t *testing.T) {
	client, err := NewKeyClient(testParameters(t, "p", 1), false)
	if err != nil {
		t.Fatal(err)
	}
	if err = client.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	client.Task.DeploymentMode = "server_provisioned_runner"
	slots := client.Keys.Params.MaxSlots()
	plan := []map[string]any{
		{"id": "weight", "type": "ct", "size": []int{2}, "count": 2, "slots": slots, "level": 1, "scale": float64(client.Keys.Params.Q()[1])},
		{"id": "bias", "type": "ct", "size": []int{1}, "count": 1, "slots": slots, "level": 0, "scale": client.Keys.Params.DefaultScale().Float64()},
	}
	// Force manifest chunks to interleave with ciphertext outputs. Public
	// signature metadata must survive without building a complete index in RAM.
	plan[0]["layout_note"] = strings.Repeat("x", 70000)
	rawPlan, _ := json.Marshal(plan)
	stream, err := client.StartProvision(rawPlan)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Cancel()
	outputs := map[string]*bytes.Buffer{}
	event := streamEvent(t, stream, nil)
	reads := 0
	firstOutput := ""
	for event.Type != "done" {
		switch event.Type {
		case "need-input":
			if event.Offset != "0" || event.MaxBytes != slots*8 {
				t.Fatal("materializer did not request one full vector", event)
			}
			data := make([]byte, slots*8)
			for i := range slots {
				binary.LittleEndian.PutUint64(data[i*8:], math.Float64bits(float64(reads+1)/8))
			}
			reads++
			event, err = stream.NextInput(nil, data, true)
			if err != nil {
				t.Fatal(err)
			}
			continue
		case "begin-output":
			if firstOutput == "" {
				firstOutput = event.OutputID
			}
			outputs[event.OutputID] = new(bytes.Buffer)
		case "write-chunk":
			if len(event.Data) > 4*1024*1024 {
				t.Fatal("unbounded output")
			}
			outputs[event.OutputID].Write(event.Data)
		case "end-output":
			digest := sha256.Sum256(outputs[event.OutputID].Bytes())
			if event.SHA256 != hex.EncodeToString(digest[:]) {
				t.Fatal("parameter output hash differs", event.OutputID)
			}
		default:
			t.Fatal(event.Type, event.Err)
		}
		event = streamEvent(t, stream, nil)
	}
	if reads != 3 {
		t.Fatal("wrong parameter flat count")
	}
	if firstOutput != "parameter-manifest" {
		t.Fatal("manifest was not streamed alongside parameters")
	}
	var manifest struct {
		Format    string `json:"format"`
		Arguments map[string]struct {
			Elements []struct{ Offset, Length uint64 } `json:"elements"`
		} `json:"arguments"`
	}
	if err := json.Unmarshal(outputs["parameter-manifest"].Bytes(), &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.Format != "latti-ai.encrypted-parameter-store.v2" {
		t.Fatal(manifest.Format)
	}
	valueIndex := 0
	for index, argument := range plan {
		reader := bytes.NewReader(outputs["parameter-"+strconv.Itoa(index)].Bytes())
		var count uint64
		if err := binary.Read(reader, binary.LittleEndian, &count); err != nil {
			t.Fatal(err)
		}
		if count != uint64(argument["count"].(int)) {
			t.Fatal("invalid container count")
		}
		for flat := uint64(0); flat < count; flat++ {
			var length uint64
			if err := binary.Read(reader, binary.LittleEndian, &length); err != nil {
				t.Fatal(err)
			}
			span := manifest.Arguments[argument["id"].(string)].Elements[flat]
			position, _ := reader.Seek(0, 1)
			if span.Offset != uint64(position) || span.Length != length {
				t.Fatal("invalid ciphertext index")
			}
			data := make([]byte, length)
			if _, err := reader.Read(data); err != nil {
				t.Fatal(err)
			}
			ciphertext := ckks.NewCiphertext(client.Keys.Params, 1, argument["level"].(int))
			if err := ciphertext.UnmarshalBinary(data); err != nil {
				t.Fatal(err)
			}
			if ciphertext.Level() != argument["level"].(int) || ciphertext.Scale.Float64() != argument["scale"].(float64) {
				t.Fatal("parameter level/scale changed")
			}
			decoded := make([]float64, slots)
			if err := client.encoder.Decode(client.decryptor.DecryptNew(ciphertext), decoded); err != nil {
				t.Fatal(err)
			}
			valueIndex++
			for _, value := range decoded {
				if math.Abs(value-float64(valueIndex)/8) > 1e-6 {
					t.Fatal("parameter value differs", value)
				}
			}
		}
		if reader.Len() != 0 {
			t.Fatal("trailing parameter bytes")
		}
	}
}

func TestProvisionRejectsInvalidPlansAndMissingElements(t *testing.T) {
	client, err := NewKeyClient(testParameters(t, "p", 1), false)
	if err != nil {
		t.Fatal(err)
	}
	if err = client.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	client.Task.DeploymentMode = "server_provisioned_runner"
	valid := map[string]any{"id": "weight", "type": "ct", "size": []int{1}, "count": 1,
		"slots": client.Keys.Params.MaxSlots(), "level": 1, "scale": client.Keys.Params.DefaultScale().Float64()}
	for _, field := range []string{"count", "slots", "level", "scale", "type", "duplicate"} {
		plan := map[string]any{}
		for name, value := range valid {
			plan[name] = value
		}
		switch field {
		case "count":
			plan[field] = 2
		case "slots":
			plan[field] = 1
		case "level":
			plan[field] = -1
		case "scale":
			plan[field] = 0
		case "type":
			plan[field] = "pt"
		}
		arguments := []map[string]any{plan}
		if field == "duplicate" {
			arguments = append(arguments, plan)
		}
		raw, _ := json.Marshal(arguments)
		if stream, failure := client.StartProvision(raw); failure == nil {
			stream.Cancel()
			t.Fatal("invalid plan accepted", field)
		}
	}
	raw, _ := json.Marshal([]map[string]any{valid})
	stream, err := client.StartProvision(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Cancel()
	event := streamEvent(t, stream, nil)
	for event.Type != "need-input" {
		if event.Type == "error" || event.Type == "done" {
			t.Fatal("missing parameter request", event)
		}
		event = streamEvent(t, stream, nil)
	}
	event, err = stream.NextInput(nil, make([]byte, event.MaxBytes-8), true)
	if err != nil {
		t.Fatal(err)
	}
	if event.Type != "error" {
		t.Fatal("short parameter vector accepted", event)
	}
}

func TestParallelParameterAssemblyKeepsNativeBytes(t *testing.T) {
	c, err := NewKeyClient(testParameters(t, "p", 1), false)
	if err != nil {
		t.Fatal(err)
	}
	if err = c.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	c.Task.DeploymentMode = "server_provisioned_runner"
	slots := c.Keys.Params.MaxSlots()
	scale := c.Keys.Params.DefaultScale().Float64()
	plan, _ := json.Marshal([]map[string]any{{"id": "weight", "type": "ct", "size": []int{2}, "count": 2, "slots": slots, "level": 1, "scale": scale}})
	stream, err := c.StartProvisionParallel(plan)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Cancel()
	if err = stream.ConfigureChunkBytes(1024 * 1024); err != nil {
		t.Fatal(err)
	}
	outputs := map[string]*bytes.Buffer{}
	reads := 0
	event := streamEvent(t, stream, nil)
	for event.Type != "done" {
		switch event.Type {
		case "need-input":
			raw := make([]byte, slots*8)
			for i := 0; i < slots; i++ {
				binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(float64(reads+1)/8))
			}
			encrypted, metrics, e := c.EncryptParameter(raw, 1, scale)
			if e != nil {
				t.Fatal(e)
			}
			if _, exists := metrics["verifyMs"]; exists {
				t.Fatal("parameter encryption performed self verification")
			}
			if metrics["encodeMs"] < 0 {
				t.Fatal(metrics)
			}
			if len(encrypted) != event.MaxBytes {
				t.Fatalf("expected %d, actual %d", event.MaxBytes, len(encrypted))
			}
			reads++
			event, err = stream.NextInput(nil, encrypted, true)
			if err != nil {
				t.Fatal(err)
			}
			continue
		case "begin-output":
			outputs[event.OutputID] = new(bytes.Buffer)
		case "write-chunk":
			if len(event.Data) > 1024*1024 {
				t.Fatal("chunk bound")
			}
			outputs[event.OutputID].Write(event.Data)
		case "end-output":
			sum := sha256.Sum256(outputs[event.OutputID].Bytes())
			if event.SHA256 != hex.EncodeToString(sum[:]) {
				t.Fatal("hash differs")
			}
		default:
			t.Fatal(event.Type, event.Err)
		}
		event = streamEvent(t, stream, nil)
	}
	if reads != 2 {
		t.Fatal(reads)
	}
	var manifest struct {
		Arguments map[string]map[string]json.RawMessage
	}
	if err = json.Unmarshal(outputs["parameter-manifest"].Bytes(), &manifest); err != nil {
		t.Fatal(err)
	}
	for _, entry := range manifest.Arguments {
		for _, field := range []string{"verified_count", "encoding_max_abs_error"} {
			if _, exists := entry[field]; exists {
				t.Fatal("obsolete verification metadata", field)
			}
		}
	}

	reader := bytes.NewReader(outputs["parameter-0"].Bytes())
	var count uint64
	binary.Read(reader, binary.LittleEndian, &count)
	for i := 0; i < int(count); i++ {
		var n uint64
		binary.Read(reader, binary.LittleEndian, &n)
		raw := make([]byte, n)
		reader.Read(raw)
		ct := ckks.NewCiphertext(c.Keys.Params, 1, 1)
		if err = ct.UnmarshalBinary(raw); err != nil {
			t.Fatal(err)
		}
		values := make([]float64, slots)
		if err = c.encoder.Decode(c.decryptor.DecryptNew(ct), values); err != nil {
			t.Fatal(err)
		}
		for _, v := range values {
			if math.Abs(v-float64(i+1)/8) > 1e-6 {
				t.Fatal("value differs", v)
			}
		}
	}
}

func TestParallelLargeParameterReadIsChunked(t *testing.T) {
	raw, err := os.ReadFile("../src/default-profile.json")
	if err != nil {
		t.Fatal(err)
	}
	var profile struct{ Parameters string }
	if err = json.Unmarshal(raw, &profile); err != nil {
		t.Fatal(err)
	}
	c, err := NewKeyClient([]byte(profile.Parameters), false)
	if err != nil {
		t.Fatal(err)
	}
	if err = c.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	c.Task.DeploymentMode = "server_provisioned_runner"
	slots := c.Keys.Params.MaxSlots()
	scale := c.Keys.Params.DefaultScale().Float64()
	value := make([]byte, slots*8)
	encrypted, _, err := c.EncryptParameter(value, 7, scale)
	if err != nil {
		t.Fatal(err)
	}
	if len(encrypted) <= 4*1024*1024 {
		t.Fatal("fixture must cross the WASM transfer bound")
	}
	plan, _ := json.Marshal([]map[string]any{{"id": "poly", "type": "ct", "size": []int{1}, "count": 1, "slots": slots, "level": 7, "scale": scale}})
	stream, err := c.StartProvisionParallel(plan)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Cancel()
	reads := 0
	event := streamEvent(t, stream, nil)
	for event.Type != "done" {
		if event.Type == "need-input" {
			at, _ := strconv.Atoi(event.Offset)
			if event.MaxBytes > 4*1024*1024 {
				t.Fatal("unbounded input")
			}
			end := at + event.MaxBytes
			event, err = stream.NextInput(nil, encrypted[at:end], end == len(encrypted))
			if err != nil {
				t.Fatal(err)
			}
			reads++
			continue
		}
		if event.Type == "error" {
			t.Fatal(event.Err)
		}
		event = streamEvent(t, stream, nil)
	}
	if reads != 2 {
		t.Fatal("expected two bounded reads", reads)
	}
}
