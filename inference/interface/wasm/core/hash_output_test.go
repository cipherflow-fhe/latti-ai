package core

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/cipherflow-fhe/lattigo/clientcontext"
)

func TestForwardOnlySetupHashesMatchFinalWire(t *testing.T) {
	client, err := NewKeyClient(testParameters(t, "p", 1), false)
	if err != nil {
		t.Fatal(err)
	}
	stream, err := client.StartSetup()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Cancel()
	files := map[string]*os.File{}
	for event := streamEvent(t, stream, nil); event.Type != "done"; event = streamEvent(t, stream, nil) {
		switch event.Type {
		case "begin-output":
			files[event.OutputID], err = os.CreateTemp(t.TempDir(), event.OutputID)
			if err != nil {
				t.Fatal(err)
			}
			defer files[event.OutputID].Close()
		case "write-chunk":
			at, _ := strconv.ParseInt(event.Offset, 10, 64)
			if _, err = files[event.OutputID].WriteAt(event.Data, at); err != nil {
				t.Fatal(err)
			}
		case "end-output":
			raw, err := os.ReadFile(files[event.OutputID].Name())
			if err != nil {
				t.Fatal(err)
			}
			digest := sha256.Sum256(raw)
			if event.SHA256 != hex.EncodeToString(digest[:]) {
				t.Fatal("stream hash differs from final native wire", event.OutputID)
			}
			if event.OutputID == "full" {
				if _, err = clientcontext.Restore(raw, client.plan); err != nil {
					t.Fatal(err)
				}
			}
		default:
			t.Fatal("setup must not patch output", event.Type, event.Err)
		}
	}
	for _, phase := range []string{"evaluation", "full"} {
		sum := 0.0
		for _, category := range []string{"Hash", "InputWait", "OutputWait", "Active"} {
			value, exists := stream.timings[phase+category+"Ms"]
			if !exists || value < 0 {
				t.Fatalf("invalid phase timing %s%s: %v", phase, category, value)
			}
			sum += value
		}
		if math.Abs(sum-stream.timings[phase+"WallMs"]) > 0.001 {
			t.Fatal("phase categories do not partition wall time", phase)
		}
	}
}

func TestCopyHashesExactBoundedInput(t *testing.T) {
	source := bytes.Repeat([]byte("abc0123456789"), 400000)
	stream := StartCopy(uint64(len(source)))
	defer stream.Cancel()
	output := runFeatureStream(t, stream, source)
	if !bytes.Equal(output, source) {
		t.Fatal("copy changed bytes")
	}
}
