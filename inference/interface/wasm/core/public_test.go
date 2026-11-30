package core

import (
	"encoding/binary"
	"encoding/json"
	"github.com/cipherflow-fhe/lattigo/schemes/ckks"
	"math"
	"testing"
)

func TestPublicImportRevokesSecretCapabilitiesAndEncryptsParameterModeInput(t *testing.T) {
	parameters := testParameters(t, "p", 1)
	model, err := NewKeyClient(parameters, false)
	if err != nil {
		t.Fatal(err)
	}
	if err = model.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	export, err := model.StartExportPublic()
	if err != nil {
		t.Fatal(err)
	}
	public := runFeatureStream(t, export, nil)
	provider, err := NewKeyClient(parameters, false)
	if err != nil {
		t.Fatal(err)
	}
	if err = provider.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	runFeatureStream(t, provider.StartImportPublic(uint64(len(public))), public)
	a, _ := model.KeyIdentity()
	b, _ := provider.KeyIdentity()
	if a != b || provider.Keys.SK != nil || provider.decryptor != nil {
		t.Fatal("public import retained secret capability")
	}
	skip, _ := json.Marshal(provider.Keys.Params.MaxSlots() / 2)
	p := FeatureParam{Dim: 0, Channel: 2, PackNum: 2, Level: 1, Skip: skip}
	provider.Task = Task{DeploymentMode: "server_provisioned_runner", InputMode: "client_ciphertext", Inputs: map[string]FeatureParam{"input": p}, Outputs: map[string]FeatureParam{"output": p}}
	model.Task = provider.Task
	model.Task.PackStyle = "ordinary"
	provider.Task.PackStyle = "ordinary"
	values := make([]byte, 16)
	binary.LittleEndian.PutUint64(values, math.Float64bits(0.25))
	binary.LittleEndian.PutUint64(values[8:], math.Float64bits(-0.5))
	stream, err := provider.StartEncrypt("input", 16)
	if err != nil {
		t.Fatal(err)
	}
	ciphertext := runFeatureStream(t, stream, values)
	got, err := model.Decrypt("output", ciphertext)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || math.Abs(got[0]-0.25) > 1e-5 || math.Abs(got[1]+0.5) > 1e-5 {
		t.Fatal(got)
	}
	if _, err = provider.StartDecrypt("output", uint64(len(ciphertext))); err == nil {
		t.Fatal("public provider decrypted")
	}
	// A public-only client can encrypt model parameters; independent tests
	// decrypt with the model owner's SK, outside the production encryption path.
	vector := make([]byte, provider.Keys.Params.MaxSlots()*8)
	for i := 0; i < provider.Keys.Params.MaxSlots(); i++ {
		binary.LittleEndian.PutUint64(vector[i*8:], math.Float64bits(0.125))
	}
	parameter, metrics, failure := provider.EncryptParameter(vector, 1, provider.Keys.Params.DefaultScale().Float64())
	if failure != nil {
		t.Fatal(failure)
	}
	if _, exists := metrics["verifyMs"]; exists {
		t.Fatal("public parameter encryption verified slots")
	}
	decoded := ckks.NewCiphertext(model.Keys.Params, 1, 1)
	if failure = decoded.UnmarshalBinary(parameter); failure != nil {
		t.Fatal(failure)
	}
	expected := make([]float64, model.Keys.Params.MaxSlots())
	if failure = model.encoder.Decode(model.decryptor.DecryptNew(decoded), expected); failure != nil {
		t.Fatal(failure)
	}
	for _, v := range expected {
		if math.Abs(v-0.125) > 1e-5 {
			t.Fatal("public parameter value differs", v)
		}
	}
	if err = provider.GenerateKeys(); err != nil {
		t.Fatal(err)
	}
	invalid := provider.StartImportPublic(1)
	event := streamEvent(t, invalid, nil)
	if event.Type != "error" || provider.decryptor != nil || provider.Keys.SK != nil || provider.encryptor != nil {
		t.Fatal("failed public import retained previous key capabilities")
	}

}
