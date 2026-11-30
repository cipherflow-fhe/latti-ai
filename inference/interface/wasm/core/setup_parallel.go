package core

import (
	"errors"
	"fmt"
	"io"
	"strconv"
	"time"

	"github.com/cipherflow-fhe/lattigo/clientcontext"
	"github.com/cipherflow-fhe/lattigo/core/rlwe"
	"github.com/cipherflow-fhe/lattigo/schemes/ckks"
)

// SetupGenerator is private to a model-owner WASM Worker. It holds the current
// phase secret and an independent generator, never a full evaluation key set.
type SetupGenerator struct {
	params    ckks.Parameters
	secret    *rlwe.SecretKey
	generator *rlwe.KeyGenerator
	elements  map[uint64]bool
	role      string
}

func (c *Client) InitBootstrapGenerator(raw []byte) error {
	return c.InitSetupGenerator("bootstrap", raw)
}

func (c *Client) InitSetupGenerator(role string, raw []byte) error {
	if (role != "bootstrap" && role != "residual") || (role == "bootstrap" && !c.plan.Bootstrapping) || len(raw) > 32*1024*1024 {
		return errors.New("invalid setup secret initialization")
	}
	params := c.Keys.Params
	elements := map[uint64]bool{}
	if role == "bootstrap" {
		p, err := clientcontext.BootstrappingParameters(c.Keys.Params)
		if err != nil {
			return err
		}
		params = p.BootstrappingParameters
		for _, element := range append(p.GaloisElements(params), params.GaloisElementForComplexConjugation()) {
			elements[element] = true
		}
	} else {
		plan, err := clientcontext.DescribeKeyPlan(params, c.plan)
		if err != nil {
			return err
		}
		for _, key := range plan {
			if key.Role == "residual" && key.Kind == "glk" {
				elements[key.GaloisElement] = true
			}
		}
	}
	sk := new(rlwe.SecretKey)
	if err := sk.UnmarshalBinary(raw); err != nil {
		return err
	}
	if sk.Value.Q.N() != params.N() || sk.LevelQ() != params.MaxLevelQ() || sk.LevelP() != params.MaxLevelP() || (params.PCount() > 0 && sk.Value.P.N() != params.N()) {
		return errors.New("setup secret geometry differs")
	}
	c.setupGenerator = &SetupGenerator{params: params, secret: sk, generator: rlwe.NewKeyGenerator(params), elements: elements, role: role}
	return nil
}

func (c *Client) StartBootstrapGalois(element uint64) (*OutputStream, error) {
	return c.StartSetupGalois("bootstrap", element)
}

func (c *Client) StartSetupGalois(role string, element uint64) (*OutputStream, error) {
	return c.startSetupKey(role, element, false)
}

func (c *Client) StartSetupRelinearization(role string) (*OutputStream, error) {
	return c.startSetupKey(role, 0, true)
}

func (c *Client) startSetupKey(role string, element uint64, relinearization bool) (*OutputStream, error) {
	g := c.setupGenerator
	if g == nil || g.role != role || (!relinearization && !g.elements[element]) {
		return nil, errors.New("unknown setup Galois element")
	}
	return startOutput(func(s *OutputStream) error {
		// Only the final coordinator hashes the file. Avoid hashing each key twice.
		s.skipHash = true
		return s.output(role+"-key", func(dst clientcontext.Sink) (uint64, error) {
			mark := time.Now()
			var writeKey func(io.Writer) error
			options := rlwe.EvaluationKeyParameters{Compressed: true}
			if relinearization {
				key := g.generator.GenRelinearizationKeyNew(g.secret, options)
				writeKey = func(w io.Writer) error {
					return rlwe.WritePackedEvaluationKey(w, g.params.Parameters, &key.EvaluationKey)
				}
			} else {
				key := g.generator.GenGaloisKeyNew(element, g.secret, options)
				writeKey = func(w io.Writer) error { return rlwe.WritePackedGaloisKey(w, g.params.Parameters, key) }
			}
			s.timings["generationMs"] = elapsedMs(mark)
			if relinearization {
				s.timings["relinearizationGenerationMs"] = s.timings["generationMs"]
			}
			mark = time.Now()
			wait := s.timings["outputWaitMs"]
			if err := writeKey(dst); err != nil {
				return 0, err
			}
			s.timings["packingMs"] = elapsedMs(mark) - (s.timings["outputWaitMs"] - wait)
			return dst.(*outputSink).position(), nil
		})
	}), nil
}

func (s *OutputStream) bootstrapGalois(params ckks.Parameters, secret *rlwe.SecretKey, elements []uint64, dst io.Writer) error {
	return s.setupGalois("bootstrap", params, secret, elements, dst)
}

func (s *OutputStream) residualGalois(params ckks.Parameters, secret *rlwe.SecretKey, elements []uint64, dst io.Writer) error {
	return s.setupGalois("residual", params, secret, elements, dst)
}

func packedSetupGaloisSize(params ckks.Parameters) (uint64, error) {
	length, err := rlwe.PackedEvaluationKeySize(params.Parameters, params.MaxLevelQ(), params.MaxLevelP(), 0)
	return length + 8, err
}

func (s *OutputStream) prepareSetupPool(role string, params ckks.Parameters, secret *rlwe.SecretKey, elements []uint64, includeRelinearization bool) error {
	if err := s.ctx.Err(); err != nil {
		return err
	}
	length, err := packedSetupGaloisSize(params)
	if err != nil {
		return err
	}
	raw, err := secret.MarshalBinary()
	if err != nil {
		return err
	}
	defer clear(raw)
	ids := make([]string, 0, len(elements)+1)
	if includeRelinearization {
		ids = append(ids, "rlk")
	}
	for _, element := range elements {
		ids = append(ids, strconv.FormatUint(element, 10))
	}
	mark := time.Now()
	_, err = s.exchange(OutputEvent{Type: role + "-init", Data: raw, Elements: ids, KeyBytes: strconv.FormatUint(length, 10)})
	s.timings[role+"PoolInitializationMs"] = elapsedMs(mark)
	return err
}

func (s *OutputStream) prepareBootstrap(params ckks.Parameters, secret *rlwe.SecretKey, elements []uint64) error {
	return s.prepareSetupPool("bootstrap", params, secret, elements, true)
}

func (s *OutputStream) copySetupKey(role string, index int, length uint64, dst io.Writer, buffer []byte) error {
	if err := s.ctx.Err(); err != nil {
		return err
	}
	source := &inputSource{stream: s, id: fmt.Sprintf("%s-key:%d", role, index), size: length, chunkBytes: 1024 * 1024}
	n, err := io.CopyBuffer(dst, source, buffer)
	if err != nil {
		return err
	}
	if uint64(n) != length {
		return errors.New("setup key length differs")
	}
	return nil
}

func (s *OutputStream) bootstrapRelinearization(params ckks.Parameters, _ *rlwe.SecretKey, dst io.Writer) error {
	length, err := packedSetupGaloisSize(params)
	if err != nil {
		return err
	}
	mark := time.Now()
	err = s.copySetupKey("bootstrap", 0, length-8, dst, make([]byte, 1024*1024))
	s.timings["bootstrapRelinearizationCopyHashMs"] = elapsedMs(mark)
	return err
}

func (s *OutputStream) setupGalois(role string, params ckks.Parameters, secret *rlwe.SecretKey, elements []uint64, dst io.Writer) error {
	offset := 0
	if role == "bootstrap" {
		offset = 1
	} else if err := s.prepareSetupPool(role, params, secret, elements, false); err != nil {
		return err
	}
	length, err := packedSetupGaloisSize(params)
	if err != nil {
		return err
	}
	mark := time.Now()
	buffer := make([]byte, 1024*1024)
	for index := range elements {
		if err = s.copySetupKey(role, index+offset, length, dst, buffer); err != nil {
			return err
		}
	}
	s.timings[role+"ParallelCopyHashMs"] = elapsedMs(mark)
	return nil
}
